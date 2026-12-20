"""Vector store wrapper around Chroma.

This is the only module that talks to Chroma. It stores and searches vectors that
the caller has already computed; it never embeds text itself.
"""

import logging
import threading
import uuid
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, cast

import chromadb
import numpy as np
from chromadb.api import ClientAPI
from chromadb.api.types import Where
from chromadb.config import Settings

from chatboxrag.chunking import Chunk, ParentRecord
from chatboxrag.errors import ConfigError
from chatboxrag.loaders import LoadedPDF
from chatboxrag.types import DescriptionSource

logger = logging.getLogger(__name__)

# Chroma keeps every in-memory index of a process in one cache sized from the open-file
# limit (about 100 on Windows, 50 on macOS). It can drop an index long before it is full,
# and a dropped in-memory index cannot be reloaded: search then returns wrong results
# without an error, and reading its vectors fails with "Error finding id". Seen with
# chromadb 1.5.9 after about 40 to 60 indexes in one process (reindex() and compare()
# create temporary ones). Nothing in memory should ever be dropped, so the cache is made
# far larger than any process needs; deleted indexes are still freed.
HNSW_CACHE_ENTRIES = 1_000_000

_client_lock = threading.Lock()
_client: ClientAPI | None = None


def memory_client() -> ClientAPI:
    """The process-wide in-memory Chroma client, with the large index cache."""
    global _client
    with _client_lock:
        if _client is None:
            settings = Settings(anonymized_telemetry=False, is_persistent=False)
            _start_memory_system(settings)
            _client = chromadb.EphemeralClient(settings=settings)
        return _client


def _start_memory_system(settings: Settings) -> None:
    """Start Chroma's in-memory system with ``HNSW_CACHE_ENTRIES``, before any client.

    Chroma has no public setting for the cache, so this uses internals of chromadb 1.5
    (``System``, ``SharedSystemClient``, ``RustBindingsAPI.hnsw_cache_size``). If they
    change, or another part of the program started the in-memory system first, it warns
    and Chroma keeps its own cache size.
    """
    try:
        from chromadb.api import ServerAPI
        from chromadb.api.rust import RustBindingsAPI
        from chromadb.api.shared_system_client import SharedSystemClient
        from chromadb.config import System
        from chromadb.telemetry.product import ProductTelemetryClient

        identifier = SharedSystemClient._get_identifier_from_settings(settings)
        running = SharedSystemClient._identifier_to_system.get(identifier)
        if running is not None:
            api = running.instance(ServerAPI)  # type: ignore[type-abstract]
            if getattr(api, "hnsw_cache_size", 0) < HNSW_CACHE_ENTRIES:
                _warn_small_cache("Chroma's in-memory system was started before ChatboxRAG")
            return
        system = System(settings)
        # Chroma's own code passes these abstract classes the same way.
        system.instance(ProductTelemetryClient)  # type: ignore[type-abstract]
        api = system.instance(ServerAPI)  # type: ignore[type-abstract]
        if not isinstance(api, RustBindingsAPI) or not hasattr(api, "hnsw_cache_size"):
            _warn_small_cache("this chromadb version is not supported for the fix")
            return
        api.hnsw_cache_size = HNSW_CACHE_ENTRIES
        system.start()
        SharedSystemClient._identifier_to_system[identifier] = system
    except Exception as error:  # any change inside chromadb: keep its default
        logger.debug("could not set Chroma's index cache", exc_info=True)
        _warn_small_cache(f"setting it failed ({type(error).__name__})")


def _warn_small_cache(why: str) -> None:
    """Warn that many indexes in one process may give wrong search results."""
    warnings.warn(
        f"ChatboxRAG could not enlarge Chroma's index cache: {why}. With many indexes in "
        "one process (for example many reindex() or compare() calls), search may return "
        "wrong results. Use one ChatboxRAG object per process, or restart the process.",
        RuntimeWarning,
        stacklevel=4,
    )


@dataclass(frozen=True)
class SearchHit:
    """A search result. ``score`` is cosine similarity (-1 to 1, higher is closer)."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class DocumentInfo:
    """One indexed document."""

    file: str
    file_hash: str
    n_chunks: int
    n_parents: int = 0
    n_pages: int = 0
    description: str = ""
    description_source: DescriptionSource = "auto"


@dataclass(frozen=True)
class PlannedAdd:
    """What should happen to one incoming document."""

    file: str
    file_hash: str
    status: Literal["added", "replaced", "skipped"]
    indexed_as: str


def plan_add(
    incoming: Sequence[tuple[str, str]], indexed: Sequence[DocumentInfo]
) -> tuple[list[PlannedAdd], set[str]]:
    """Decide what to add, skip and replace, without touching any store.

    Identical content is skipped. A name that comes back with new content replaces
    the older version.

    Args:
        incoming: ``(file name, file hash)`` of each document being added.
        indexed: The documents already in the store.

    Returns:
        One decision per incoming document, and the hashes that are outdated. A
        hash can be outdated and added again (same content under a new name).

    Raises:
        ConfigError: Two different incoming documents have the same file name.
    """
    names: dict[str, str] = {}
    for file, file_hash in incoming:
        if names.setdefault(file, file_hash) != file_hash:
            raise ConfigError(
                f"two different files are named {file!r}; one would replace the other. "
                "Rename one of them."
            )

    known = {doc.file_hash for doc in indexed}
    outdated = {
        doc.file_hash for doc in indexed if doc.file in names and names[doc.file] not in known
    }
    present = {doc.file_hash: doc.file for doc in indexed if doc.file_hash not in outdated}
    replaced_names = {doc.file for doc in indexed if doc.file_hash in outdated}

    plan = []
    for file, file_hash in incoming:
        if file_hash in present:
            plan.append(PlannedAdd(file, file_hash, "skipped", present[file_hash]))
            continue
        status: Literal["added", "replaced"] = "replaced" if file in replaced_names else "added"
        plan.append(PlannedAdd(file, file_hash, status, file))
        present[file_hash] = file
    return plan, outdated


class VectorStore(Protocol):
    """What the rest of the library needs from a vector database."""

    def add(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[LoadedPDF] = (),
    ) -> None:
        """Store chunks, replacing earlier chunks of the same documents.

        ``documents`` are the cleaned pages the chunks came from; they are kept so the
        index can be rebuilt without the PDF files (``reindex()``).
        """
        ...

    def search(
        self,
        query_embedding: Sequence[float],
        k: int,
        files: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Return up to ``k`` most similar chunks, best first."""
        ...

    def documents(self) -> list[DocumentInfo]:
        """List the indexed documents."""
        ...

    def remove(self, file_hash: str) -> None:
        """Delete all chunks of one document."""
        ...

    def describe(
        self, file_hash: str, description: str, source: DescriptionSource = "user"
    ) -> None:
        """Replace the description of an indexed document."""
        ...

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...

    def chunking_info(self) -> dict[str, Any] | None:
        """Name and settings of the chunker that built the index, if recorded."""
        ...

    def set_chunking_info(self, info: dict[str, Any]) -> None:
        """Record the chunker name and settings with the index."""
        ...

    def has_parents(self) -> bool:
        """Whether the stored chunks are children of separately stored parents."""
        ...

    def stored_documents(self) -> list[LoadedPDF]:
        """The cleaned pages of every indexed document, sorted by file name."""
        ...

    def embedding_model(self) -> str | None:
        """Label of the embedding model that made the stored vectors, if recorded."""
        ...

    def set_embedding_model(self, label: str) -> None:
        """Record which embedding model made the stored vectors."""
        ...

    def close(self) -> None:
        """Free the stored data; the store must not be used afterwards."""
        ...


class ChromaStore:
    """In-memory Chroma implementation of ``VectorStore`` using cosine distance.

    Only embedded chunks go into Chroma. Parents of ``parent_child`` are plain text
    in a dict keyed by parent ID (saved as ``parents.jsonl``).
    """

    def __init__(self) -> None:
        """Create an empty in-memory store."""
        self._client = memory_client()
        # In-memory clients share data within a process, so each store needs its own name.
        self._collection = self._client.create_collection(
            name=f"chatboxrag-{uuid.uuid4().hex}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        # Index metadata; written to index.json once save() exists.
        self._chunking: dict[str, Any] | None = None
        self._embedding_model: str | None = None
        self._parents: dict[str, ParentRecord] = {}
        # Cleaned pages per document hash, for reindex(); kept as loaded.
        self._pages: dict[str, LoadedPDF] = {}

    def add(
        self,
        chunks: Sequence[Chunk],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[LoadedPDF] = (),
    ) -> None:
        """Store chunks, replacing earlier chunks of the same documents.

        Raises:
            ValueError: The number of chunks and embeddings differs.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return

        hashes = {chunk.file_hash for chunk in chunks}
        old_ids: set[str] = set()
        for file_hash in hashes:
            old_ids.update(self._collection.get(where={"file_hash": file_hash}, include=[])["ids"])
        old_parents = {pid for pid, p in self._parents.items() if p.file_hash in hashes}

        size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), size):
            batch = chunks[start : start + size]
            self._collection.upsert(
                ids=[c.id for c in batch],
                # A child keeps its own (embedded) text; its parent's is in self._parents.
                documents=[c.text if c.parent is None else c.embed_text for c in batch],
                metadatas=[_metadata(c) for c in batch],
                embeddings=_as_vectors(embeddings[start : start + size]),
            )

        new_parents = {c.parent.id: c.parent for c in chunks if c.parent is not None}
        self._parents.update(new_parents)
        for doc in documents:
            self._pages[doc.file_hash] = doc

        # Delete leftovers only after writing, so a failed write keeps the old data.
        stale = old_ids - {chunk.id for chunk in chunks}
        if stale:
            self._collection.delete(ids=sorted(stale))
        for parent_id in old_parents - set(new_parents):
            del self._parents[parent_id]

    def search(
        self,
        query_embedding: Sequence[float],
        k: int,
        files: Sequence[str] | None = None,
    ) -> list[SearchHit]:
        """Return up to ``k`` most similar chunks, best first.

        Args:
            query_embedding: Vector of the question, from the same model as the chunks.
            k: Maximum number of results.
            files: Only search these file names; ``None`` searches everything.

        Raises:
            ConfigError: ``k`` is not positive.
        """
        if k <= 0:
            raise ConfigError(f"top_k must be positive, got {k}.")
        if self.count() == 0 or (files is not None and not files):
            return []

        # mypy cannot match this literal against Chroma's recursive ``Where`` type.
        where = None if files is None else cast("Where", {"file": {"$in": list(files)}})
        result = self._collection.query(
            query_embeddings=_as_vectors([query_embedding]),
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        documents, metadatas, distances = (
            result["documents"],
            result["metadatas"],
            result["distances"],
        )
        assert documents is not None and metadatas is not None and distances is not None
        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], documents[0], metadatas[0], distances[0], strict=True
        ):
            parent_id = meta.get("parent_id")
            parent = None if parent_id is None else self._parents.get(str(parent_id))
            child_index = meta.get("child_index")
            chunk = Chunk(
                id=chunk_id,
                text=text if parent is None else parent.text,
                file=str(meta["file"]),
                file_hash=str(meta["file_hash"]),
                page=int(str(meta["page"])),
                page_end=int(str(meta.get("page_end", meta["page"]))),
                embed_text=text,
                parent=parent,
                child_index=None if child_index is None else int(str(child_index)),
            )
            hits.append(SearchHit(chunk=chunk, score=1.0 - distance))
        return hits

    def documents(self) -> list[DocumentInfo]:
        """List the indexed documents, sorted by file name."""
        metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        counts = Counter((str(m["file"]), str(m["file_hash"])) for m in metadatas)
        parents = Counter(p.file_hash for p in self._parents.values())
        out = []
        for (file, file_hash), n in sorted(counts.items()):
            info = DocumentInfo(file, file_hash, n, parents[file_hash])
            if doc := self._pages.get(file_hash):
                info = replace(
                    info,
                    n_pages=len(doc.pages),
                    description=doc.description,
                    description_source=doc.description_source,
                )
            out.append(info)
        return out

    def remove(self, file_hash: str) -> None:
        """Delete all chunks and parents of one document; unknown hashes are ignored."""
        self._collection.delete(where={"file_hash": file_hash})
        for parent_id in [pid for pid, p in self._parents.items() if p.file_hash == file_hash]:
            del self._parents[parent_id]
        self._pages.pop(file_hash, None)

    def describe(
        self, file_hash: str, description: str, source: DescriptionSource = "user"
    ) -> None:
        """Replace the description of an indexed document."""
        self._pages[file_hash] = replace(
            self._pages[file_hash], description=description, description_source=source
        )

    def stored_documents(self) -> list[LoadedPDF]:
        """The cleaned pages of every indexed document, sorted by file name then hash."""
        return sorted(self._pages.values(), key=lambda doc: (doc.file, doc.file_hash))

    def embedding_model(self) -> str | None:
        """Label of the embedding model that made the stored vectors, if recorded."""
        return self._embedding_model

    def set_embedding_model(self, label: str) -> None:
        """Record which embedding model made the stored vectors."""
        self._embedding_model = label

    def close(self) -> None:
        """Delete the collection and forget parents and pages."""
        self._client.delete_collection(self._collection.name)
        self._parents.clear()
        self._pages.clear()

    def dimension(self) -> int:
        """Numbers per stored vector; 0 when nothing is stored."""
        got = self._collection.get(limit=1, include=["embeddings"])
        vectors = got["embeddings"]
        return 0 if vectors is None or len(vectors) == 0 else len(vectors[0])

    def snapshot(self) -> tuple[list[Chunk], np.ndarray, list[ParentRecord]]:
        """Every stored chunk with its vector, and every parent, in a stable order.

        Chunks are ordered by document (file name, then hash), then by chunk index
        (parent index, then child index). Row ``i`` of the array belongs to chunk ``i``.
        The array has shape ``(n_chunks, dimension)``; it is empty when nothing is stored.
        """
        got = self._collection.get(include=["documents", "metadatas", "embeddings"])
        ids, texts, metas = got["ids"], got["documents"], got["metadatas"]
        vectors = got["embeddings"]
        if not ids or texts is None or metas is None or vectors is None:
            return [], np.zeros((0, 0), dtype=np.float32), []
        rank = {doc.file_hash: i for i, doc in enumerate(self.stored_documents())}

        def order(chunk_id: str) -> tuple[int, ...]:
            file_hash, _, rest = chunk_id.partition(":")
            return (rank.get(file_hash, len(rank)), *(int(p) for p in rest.split(".")))

        chunks: list[Chunk] = []
        sequence = sorted(range(len(ids)), key=lambda i: order(ids[i]))
        for i in sequence:
            meta = metas[i]
            parent = self._parents.get(str(meta["parent_id"])) if "parent_id" in meta else None
            text = str(texts[i])
            chunks.append(
                Chunk(
                    id=ids[i],
                    text=text if parent is None else parent.text,
                    file=str(meta["file"]),
                    file_hash=str(meta["file_hash"]),
                    page=int(cast(int, meta["page"])),
                    page_end=int(cast(int, meta["page_end"])),
                    embed_text=text,
                    parent=parent,
                    child_index=int(cast(int, meta["child_index"])) if parent else None,
                )
            )
        ordered = np.asarray(vectors, dtype=np.float32)[sequence]
        parents = sorted(self._parents.values(), key=lambda p: order(p.id))
        return chunks, ordered, parents

    def parents(self) -> list[ParentRecord]:
        """All stored parents, sorted by ID."""
        return [self._parents[pid] for pid in sorted(self._parents)]

    def has_parents(self) -> bool:
        """Whether the stored chunks are children of separately stored parents."""
        return bool(self._parents)

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self._collection.count()

    def chunking_info(self) -> dict[str, Any] | None:
        """Name and settings of the chunker that built the index, if recorded."""
        return None if self._chunking is None else dict(self._chunking)

    def set_chunking_info(self, info: dict[str, Any]) -> None:
        """Record the chunker name and settings with the index."""
        self._chunking = dict(info)


def _metadata(chunk: Chunk) -> dict[str, str | int]:
    """Chroma metadata of a chunk (Chroma does not accept ``None`` values)."""
    meta: dict[str, str | int] = {
        "file": chunk.file,
        "file_hash": chunk.file_hash,
        "page": chunk.page,
        "page_end": chunk.page_end,
    }
    if chunk.parent is not None and chunk.child_index is not None:
        meta["parent_id"] = chunk.parent.id
        meta["child_index"] = chunk.child_index
    return meta


def _as_vectors(embeddings: Sequence[Sequence[float]]) -> list[Sequence[float] | Sequence[int]]:
    """Copy vectors into the list type that Chroma's signatures expect."""
    return [list(vector) for vector in embeddings]
