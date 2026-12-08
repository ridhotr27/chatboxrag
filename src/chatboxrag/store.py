"""Vector store wrapper around Chroma.

This is the only module that talks to Chroma. It stores and searches vectors that
the caller has already computed; it never embeds text itself.
"""

import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import chromadb
from chromadb.api.types import Where
from chromadb.config import Settings

from chatboxrag.chunking import Chunk
from chatboxrag.errors import ConfigError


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

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Store chunks, replacing earlier chunks of the same documents."""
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

    def count(self) -> int:
        """Return the number of stored chunks."""
        ...


class ChromaStore:
    """In-memory Chroma implementation of ``VectorStore`` using cosine distance."""

    def __init__(self) -> None:
        """Create an empty in-memory store."""
        self._client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        # In-memory clients share data within a process, so each store needs its own name.
        self._collection = self._client.create_collection(
            name=f"chatboxrag-{uuid.uuid4().hex}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Store chunks, replacing earlier chunks of the same documents.

        Raises:
            ValueError: The number of chunks and embeddings differs.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"got {len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return

        old_ids: set[str] = set()
        for file_hash in {chunk.file_hash for chunk in chunks}:
            old_ids.update(self._collection.get(where={"file_hash": file_hash}, include=[])["ids"])

        size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), size):
            batch = chunks[start : start + size]
            self._collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {"file": c.file, "file_hash": c.file_hash, "page": c.page} for c in batch
                ],
                embeddings=_as_vectors(embeddings[start : start + size]),
            )

        # Delete leftovers only after writing, so a failed write keeps the old data.
        stale = old_ids - {chunk.id for chunk in chunks}
        if stale:
            self._collection.delete(ids=sorted(stale))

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
        return [
            SearchHit(
                chunk=Chunk(
                    id=chunk_id,
                    text=text,
                    file=str(meta["file"]),
                    file_hash=str(meta["file_hash"]),
                    page=int(str(meta["page"])),
                ),
                score=1.0 - distance,
            )
            for chunk_id, text, meta, distance in zip(
                result["ids"][0], documents[0], metadatas[0], distances[0], strict=True
            )
        ]

    def documents(self) -> list[DocumentInfo]:
        """List the indexed documents, sorted by file name."""
        metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        counts = Counter((str(m["file"]), str(m["file_hash"])) for m in metadatas)
        return [
            DocumentInfo(file=file, file_hash=file_hash, n_chunks=n)
            for (file, file_hash), n in sorted(counts.items())
        ]

    def remove(self, file_hash: str) -> None:
        """Delete all chunks of one document; unknown hashes are ignored."""
        self._collection.delete(where={"file_hash": file_hash})

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self._collection.count()


def _as_vectors(embeddings: Sequence[Sequence[float]]) -> list[Sequence[float] | Sequence[int]]:
    """Copy vectors into the list type that Chroma's signatures expect."""
    return [list(vector) for vector in embeddings]
