"""Chunk documents and embed them in batches: the shared core of ``add()`` and ``reindex()``.

Everything here works on values handed in, so a failure leaves nothing half done: the
callers store the result only after the whole job succeeded.
"""

import sys
import time
from collections.abc import Callable, Sequence

from langchain_core.embeddings import Embeddings

from chatboxrag import recommend
from chatboxrag.chunking import Chunk, Chunker, chunk_pdf, chunking_info
from chatboxrag.errors import ConfigError, ModelError
from chatboxrag.loaders import LoadedPDF
from chatboxrag.store import ChromaStore

# ``progress(done, total)`` counts chunks. ``True`` prints to stderr; a function is called.
ProgressCallback = Callable[[int, int], None]
Progress = bool | ProgressCallback | None

# What the callers produce for each document: its chunks and one vector per chunk.
Embedded = tuple[LoadedPDF, list[Chunk], list[list[float]]]


class StderrProgress:
    """A simple progress line on stderr; no dependency, nothing from the documents."""

    def __init__(self) -> None:
        """Start without having printed anything."""
        self._last_step = -1

    def __call__(self, done: int, total: int) -> None:
        """Show ``done`` of ``total`` chunks."""
        if total <= 0:
            return
        percent = 100 * done // total
        line = f"embedding {done}/{total} chunks ({percent}%)"
        if sys.stderr.isatty():
            sys.stderr.write("\r" + line + ("\n" if done >= total else ""))
        elif done >= total or percent // 10 > self._last_step:
            self._last_step = percent // 10
            sys.stderr.write(line + "\n")
        sys.stderr.flush()


class StderrCompareProgress:
    """Progress of ``compare()`` on stderr: the plan with an estimate, then each index.

    Nothing from the documents is printed, only counts, times and setting labels.
    """

    def __init__(self) -> None:
        """Start the clock."""
        self._started = time.perf_counter()
        self._last_step = -1

    def start(self, configs: int, indexes: int, chunks: int) -> None:
        """Say what will be built."""
        sys.stderr.write(
            f"compare: {configs} configurations, {indexes} index(es) to build, "
            f"{chunks} chunks to embed\n"
        )
        sys.stderr.flush()

    def index(self, number: int, total: int, label: str) -> None:
        """Say which index is being built."""
        sys.stderr.write(f"index {number}/{total}: {label}\n")
        sys.stderr.flush()

    def __call__(self, done: int, total: int) -> None:
        """Show ``done`` of ``total`` chunks over all indexes, with the time left."""
        if total <= 0:
            return
        percent = 100 * done // total
        elapsed = time.perf_counter() - self._started
        left = ""
        if 0 < done < total:
            seconds = elapsed / done * (total - done)
            left = f", about {seconds / 60:.0f} min left" if seconds >= 90 else ", under 2 min left"
        line = f"embedding {done}/{total} chunks ({percent}%){left}"
        if done >= total or percent // 10 > self._last_step:
            self._last_step = percent // 10
            sys.stderr.write(line + "\n")
            sys.stderr.flush()


def make_progress(progress: Progress) -> ProgressCallback | None:
    """Turn the ``progress`` argument into a callback, or ``None`` for no progress.

    Raises:
        ConfigError: The value is neither a bool, ``None`` nor a function.
    """
    if progress is None or progress is False:
        return None
    if progress is True:
        return StderrProgress()
    if callable(progress):
        return progress
    raise ConfigError(
        f"progress must be True, False, None or a function taking (done, total); got {progress!r}."
    )


def chunk_documents(docs: Sequence[LoadedPDF], chunker: Chunker) -> list[list[Chunk]]:
    """Split every document; one list of chunks per document, in order."""
    return [chunk_pdf(doc, chunker) for doc in docs]


def embed_chunks(
    embeddings: Embeddings,
    groups: Sequence[Sequence[Chunk]],
    *,
    progress: ProgressCallback | None = None,
    batch_size: int | None = None,
) -> list[list[list[float]]]:
    """Embed the ``embed_text`` of all chunks in batches; one vector list per group.

    The progress callback gets ``(done, total)`` before the first batch and after each
    one. If it raises, nothing is returned, so a caller can use it to cancel.

    Raises:
        ModelError: The model returned a different number of vectors than texts.
    """
    size = batch_size or recommend.EMBED_BATCH_SIZE
    texts = [chunk.embed_text for group in groups for chunk in group]
    total = len(texts)
    vectors: list[list[float]] = []
    if progress:
        progress(0, total)
    for start in range(0, total, size):
        batch = texts[start : start + size]
        result = embeddings.embed_documents(batch)
        if len(result) != len(batch):
            raise ModelError(
                f"the embedding model returned {len(result)} vectors for {len(batch)} texts."
            )
        vectors.extend(result)
        if progress:
            progress(len(vectors), total)

    out: list[list[list[float]]] = []
    position = 0
    for group in groups:
        out.append(vectors[position : position + len(group)])
        position += len(group)
    return out


def chunk_and_embed(
    docs: Sequence[LoadedPDF],
    chunker: Chunker,
    embeddings: Embeddings,
    *,
    progress: ProgressCallback | None = None,
    batch_size: int | None = None,
) -> list[Embedded]:
    """Chunk and embed documents; nothing is stored."""
    groups = chunk_documents(docs, chunker)
    vectors = embed_chunks(embeddings, groups, progress=progress, batch_size=batch_size)
    return [(doc, chunks, vecs) for doc, chunks, vecs in zip(docs, groups, vectors, strict=True)]


def rebuild_store(
    docs: Sequence[LoadedPDF],
    chunker: Chunker,
    embeddings: Embeddings,
    embedding_label: str,
    *,
    progress: ProgressCallback | None = None,
    batch_size: int | None = None,
) -> ChromaStore:
    """Build a complete new store from stored pages.

    If anything fails or is interrupted, the half-built store is deleted and the error
    is raised; the caller's current store is never touched.
    """
    store = ChromaStore()
    try:
        for doc, chunks, vectors in chunk_and_embed(
            docs, chunker, embeddings, progress=progress, batch_size=batch_size
        ):
            if not chunks:
                raise ConfigError(
                    f"the chunker produced no chunks for {doc.file!r}; the old index was kept"
                )
            store.add(chunks, vectors, [doc])
        store.set_chunking_info(chunking_info(chunker))
        store.set_embedding_model(embedding_label)
    except BaseException:
        store.close()
        raise
    return store
