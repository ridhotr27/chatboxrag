"""ChatboxRAG facade: a thin layer over the other modules."""

import logging
from collections.abc import Sequence
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from chatboxrag.chunking import chunk_pdf
from chatboxrag.config import RAGConfig, resolve
from chatboxrag.graph import answer_question, build_graph, retrieve_sources, stream_answer
from chatboxrag.loaders import find_pdfs, load_pdf
from chatboxrag.models import (
    DEFAULT_EMBEDDINGS,
    DEFAULT_LLM,
    build_chat_model,
    build_embeddings,
    embedding_prefixes,
)
from chatboxrag.store import ChromaStore, plan_add
from chatboxrag.types import AddResult, Answer, AnswerStream, Source

logger = logging.getLogger(__name__)


class ChatboxRAG:
    """Add PDFs, then ask questions about them with a local model.

    The index is kept in memory and is lost when Python exits. Instances are not
    safe to share between threads.
    """

    def __init__(
        self,
        llm: str | BaseChatModel = DEFAULT_LLM,
        embeddings: str | Embeddings = DEFAULT_EMBEDDINGS,
        config: RAGConfig | None = None,
    ) -> None:
        """Set up an empty index. Ollama is not contacted yet.

        Args:
            llm: ``ollama:<model>``, or a ready LangChain chat model.
            embeddings: ``ollama:<model>``, or a ready LangChain embeddings object.
            config: Settings; anything unset uses its fallback.

        Raises:
            ConfigError: A model name or setting is invalid.
        """
        config = config or RAGConfig()
        self._settings = resolve(config)

        if isinstance(llm, str):
            llm = build_chat_model(
                llm,
                temperature=self._settings.temperature,
                num_ctx=self._settings.num_ctx,
                max_tokens=self._settings.max_tokens,
                seed=self._settings.seed,
            )
        else:
            ignored = [
                name
                for name in ("temperature", "num_ctx", "max_tokens", "seed")
                if getattr(config, name) is not None
            ]
            if ignored:
                logger.warning(
                    "%s ignored: a chat model object keeps its own settings", ", ".join(ignored)
                )

        self._document_prefix, self._query_prefix = embedding_prefixes(embeddings)
        if isinstance(embeddings, str):
            embeddings = build_embeddings(embeddings)
        self._embeddings = embeddings

        self._store = ChromaStore()
        self._graph = build_graph(
            self._store,
            self._embeddings,
            llm,
            top_k=self._settings.top_k,
            min_score=self._settings.min_score,
            prompt_template=self._settings.prompt_template,
            query_prefix=self._query_prefix,
        )

    @property
    def documents(self) -> list[str]:
        """Names of the indexed files, sorted."""
        return sorted({doc.file for doc in self._store.documents()})

    def add(self, path_or_paths: str | Path | Sequence[str | Path]) -> list[AddResult]:
        """Index a PDF, a list of PDFs, or the PDFs in a folder.

        All files are read and embedded before anything is stored, so if one of
        them fails, the index stays as it was.

        Args:
            path_or_paths: A file, a folder, or a list of them.

        Returns:
            One result per file, in order.

        Raises:
            PDFNotFoundError: A path does not exist.
            InvalidPDFError: A file is not a readable PDF.
            EmptyPDFError: A PDF has no usable text or is encrypted.
            ConfigError: Two different files in this call have the same name.
        """
        docs = [load_pdf(path) for path in find_pdfs(path_or_paths)]
        plan, outdated = plan_add(
            [(doc.file, doc.file_hash) for doc in docs], self._store.documents()
        )

        new_chunks = []
        for doc, step in zip(docs, plan, strict=True):
            if step.status == "skipped":
                continue
            chunks = chunk_pdf(doc, self._settings.chunk_size, self._settings.chunk_overlap)
            vectors = self._embeddings.embed_documents(
                [self._document_prefix + chunk.text for chunk in chunks]
            )
            new_chunks.append((chunks, vectors))

        # Write new data first, then drop what it replaced.
        for chunks, vectors in new_chunks:
            self._store.add(chunks, vectors)
        for file_hash in outdated - {step.file_hash for step in plan if step.status != "skipped"}:
            self._store.remove(file_hash)

        counts = {doc.file_hash: doc.n_chunks for doc in self._store.documents()}
        return [
            AddResult(step.file, step.status, counts[step.file_hash], step.indexed_as)
            for step in plan
        ]

    def ask(self, question: str, files: str | Sequence[str] | None = None) -> Answer:
        """Answer a question from the indexed documents.

        Args:
            question: The question. Each call is independent (no chat history).
            files: Only use these file names.
        """
        return answer_question(self._graph, question, self._file_filter(files))

    def stream(self, question: str, files: str | Sequence[str] | None = None) -> AnswerStream:
        """Like ``ask``, but return the answer text piece by piece.

        Iterate the result for the text; its ``sources`` are available at once.
        """
        return stream_answer(self._graph, question, self._file_filter(files))

    def search(
        self,
        question: str,
        k: int | None = None,
        files: str | Sequence[str] | None = None,
    ) -> list[Source]:
        """Return the closest chunks without calling the model.

        ``min_score`` is not applied, so the scores can be used to choose it.

        Args:
            question: What to search for.
            k: Number of results; defaults to ``top_k``.
            files: Only search these file names.
        """
        return retrieve_sources(
            self._store,
            self._embeddings,
            question,
            k=self._settings.top_k if k is None else k,
            files=self._file_filter(files),
            query_prefix=self._query_prefix,
        )

    def remove(self, file: str) -> bool:
        """Delete one file's chunks. Returns ``False`` if no such file is indexed."""
        hashes = [doc.file_hash for doc in self._store.documents() if doc.file == file]
        for file_hash in hashes:
            self._store.remove(file_hash)
        return bool(hashes)

    def _file_filter(self, files: str | Sequence[str] | None) -> list[str] | None:
        """Normalize a ``files`` argument and warn about names that are not indexed."""
        if files is None:
            return None
        names = [files] if isinstance(files, str) else list(files)
        unknown = sorted(set(names) - set(self.documents))
        if unknown:
            logger.warning("not indexed: %s", ", ".join(unknown))
        return names
