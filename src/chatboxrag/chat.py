"""ChatboxRAG facade: a thin layer over the other modules."""

import logging
import math
import warnings
from collections.abc import Sequence
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from chatboxrag.chunking import (
    CHUNK_SETTING_NAMES,
    chunk_pdf,
    chunking_info,
    embedded_size,
    ignored_settings,
    make_chunker,
)
from chatboxrag.config import RAGConfig, context_budget_problem, resolve
from chatboxrag.errors import ChatboxRAGError, ConfigError
from chatboxrag.graph import (
    answer_question,
    build_graph,
    retrieve_sources,
    select_sources,
    stream_answer,
)
from chatboxrag.loaders import find_pdfs, load_pdf
from chatboxrag.models import (
    DEFAULT_EMBEDDINGS,
    DEFAULT_LLM,
    ModelChecker,
    OllamaEmbedder,
    build_chat_model,
    parse_model_name,
    resolve_url,
    warn_if_remote,
)
from chatboxrag.prompts import (
    build_prompt,
    check_template,
    normalize_rules,
    preset_rules,
    validate_rule,
    warn_if_large,
)
from chatboxrag.store import ChromaStore, plan_add
from chatboxrag.types import AddResult, Answer, AnswerStream, CheckResult, Source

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
        base_url: str | None = None,
    ) -> None:
        """Set up an empty index.

        If a model is missing or Ollama is not running, a warning is logged and the
        object is still created; the calls that need the model raise later.

        Args:
            llm: ``ollama:<model>``, or a ready LangChain chat model.
            embeddings: ``ollama:<model>``, or a ready LangChain embeddings object.
            config: Settings; anything unset uses its fallback.
            base_url: Ollama address; defaults to ``OLLAMA_HOST``, then localhost.

        Raises:
            ConfigError: A model name, address or setting is invalid.
        """
        config = config or RAGConfig()
        self._settings = resolve(config)
        llm_name = parse_model_name(llm) if isinstance(llm, str) else None
        embeddings_name = parse_model_name(embeddings) if isinstance(embeddings, str) else None
        url = resolve_url(base_url)
        if llm_name or embeddings_name:
            warn_if_remote(url)
        self._warn_ignored(config, llm_name, embeddings_name)

        if isinstance(llm, str):
            llm = build_chat_model(
                parse_model_name(llm),
                url,
                temperature=self._settings.temperature,
                num_ctx=self._settings.num_ctx,
                max_tokens=self._settings.max_tokens,
                seed=self._settings.seed,
                keep_alive=self._settings.keep_alive,
            )
        if isinstance(embeddings, str):
            embeddings = OllamaEmbedder(
                parse_model_name(embeddings), url, self._settings.keep_alive
            )
        self._embeddings = embeddings
        self._checker = ModelChecker(url, llm_name, embeddings_name, self._settings.llm_size_class)
        self._chunk_size_checked = False

        self._chunker = make_chunker(self._settings.chunking, self._settings.chunk)
        self._warn_chunk_settings(config)
        self._store = ChromaStore()
        self._store.set_chunking_info(chunking_info(self._chunker))
        self._graph = build_graph(
            self._store,
            self._embeddings,
            llm,
            top_k=self._settings.top_k,
            min_score=self._settings.min_score,
        )
        self._rules: list[str] = []
        self._template = self._settings.prompt_template
        if self._template is not None:
            warn_if_large(self._rules, self._template, self._settings.num_ctx)
        self._checker.warn_problems()
        self._check_chunk_size()

    def check(self) -> CheckResult:
        """Report whether Ollama is reachable and both models are installed."""
        return self._checker.check()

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
            ModelNotInstalledError: The embedding model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        self._checker.require("embeddings")
        self._check_chunk_size()
        docs = [load_pdf(path) for path in find_pdfs(path_or_paths)]
        plan, outdated = plan_add(
            [(doc.file, doc.file_hash) for doc in docs], self._store.documents()
        )

        new_chunks = []
        for doc, step in zip(docs, plan, strict=True):
            if step.status == "skipped":
                continue
            chunks = chunk_pdf(doc, self._chunker)
            vectors = self._embeddings.embed_documents([chunk.embed_text for chunk in chunks])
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

    def ask(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
    ) -> Answer:
        """Answer a question from the indexed documents.

        Args:
            question: The question. Each call is independent (no chat history).
            files: Only use these file names.
            prompts: Extra rules for this call only, added after the stored rules.

        Raises:
            ConfigError: A rule in ``prompts`` is invalid.
            ModelNotInstalledError: A model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
            ModelError: Ollama reported another failure.
        """
        rules = self._call_rules(prompts)
        self._checker.require("embeddings", "llm")
        return answer_question(
            self._graph, question, self._file_filter(files), rules=rules, template=self._template
        )

    def stream(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
    ) -> AnswerStream:
        """Like ``ask``, but return the answer text piece by piece.

        Iterate the result for the text; its ``sources`` are available at once.
        Errors are the same as for ``ask``; some can occur while iterating.
        """
        rules = self._call_rules(prompts)
        self._checker.require("embeddings", "llm")
        return stream_answer(
            self._graph, question, self._file_filter(files), rules=rules, template=self._template
        )

    def preview_prompt(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
    ) -> str:
        """Return the exact prompt ``ask`` would send, without calling the model.

        Retrieval runs as for ``ask``, so the embedding model is needed.

        Raises:
            ConfigError: A rule in ``prompts`` is invalid.
            ModelNotInstalledError: The embedding model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        rules = self._call_rules(prompts)
        self._checker.require("embeddings")
        sources = select_sources(
            self._store,
            self._embeddings,
            question,
            k=self._settings.top_k,
            files=self._file_filter(files),
            min_score=self._settings.min_score,
        )
        if not sources:
            logger.info("no chunks selected: ask() would answer without calling the model")
        return build_prompt(question, sources, rules, self._template)

    def add_prompt(self, rule: str) -> None:
        """Add a plain-text rule for the model, used from the next question on.

        Raises:
            ConfigError: The rule is not text, is empty, or contains a context tag.
        """
        self._rules.append(validate_rule(rule))
        self._warn_prompt_size(self._rules)

    def add_preset(self, name: str) -> None:
        """Add the rules of a preset from ``PROMPT_PRESETS``; rules already present are skipped.

        Raises:
            ConfigError: No preset has this name.
        """
        self._rules += [
            rule for rule in dict.fromkeys(preset_rules(name)) if rule not in self._rules
        ]
        self._warn_prompt_size(self._rules)

    def list_prompts(self) -> dict[int, str]:
        """The stored rules by number, starting at 1, in the order the model sees them.

        The numbers match the numbered list in the prompt and ``remove_prompt``.
        """
        return dict(enumerate(self._rules, 1))

    def remove_prompt(self, number: int) -> None:
        """Remove the rule with this number from ``list_prompts()`` (the first is 1).

        The rules after it move up one number.

        Raises:
            ConfigError: No rule has this number.
        """
        if isinstance(number, bool) or not isinstance(number, int):
            raise ConfigError(f"number must be a whole number, got {number!r}.")
        if not 1 <= number <= len(self._rules):
            count = len(self._rules)
            valid = f"use 1 to {count}" if count else "there are no rules"
            raise ConfigError(f"no prompt rule number {number}; {valid}.")
        del self._rules[number - 1]

    def clear_prompts(self) -> None:
        """Remove all stored rules."""
        self._rules.clear()

    def set_prompt_template(self, template: str) -> None:
        """Replace the built-in prompt with a full template (advanced).

        The template must use exactly the ``{context}`` and ``{question}`` fields; write
        literal braces as ``{{`` and ``}}``. Stored rules are placed above it, and the
        context is still wrapped in ``<context>`` tags.

        Raises:
            ConfigError: The template is invalid.
        """
        check_template(template)
        self._template = template
        self._warn_prompt_size(self._rules)

    def reset_prompt_template(self) -> None:
        """Go back to the built-in prompt."""
        self._template = None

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
        self._checker.require("embeddings")
        return retrieve_sources(
            self._store,
            self._embeddings,
            question,
            k=self._settings.top_k if k is None else k,
            files=self._file_filter(files),
        )

    def remove(self, file: str) -> bool:
        """Delete one file's chunks. Returns ``False`` if no such file is indexed."""
        hashes = [doc.file_hash for doc in self._store.documents() if doc.file == file]
        for file_hash in hashes:
            self._store.remove(file_hash)
        return bool(hashes)

    def _call_rules(self, prompts: str | Sequence[str] | None) -> list[str]:
        """Stored rules plus the rules for one call; the latter are not stored."""
        extra = normalize_rules(prompts)
        if extra:
            self._warn_prompt_size(self._rules + extra, stacklevel=5)
        return self._rules + extra

    def _warn_prompt_size(self, rules: list[str], stacklevel: int = 4) -> None:
        # stacklevel points the warning at the user's call of the public method.
        warn_if_large(rules, self._template, self._settings.num_ctx, stacklevel=stacklevel)

    def _file_filter(self, files: str | Sequence[str] | None) -> list[str] | None:
        """Normalize a ``files`` argument and warn about names that are not indexed."""
        if files is None:
            return None
        names = [files] if isinstance(files, str) else list(files)
        unknown = sorted(set(names) - set(self.documents))
        if unknown:
            logger.warning("not indexed: %s", ", ".join(unknown))
        return names

    def _check_chunk_size(self) -> None:
        """Warn, once, if chunks may not fit the embedding model."""
        embeddings = self._embeddings
        if self._chunk_size_checked or not isinstance(embeddings, OllamaEmbedder):
            return
        try:
            context = embeddings.context_length()
        except ChatboxRAGError:
            return  # not available yet; try again at the next add()
        self._chunk_size_checked = True
        context = context or embeddings.definition.max_tokens
        # Only embedded text must fit: for parent_child that is a child, not a parent.
        size = embedded_size(self._chunker, self._settings.chunk)
        name = "chunk_size" if size == self._settings.chunk_size else "child_size"
        # 3 characters per token is a cautious estimate.
        if context and math.ceil(size / 3) > context:
            logger.warning(
                "%s %d may not fit embedding model %s (context %d tokens); use about %d or less",
                name,
                size,
                embeddings.model,
                context,
                context * 3,
            )

    def _warn_chunk_settings(self, config: RAGConfig) -> None:
        """Warn about chunking settings the method ignores and an over-full context."""
        chunking = self._settings.chunking
        label = repr(chunking) if isinstance(chunking, str) else "a Chunker object"
        explicit = [name for name in CHUNK_SETTING_NAMES if getattr(config, name) is not None]
        for name in ignored_settings(chunking, self._chunker, explicit):
            warnings.warn(f"{name} is ignored by chunking={label}", UserWarning, stacklevel=3)
        problem = context_budget_problem(self._settings)
        if problem:
            warnings.warn(problem, UserWarning, stacklevel=3)

    @staticmethod
    def _warn_ignored(config: RAGConfig, llm: str | None, embeddings: str | None) -> None:
        """Warn about settings that cannot apply to a ready-made model object."""
        if llm is not None:
            return
        names = ["temperature", "num_ctx", "max_tokens", "seed", "llm_size_class"]
        if embeddings is None:
            names.append("keep_alive")
        ignored = [name for name in names if getattr(config, name) is not None]
        if ignored:
            logger.warning(
                "%s ignored: a chat model object keeps its own settings", ", ".join(ignored)
            )
