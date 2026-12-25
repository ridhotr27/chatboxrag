"""ChatboxRAG facade: a thin layer over the other modules."""

import contextlib
import logging
import math
import statistics
import sys
import tempfile
import time
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from chatboxrag.catalog import (
    SUMMARY_MAX_TOKENS,
    check_description,
    check_meanings,
    summarize,
)
from chatboxrag.chunking import (
    CHUNK_SETTING_NAMES,
    chunking_info,
    embedded_size,
    ignored_settings,
    make_chunker,
)
from chatboxrag.config import (
    MODEL_SETTINGS,
    IndexStatus,
    RAGConfig,
    context_budget_problem,
    explicit_settings,
    format_config,
    merge_config,
    resolve,
    settings_values,
    stale_description,
)
from chatboxrag.docstats import document_stats
from chatboxrag.embedtest import Candidate, StderrTestProgress, run_embedding_test
from chatboxrag.errors import (
    ChatboxRAGError,
    ConfigError,
    EmbeddingMismatchError,
    HistoryError,
    ModelError,
    ModelNotInstalledError,
    TableError,
    did_you_mean,
)
from chatboxrag.evaluate import (
    Question,
    best_config,
    check_configs,
    check_questions,
    config_label,
    read_questions,
    run_answers,
    run_searches,
    set_values,
    unique_labels,
)
from chatboxrag.export import extract_tables, read_rag, write_rag
from chatboxrag.formats import TABLES_DB, IndexData, make_limits, select_documents
from chatboxrag.graph import (
    JudgeRoute,
    answer_question,
    build_graph,
    retrieve_sources,
    select_sources,
    stream_answer,
)
from chatboxrag.hardware import read_hardware
from chatboxrag.history import HISTORY_FILE, HistoryStore, ImportedHistory, record_stream
from chatboxrag.ingest import (
    Progress,
    StderrCompareProgress,
    chunk_and_embed,
    chunk_documents,
    embed_chunks,
    make_progress,
    rebuild_store,
)
from chatboxrag.loaders import LoadedPDF, find_pdfs, load_pdf
from chatboxrag.models import (
    DEFAULT_EMBEDDINGS,
    DEFAULT_LLM,
    LocalChatOllama,
    ModelChecker,
    OllamaEmbedder,
    build_chat_model,
    gpu_share,
    is_local,
    is_multilingual,
    known_size,
    list_models,
    missing_message,
    model_context,
    normalize,
    parse_model_name,
    redact_url,
    resolve_url,
    size_class,
    warn_if_remote,
)
from chatboxrag.persist import read_folder, write_folder
from chatboxrag.prompts import (
    build_prompt,
    check_template,
    fallback_search,
    history_pairs,
    normalize_rules,
    preset_rules,
    validate_rule,
    warn_if_large,
)
from chatboxrag.recommend import (
    EMBED_TEST_SAMPLE,
    HISTORY_TURNS,
    MAX_EMBED_TEST_SAMPLE,
    MIN_EMBED_TEST_SAMPLE,
    QUESTION_MAX_TOKENS,
    DocumentStats,
    ModelSize,
    TableStats,
    documents_advice,
    embed_test_candidates,
    embedding_advice,
    history_advice,
    method_key,
    model_advice,
    num_ctx_hint,
    outdated_by,
    recommend_settings,
    routing_advice,
    settings_to_apply,
    tables_advice,
)
from chatboxrag.routing import (
    JUDGE_MIN_BILLIONS,
    ROUTE_MAX_TOKENS,
    choose_route,
    judge_route,
)
from chatboxrag.sql import TableReply, answer_table
from chatboxrag.store import ChromaStore, plan_add
from chatboxrag.tables import TableRecord, TableStore, extra_installed, require_extra
from chatboxrag.types import (
    AddResult,
    Answer,
    AnswerStream,
    CheckResult,
    CompareReport,
    ConfigChange,
    DocumentSummary,
    EmbeddingTest,
    EvalReport,
    ModelStatus,
    Recommendation,
    Route,
    SessionInfo,
    SizeClass,
    Source,
    TableInfo,
    Turn,
    TurnSource,
)

logger = logging.getLogger(__name__)

# "Not given" for configure(llm=..., embeddings=...), where None would also be a value.
_KEEP: Any = object()
# Settings that only change how the chat model is built.
_MODEL_SETTINGS = ("temperature", "num_ctx", "max_tokens", "seed", "keep_alive")
# Settings after which the embedding-context check should run again.
_SIZE_SETTINGS = ("chunking", "chunk_size", "child_size", "parent_chunking")
# Answer length for the judge: YES or NO and one short sentence.
JUDGE_MAX_TOKENS = 80


class _Closed:
    """Takes the place of the index and history of a closed object."""

    def __getattr__(self, name: str) -> Any:
        raise ConfigError("this ChatboxRAG was closed with close(); create or load a new one.")


def _shorten(text: str, limit: int = 80) -> str:
    """A rule from a file, made safe to show in a message."""
    clean = "".join(ch if ch.isprintable() else "?" for ch in text)
    return clean if len(clean) <= limit else clean[:limit] + "..."


def _chunking_text(info: dict[str, Any] | None) -> str:
    """``recursive chunk_size=800 ...`` for messages."""
    if not info:
        return "unknown"
    return " ".join([str(info["name"]), *(f"{k}={v}" for k, v in info["settings"].items())])


def same_model(first: str, second: str) -> bool:
    """Whether two model labels name the same model (``name`` and ``name:latest`` are one)."""
    prefix = "ollama:"
    if first.startswith(prefix) and second.startswith(prefix):
        return normalize(first[len(prefix) :]) == normalize(second[len(prefix) :])
    return first == second


def _label(model: object, name: str | None) -> str:
    """How a model is shown: ``ollama:<name>``, or the class of a ready-made object."""
    return f"ollama:{name}" if name is not None else f"<{type(model).__name__} object>"


def _pick_model(name: str, given: Any, configured: str | None, default: str) -> Any:
    """The model from the argument or from ``RAGConfig``; both must agree if both are set."""
    if given is None:
        return configured or default
    if configured is None or (isinstance(given, str) and same_model(given, configured)):
        return given
    shown = given if isinstance(given, str) else f"<{type(given).__name__} object>"
    raise ConfigError(
        f"{name} is given twice, as ChatboxRAG({name}={shown!r}) and "
        f"RAGConfig({name}={configured!r}); give it once."
    )


class ChatboxRAG:
    """Add PDFs, then ask questions about them with a local model.

    The index is kept in memory and is lost when Python exits. Instances are not
    safe to share between threads.
    """

    def __init__(
        self,
        llm: str | BaseChatModel | None = None,
        embeddings: str | Embeddings | None = None,
        config: RAGConfig | None = None,
        base_url: str | None = None,
    ) -> None:
        """Set up an empty index.

        If a model is missing or Ollama is not running, a warning is logged and the
        object is still created; the calls that need the model raise later.

        Args:
            llm: ``ollama:<model>``, or a ready LangChain chat model. ``None`` uses
                ``config.llm``, else ``ollama:qwen2.5:7b``.
            embeddings: ``ollama:<model>``, or a ready LangChain embeddings object.
                ``None`` uses ``config.embeddings``, else ``ollama:nomic-embed-text``.
            config: Settings; anything unset uses its fallback.
            base_url: Ollama address; defaults to ``OLLAMA_HOST``, then localhost.

        Raises:
            ConfigError: A model name, address or setting is invalid, or a model is
                given both here and in ``config`` with different values.
        """
        config = config or RAGConfig()
        llm = _pick_model("llm", llm, config.llm, DEFAULT_LLM)
        embeddings = _pick_model("embeddings", embeddings, config.embeddings, DEFAULT_EMBEDDINGS)
        # The models are tracked below, so the stored config never holds them.
        config = replace(config, llm=None, embeddings=None)
        self._config = config
        self._settings = resolve(config)
        llm_name = parse_model_name(llm) if isinstance(llm, str) else None
        embeddings_name = parse_model_name(embeddings) if isinstance(embeddings, str) else None
        url = resolve_url(base_url)
        self._url = url
        if llm_name or embeddings_name:
            warn_if_remote(url)
        self._warn_ignored(config, llm_name, embeddings_name)

        # Models made here, also replaced ones: a stream may still use them. close() closes them.
        self._opened: list[LocalChatOllama | OllamaEmbedder] = []
        if isinstance(llm, str):
            llm = self._open_llm(
                parse_model_name(llm),
                url,
                temperature=self._settings.temperature,
                num_ctx=self._settings.num_ctx,
                max_tokens=self._settings.max_tokens,
                seed=self._settings.seed,
                keep_alive=self._settings.keep_alive,
            )
        if isinstance(embeddings, str):
            embeddings = self._open_embedder(
                parse_model_name(embeddings), url, self._settings.keep_alive
            )
        self._llm: BaseChatModel = llm
        self._llm_name = llm_name
        # The same model with other options, for a route or a summary (see _helper_llm).
        self._helpers: dict[tuple[Any, ...], BaseChatModel] = {}
        self._model_label = _label(llm, llm_name)
        self._detected_size: SizeClass = size_class(llm_name) if llm_name else "small"
        # The embedder that made the index (``_embeddings``) can differ from the one that is
        # set (``_target_*``) until reindex(): questions must use the index's own model.
        self._embeddings: Embeddings = embeddings
        self._embeddings_name = embeddings_name
        self._embeddings_label = _label(embeddings, embeddings_name)
        self._target_embeddings: Embeddings = embeddings
        self._target_name = embeddings_name
        self._target_label = self._embeddings_label
        self._checker = ModelChecker(url, llm_name, embeddings_name, self._settings.llm_size_class)
        self._recommended: set[str] = set()  # settings from recommend(apply=True)
        self._chunk_size_checked = False
        # Seconds and PDF pages spent building the index by add()/reindex(), and the
        # documents they cover; evaluate() reports it only if they match the index.
        self._index_timing: tuple[float, int, frozenset[str]] = (0.0, 0, frozenset())

        self._chunker = make_chunker(self._settings.chunking, self._settings.chunk)
        self._warn_chunk_settings(config)
        self._store = ChromaStore()
        self._store.set_chunking_info(chunking_info(self._chunker))
        self._store.set_embedding_model(self._embeddings_label)
        self._graph = self._build_graph()
        self._history = HistoryStore()
        self._tables = TableStore()
        self._session_id: str | None = None  # the current conversation, once there is one
        self._rules: list[str] = []
        self._template = self._settings.prompt_template
        if self._template is not None:
            warn_if_large(self._rules, self._template, self._settings.num_ctx)
        self._checker.warn_problems()
        self._check_chunk_size()

    def close(self) -> None:
        """Release the index, the history and the tables. Afterwards the object cannot be used.

        The connections to Ollama are closed too, except those of model objects you passed in.
        What was not saved is lost. Safe to call twice. A ``with`` block
        does this at its end: ``with ChatboxRAG() as rag: ...``.
        """
        if isinstance(self._store, _Closed):
            return
        closed: Any = _Closed()
        store, self._store = self._store, closed
        history, self._history = self._history, closed
        tables, self._tables = self._tables, closed
        self._graph = closed
        history.close()
        tables.close()
        store.close()
        for model in self._opened:
            model.close()

    def _open_llm(self, name: str, url: str, **options: Any) -> BaseChatModel:
        """A chat model in Ollama that ``close()`` disconnects."""
        model = build_chat_model(name, url, **options)
        self._opened.append(model)
        return model

    def _helper_llm(self, max_tokens: int) -> BaseChatModel:
        """The chat model with temperature 0 and a short reply; a ready-made one as it is."""
        if self._llm_name is None:
            return self._llm
        # The same num_ctx as for answers: another one can make Ollama load the model again.
        num_ctx, keep_alive = self._settings.num_ctx, self._settings.keep_alive
        key = (self._llm_name, max_tokens, num_ctx, keep_alive)
        if key not in self._helpers:
            self._helpers[key] = self._open_llm(
                self._llm_name,
                self._url,
                temperature=0.0,
                num_ctx=num_ctx,
                max_tokens=max_tokens,
                seed=None,
                keep_alive=keep_alive,
            )
        return self._helpers[key]

    def _open_embedder(self, name: str, url: str, keep_alive: int) -> OllamaEmbedder:
        """An embedding model in Ollama that ``close()`` disconnects."""
        model = OllamaEmbedder(name, url, keep_alive)
        self._opened.append(model)
        return model

    def __enter__(self) -> "ChatboxRAG":
        """Return the object itself; the ``with`` block closes it."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the object."""
        self.close()

    def check(self) -> CheckResult:
        """Report whether Ollama is reachable and both models are installed."""
        return self._checker.check()

    @property
    def documents(self) -> list[str]:
        """Names of the indexed files, sorted."""
        return sorted({doc.file for doc in self._store.documents()})

    def document_info(self) -> list[DocumentSummary]:
        """Counts for each indexed file, sorted by name.

        ``n_chunks`` counts the embedded chunks: with ``parent_child`` these are the
        children, and the parents are counted in ``n_parents``.
        """
        return [
            DocumentSummary(
                doc.file,
                doc.n_pages,
                doc.n_chunks,
                doc.n_parents,
                doc.description,
                doc.description_source,
            )
            for doc in self._store.documents()
        ]

    @property
    def needs_reindex(self) -> bool:
        """Whether the index was built with other chunking or embedding settings."""
        return self._stale() is not None

    def add(
        self,
        path_or_paths: str | Path | Sequence[str | Path],
        *,
        description: str | None = None,
        describe: str = "auto",
        progress: Progress = None,
    ) -> list[AddResult]:
        """Index a PDF, a list of PDFs, or the PDFs in a folder.

        All files are read and embedded before anything is stored, so if one of
        them fails, the index stays as it was.

        Args:
            path_or_paths: A file, a folder, or a list of them.
            description: What the document is about, in up to 1,000 characters; only with one
                PDF. For a PDF that is already indexed, it replaces the description.
            describe: How to make a description when you give none. ``"auto"`` uses the title,
                the headings and the frequent words. ``"model"`` asks the chat model for a
                short summary of the start of each PDF (one call each); it never replaces a
                description from you. ``document_info()`` shows the result. The model reads
                it when it has to choose between documents and tables.
            progress: ``True`` prints progress to stderr; a function ``f(done, total)``
                is called with chunk counts. If the function raises, ``add`` stops
                and the index stays as it was.

        Returns:
            One result per file, in order.

        Raises:
            PDFNotFoundError: A path does not exist.
            InvalidPDFError: A file is not a readable PDF.
            EmptyPDFError: A PDF has no usable text or needs a password to open.
            ConfigError: Two different files in this call have the same name, the
                index is out of date (run ``reindex()``), or ``description`` is invalid or
                given for several PDFs, or ``describe`` is unknown.
            ModelNotInstalledError: The embedding model is not installed, or with
                ``describe="model"`` the chat model.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        callback = make_progress(progress)
        about = None if description is None else check_description(description)
        if describe not in ("auto", "model"):
            raise ConfigError(f"describe must be 'auto' or 'model'; got {describe!r}.")
        summaries = describe == "model" and about is None
        started = time.perf_counter()
        self._sync_empty_index()
        self._checker.require("embeddings", *(["llm"] if summaries else []))
        stale = self._stale()
        if stale:
            raise ConfigError(
                f"the index is out of date (built with {stale[0]}; now set to {stale[1]}). "
                "Run reindex() before adding more documents."
            )
        self._check_chunk_size()
        paths = find_pdfs(path_or_paths)
        if about is not None and len(paths) != 1:
            raise ConfigError(
                f"description= is for one PDF; got {len(paths)}. Add them one by one."
            )
        docs = [load_pdf(path) for path in paths]
        if about is not None:
            docs = [replace(docs[0], description=about, description_source="user")]
        plan, outdated = plan_add(
            [(doc.file, doc.file_hash) for doc in docs], self._store.documents()
        )

        todo = [doc for doc, step in zip(docs, plan, strict=True) if step.status != "skipped"]
        embedded = chunk_and_embed(todo, self._chunker, self._embeddings, progress=callback)
        summarizing = time.perf_counter()
        written = self._summaries(docs) if summaries else {}
        started += time.perf_counter() - summarizing  # not part of the index time

        # Write new data first, then drop what it replaced.
        for doc, chunks, vectors in embedded:
            self._store.add(chunks, vectors, [doc])
        for file_hash in outdated - {step.file_hash for step in plan if step.status != "skipped"}:
            self._store.remove(file_hash)
        if about is not None:  # also for content that was skipped
            self._store.describe(docs[0].file_hash, about)
        for file_hash, summary in written.items():
            self._store.describe(file_hash, summary, "model")
        seconds, pages, timed = self._index_timing
        self._index_timing = (
            seconds + time.perf_counter() - started,
            pages + sum(doc.page_count for doc in todo),
            timed | {doc.file_hash for doc in todo},
        )

        counts = {doc.file_hash: doc.n_chunks for doc in self._store.documents()}
        return [
            AddResult(step.file, step.status, counts[step.file_hash], step.indexed_as)
            for step in plan
        ]

    def describe_document(self, file: str, description: str) -> None:
        """Change the description of an indexed document.

        Nothing is embedded again and the index does not become out of date.
        ``document_info()`` shows the result; ``save()`` keeps it.

        Args:
            file: Name of the document, as in ``documents``.
            description: What the document is about, in 1 to 1,000 characters.

        Raises:
            ConfigError: The document is not indexed, or the description is invalid.
        """
        hashes = {doc.file: doc.file_hash for doc in self._store.documents()}
        if not isinstance(file, str) or file not in hashes:
            raise ConfigError(f"there is no document {file!r}.{did_you_mean(file, hashes)}")
        self._store.describe(hashes[file], check_description(description))

    def _summaries(self, docs: Sequence[LoadedPDF]) -> dict[str, str]:
        """Descriptions by the chat model, by file hash; not where the user wrote one."""
        own = {doc.file_hash for doc in self._store.documents() if doc.description_source == "user"}
        llm = self._helper_llm(SUMMARY_MAX_TOKENS)
        out, failed = {}, []
        for doc in {doc.file_hash: doc for doc in docs}.values():
            if doc.file_hash in own:
                continue
            summary = ""
            try:
                pages = [page.text for page in doc.pages]
                summary = summarize(pages, llm, num_ctx=self._settings.num_ctx)
            except Exception as error:  # noqa: BLE001  # the PDF can be used without a summary
                logger.warning("summarizing a document failed (%s)", type(error).__name__)
            if summary:
                out[doc.file_hash] = summary
            else:
                failed.append(doc.file)
        if failed:
            warnings.warn(
                f"the model wrote no summary for {', '.join(failed)}: the automatic or earlier "
                "description is used.",
                UserWarning,
                stacklevel=3,
            )
        return out

    def ask(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
        *,
        source: str = "auto",
        session_id: str | None = None,
        use_history: bool | None = None,
    ) -> Answer:
        """Answer a question from the indexed documents, or from the tables.

        When there are both, rules look at the words of the question to choose one (never
        both); ``Answer.route`` says which and why. The words are English. When the rules cannot
        decide, the chat model is asked (one short extra call), if it has more than 1 billion
        parameters according to Ollama. The size of a model object you passed in is unknown: it
        is asked only if you set ``llm_size_class`` to ``"small"``, ``"medium"`` or ``"large"``.
        When nothing decides, the documents are used and ``Answer.route.guessed`` is true: give
        ``source`` to decide yourself.

        With ``history=True`` the question and answer are stored, and the model sees the last
        ``history_turns`` turns of the conversation. A follow-up question is first rewritten so
        that search can understand it (``rewrite_followups``); ``Answer.search_question`` is the
        text that was searched. If the history cannot be read or written, the question is still
        answered, with a warning.

        For a table question the model writes one SQL query over the tables. It is checked and
        run read-only, and the model puts the rows into words; no rows or a single value need no
        model for that. ``Answer.table`` has the SQL and the rows. Models under about 3B often
        write wrong SQL, so read it when the answer matters.

        Args:
            question: The question.
            files: Only use these file names. The answer then comes from the documents.
            prompts: Extra rules for this call only, added after the stored rules. For tables
                they apply to the answer text, not to the SQL.
            source: ``"documents"`` or ``"table"``; ``"auto"`` chooses.
            session_id: Store the turn in this conversation (ids are in ``sessions()``);
                ``None`` uses the current one. It does not change which one is current.
            use_history: ``False`` answers this question on its own (it is still stored);
                ``None`` follows the settings.

        Raises:
            ConfigError: A rule in ``prompts`` is invalid, ``session_id`` is unknown, or
                ``session_id`` or ``use_history=True`` is given while history is off. Or
                ``source="table"`` without tables or with ``files``.
            QueryError: For tables: no SQL worked, also after one retry, or it took too long.
            TableError: The stored tables cannot be read.
            ModelNotInstalledError: A model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
            ModelError: Ollama reported another failure.
        """
        rules = self._call_rules(prompts)
        self._check_session(session_id, use_history)
        route = self._route(source, files)
        self._prepare(route, stacklevel=4)
        asked_at = datetime.now(UTC)
        answer = answer_question(
            self._graph,
            question,
            self._file_filter(files),
            rules=rules,
            template=self._template,
            history=self._earlier_turns(session_id, use_history, stacklevel=3),
            route=route,
            choose_route=None if route else self._choose_route,
            judge_route=None if route else self._route_judge(),
            ask_tables=self._ask_tables,
        )
        if route is None and answer.route and answer.route.source == "documents":
            self._warn_stale(stacklevel=3)
        if not self._settings.history:
            return answer
        stored_in = self._store_turn(question, answer, asked_at, session_id, stacklevel=3)
        return replace(answer, session_id=stored_in)

    def stream(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
        *,
        source: str = "auto",
        session_id: str | None = None,
        use_history: bool | None = None,
    ) -> AnswerStream:
        """Like ``ask``, but return the answer text piece by piece.

        Iterate the result for the text; everything else is available at once (a follow-up
        question is rewritten, and the SQL for a table question runs, during this call).
        Errors are the same as for ``ask``; some can occur while iterating. With
        ``history=True`` the turn is stored when the answer has been read to the end.
        """
        rules = self._call_rules(prompts)
        self._check_session(session_id, use_history)
        route = self._route(source, files)
        self._prepare(route, stacklevel=4)
        asked_at = datetime.now(UTC)
        answer = stream_answer(
            self._graph,
            question,
            self._file_filter(files),
            rules=rules,
            template=self._template,
            history=self._earlier_turns(session_id, use_history, stacklevel=3),
            route=route,
            choose_route=None if route else self._choose_route,
            judge_route=None if route else self._route_judge(),
            ask_tables=self._ask_tables,
        )
        if route is None and answer.route and answer.route.source == "documents":
            self._warn_stale(stacklevel=3)
        if not self._settings.history:
            return answer

        def store(text: str) -> None:
            whole = Answer(text, answer.sources, route=answer.route, table=answer.table)
            self._store_turn(question, whole, asked_at, session_id, stacklevel=4)

        return AnswerStream(
            answer.sources,
            record_stream(answer, store),
            answer.search_question,
            answer.route,
            answer.table,
        )

    def new_session(self) -> str:
        """Start a new conversation and make it the current one.

        Returns:
            Its id, for ``session_id`` in ``ask()``, ``history()`` and ``clear_history()``.

        Raises:
            ConfigError: History is off.
            HistoryError: The history cannot be written.
        """
        if not self._settings.history:
            raise ConfigError("history is off; turn it on with configure(history=True).")
        session_id = uuid.uuid4().hex
        self._history.add_session(session_id)
        self._session_id = session_id
        return session_id

    def sessions(self) -> list[SessionInfo]:
        """The stored conversations, the one used last first.

        Raises:
            HistoryError: The history cannot be read.
        """
        return self._history.sessions()

    def history(self, session_id: str | None = None) -> list[Turn]:
        """The turns of a conversation, oldest first.

        Args:
            session_id: An id from ``sessions()``; ``None`` is the current conversation.

        Raises:
            ConfigError: There is no conversation with that id.
            HistoryError: The history cannot be read.
        """
        self._check_stored(session_id)
        wanted = session_id or self._session_id
        return [] if wanted is None else self._history.turns(wanted)

    def clear_history(self, session_id: str | None = None, *, all_sessions: bool = False) -> int:
        """Delete a conversation from the history, also from the file of a saved index.

        Args:
            session_id: An id from ``sessions()``; ``None`` is the current conversation.
            all_sessions: Delete every conversation instead.

        Returns:
            How many turns were deleted.

        Raises:
            ConfigError: There is no conversation with that id, or both arguments are given.
            HistoryError: The history cannot be written.
        """
        if all_sessions:
            if session_id is not None:
                raise ConfigError("give session_id or all_sessions=True, not both.")
            return self._history.clear()
        self._check_stored(session_id)
        wanted = session_id or self._session_id
        return 0 if wanted is None else self._history.clear(wanted)

    def preview_prompt(
        self,
        question: str,
        files: str | Sequence[str] | None = None,
        prompts: str | Sequence[str] | None = None,
        *,
        session_id: str | None = None,
    ) -> str:
        """Return the exact prompt ``ask`` would send, without calling the model.

        Retrieval runs as for ``ask``, so the embedding model is needed. A follow-up question
        is not rewritten, because that needs the model: the search uses the previous question
        plus this one, so ``ask`` can find other chunks.

        Args:
            question: The question.
            files: Only use these file names.
            prompts: Extra rules for this call only.
            session_id: Preview a question in this conversation; ``None`` is the current one.

        Raises:
            ConfigError: A rule in ``prompts`` is invalid, or ``session_id`` is unknown.
            ModelNotInstalledError: The embedding model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        rules = self._call_rules(prompts)
        self._check_session(session_id)
        self._checker.require("embeddings")
        self._warn_stale(stacklevel=3)
        history = self._earlier_turns(session_id, None, stacklevel=3)
        sources = select_sources(
            self._store,
            self._embeddings,
            fallback_search(question, history) if history else question,
            k=self._settings.top_k,
            files=self._file_filter(files),
            min_score=self._settings.min_score,
        )
        if not sources:
            logger.info("no chunks selected: ask() would answer without calling the model")
        return build_prompt(question, sources, rules, self._template, history)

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
        self._config = replace(self._config, prompt_template=template)
        self._warn_prompt_size(self._rules)

    def reset_prompt_template(self) -> None:
        """Go back to the built-in prompt."""
        self._template = None
        self._config = replace(self._config, prompt_template=None)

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
        self._warn_stale(stacklevel=3)
        return retrieve_sources(
            self._store,
            self._embeddings,
            question,
            k=self._settings.top_k if k is None else k,
            files=self._file_filter(files),
        )

    def evaluate(
        self,
        questions: str | Path | Sequence[Mapping[str, Any]],
        *,
        answers: bool = False,
        judge_llm: str | BaseChatModel | None = None,
    ) -> EvalReport:
        """Check how well search, and optionally the answers, do on your test questions.

        Each question is searched with the current settings (``top_k`` chunks, only in
        its ``file`` if given). Search is correct when a returned chunk holds the correct
        answer and, if ``page`` is given, a returned chunk is from that page. The index is
        not changed.

        With ``answers=True`` each question is also asked as ``ask()`` does (stored prompt
        rules included) and the reply is checked: first whether it says it does not know,
        then an automatic match for short answers, then the AI judge (approximate) for the
        rest. "Answer correct" needs every key fact and nothing contradicting it; for a
        question with ``answer=None`` "I don't know" is correct.

        Args:
            questions: A list of dicts with ``question``, ``answer`` (``None`` when the
                documents cannot answer it), and optionally ``file`` and ``page``; or the
                path of a ``.json`` or ``.csv`` file with the same fields.
            answers: Also ask each question and check the answer (much slower).
            judge_llm: The model that judges answers, ``ollama:<model>`` or a chat model
                object; ``None`` uses the chat model. A model of size class ``tiny`` (such as
                ``qwen2:0.5b``) is refused as a judge.

        Returns:
            An ``EvalReport``; ``print(report)`` shows the summary and what went wrong.

        Raises:
            ConfigError: A question is invalid (the message names it and the field), the
                file cannot be read, no documents are indexed, or the judge is too small.
            ModelNotInstalledError: A needed model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        started = time.perf_counter()
        checked = self._eval_questions(questions)
        judge, judge_label = self._judge_model(judge_llm) if answers else (None, None)
        self._checker.require("embeddings", "llm") if answers else self._checker.require(
            "embeddings"
        )
        self._warn_stale(stacklevel=3)
        results = run_searches(self._store, self._embeddings, checked, self._settings.top_k)
        if answers:
            results = run_answers(
                self._graph, results, judge, rules=self._rules, template=self._template
            )

        settings = {
            "embeddings": self._embeddings_label,
            "chunking": self._chunker.name,
            "chunk_size": self._settings.chunk.chunk_size,
            "top_k": self._settings.top_k,
        }
        if answers:
            settings["llm"] = self._model_label
        index_seconds, index_pages, timed = self._index_timing
        measured = timed == {doc.file_hash for doc in self._store.documents()}
        return EvalReport(
            results=results,
            settings=settings,
            search_seconds_median=statistics.median(r.search_seconds for r in results),
            total_seconds=time.perf_counter() - started,
            index_seconds=index_seconds if measured else None,
            index_pages=index_pages if measured else None,
            answers=answers,
            judge=judge_label,
        )

    def compare(
        self,
        questions: str | Path | Sequence[Mapping[str, Any]],
        configs: Sequence[RAGConfig],
        *,
        answers: bool = False,
        judge_llm: str | BaseChatModel | None = None,
        progress: Progress = None,
    ) -> CompareReport:
        """Test several settings on your questions and find the best.

        Each config changes only the settings it sets; the others stay as they are now.
        For each config an index is built aside from the stored page text (the PDFs are
        not needed), with its index time measured, then every question is searched and
        scored as in ``evaluate()``. Configs that need the same index (same embedding
        model and chunking) share it. Your own index and settings are never changed:
        apply the winner with ``rag.reindex(**result.best)``.

        Args:
            questions: As for ``evaluate()``: a list of dicts or a ``.json`` / ``.csv`` path.
            configs: The ``RAGConfig`` objects to test, for example
                ``[RAGConfig(), RAGConfig(embeddings="ollama:bge-m3", top_k=8)]``.
            answers: Also ask and check the answers, as ``evaluate(answers=True)``; then a
                config's ``llm`` is used to answer.
            judge_llm: The judge for every config, as in ``evaluate()``; ``None`` uses the
                current chat model (not each config's).
            progress: ``True`` prints the plan, an estimate and progress to stderr. A
                function ``f(done, total)`` gets chunk counts over all indexes, first
                ``(0, total)`` before any work; if it raises, ``compare`` stops.

        Returns:
            A ``CompareReport``; ``print(result)`` shows the table and the best config.

        Raises:
            ConfigError: A question or config is invalid, no documents are indexed, or the
                judge is too small.
            ModelNotInstalledError: A model is not installed (all are checked first).
            OllamaUnreachableError: Ollama cannot be reached.
        """
        started = time.perf_counter()
        configs = check_configs(configs)
        printer = StderrCompareProgress() if progress is True else None
        callback = printer or make_progress(progress)
        checked = self._eval_questions(questions)
        docs = self._store.stored_documents()
        if {doc.file_hash for doc in self._store.documents()} - {doc.file_hash for doc in docs}:
            raise ConfigError(
                "some indexed documents have no stored pages, so they cannot be compared; "
                "add the PDFs again."
            )

        # Plan every config; all checks happen before the first index is built.
        plans = []
        for config in configs:
            changes = {
                name: getattr(config, name)
                for name in set_values(config)
                if name not in MODEL_SETTINGS
            }
            changes.update(self._outdated(changes))
            resolved = resolve(merge_config(self._config, changes))
            chunker = make_chunker(resolved.chunking, resolved.chunk)
            name = self._target_name
            if config.embeddings is not None:
                name = parse_model_name(config.embeddings)
            label = self._target_label if config.embeddings is None else f"ollama:{name}"
            key = (label, repr(sorted(chunking_info(chunker)["settings"].items())), chunker.name)
            plans.append((resolved, chunker, name, label, key))
        for name in dict.fromkeys(plan[2] for plan in plans if plan[2] is not None):
            ModelChecker(self._url, None, name).require("embeddings")
        judge, judge_label = self._judge_model(judge_llm) if answers else (None, None)
        llms: list[tuple[BaseChatModel, str] | None] = [None] * len(configs)
        if answers:
            for llm_name in dict.fromkeys(parse_model_name(c.llm) for c in configs if c.llm):
                ModelChecker(self._url, llm_name, None).require("llm")
            if any(config.llm is None for config in configs):
                self._checker.require("llm")
            llms = [self._config_llm(c, plan[0]) for c, plan in zip(configs, plans, strict=True)]

        groups: dict[tuple[str, str, str], list[int]] = {}
        for number, plan in enumerate(plans):
            groups.setdefault(plan[4], []).append(number)
        sizes = {
            key: sum(len(chunks) for chunks in chunk_documents(docs, plans[members[0]][1]))
            for key, members in groups.items()
        }
        total = sum(sizes.values())
        if printer is not None:
            printer.start(len(configs), len(groups), total)
        elif callback is not None:
            callback(0, total)  # the estimate; raising here cancels before any work

        reports: list[EvalReport | None] = [None] * len(configs)
        shared: list[int | None] = [None] * len(configs)
        pages = sum(doc.page_count for doc in docs)
        done_before = 0
        for step, (key, members) in enumerate(groups.items(), 1):
            first = members[0]
            resolved, chunker, name, label, _ = plans[first]
            embeddings = (
                self._target_embeddings
                if label == self._target_label
                else self._open_embedder(name or "", self._url, resolved.keep_alive)
            )
            if printer is not None:
                printer.index(step, len(groups), config_label(configs[first]))

            def report_done(done: int, _total: int, offset: int = done_before) -> None:
                if callback is not None:
                    callback(offset + done, total)

            built = time.perf_counter()
            store = rebuild_store(docs, chunker, embeddings, label, progress=report_done)
            index_seconds = time.perf_counter() - built
            try:
                for number in members:
                    searched = time.perf_counter()
                    settings = plans[number][0]
                    results = run_searches(store, embeddings, checked, settings.top_k)
                    report_settings: dict[str, Any] = {
                        "embeddings": label,
                        "chunking": chunker.name,
                        "chunk_size": resolved.chunk.chunk_size,
                        "top_k": settings.top_k,
                    }
                    model = llms[number]
                    if model is not None:
                        graph = build_graph(
                            store,
                            embeddings,
                            model[0],
                            top_k=settings.top_k,
                            min_score=settings.min_score,
                        )
                        template = settings.prompt_template or self._template
                        results = run_answers(
                            graph, results, judge, rules=self._rules, template=template
                        )
                        report_settings["llm"] = model[1]
                    reports[number] = EvalReport(
                        results=results,
                        settings=report_settings,
                        search_seconds_median=statistics.median(r.search_seconds for r in results),
                        total_seconds=index_seconds + time.perf_counter() - searched,
                        index_seconds=index_seconds,
                        index_pages=pages,
                        answers=answers,
                        judge=judge_label,
                    )
                    shared[number] = None if number == first else first
            finally:
                store.close()
            done_before += sizes[key]

        done = [report for report in reports if report is not None]
        return CompareReport(
            labels=unique_labels([config_label(config) for config in configs]),
            reports=done,
            settings=[set_values(config) for config in configs],
            shared_with=shared,
            best_index=best_config(done),
            total_seconds=time.perf_counter() - started,
        )

    def _judge_model(self, judge_llm: Any) -> tuple[BaseChatModel, str]:
        """The model that judges answers; a ``tiny`` model is refused before any work."""
        too_small = (
            "{label} is too small to judge answers reliably (size class tiny). Pass "
            "judge_llm='ollama:<model>' with a model of about 7B or more, for example "
            "'ollama:qwen2.5:7b'."
        )
        if judge_llm is None:
            if self._llm_name is None:
                return self._llm, self._model_label
            if self._size_class == "tiny":
                raise ConfigError(too_small.format(label=self._model_label))
            name = self._llm_name
        elif isinstance(judge_llm, BaseChatModel):
            return judge_llm, _label(judge_llm, None)
        elif isinstance(judge_llm, str):
            name = parse_model_name(judge_llm)
            installed = list_models(self._url)  # raises if the server cannot be reached
            found = next((m for m in installed if normalize(m.name) == normalize(name)), None)
            if found is None:
                raise ModelNotInstalledError(missing_message(name, [m.name for m in installed]))
            if size_class(name, found.parameter_size) == "tiny":
                raise ConfigError(too_small.format(label=f"ollama:{name}"))
        else:
            raise ConfigError(
                "judge_llm must be 'ollama:<name>', a LangChain chat model object or None; "
                f"got {type(judge_llm).__name__}."
            )
        judge = self._open_llm(
            name,
            self._url,
            temperature=0.0,
            num_ctx=self._settings.num_ctx,
            max_tokens=JUDGE_MAX_TOKENS,
            seed=None,
            keep_alive=self._settings.keep_alive,
        )
        return judge, f"ollama:{name}"

    def _config_llm(self, config: RAGConfig, settings: Any) -> tuple[BaseChatModel, str]:
        """The chat model that answers for one ``compare()`` config."""
        name = parse_model_name(config.llm) if config.llm else self._llm_name
        unchanged = all(
            getattr(settings, key) == getattr(self._settings, key) for key in _MODEL_SETTINGS
        )
        if name is None or (config.llm is None and unchanged):
            return self._llm, self._model_label
        llm = self._open_llm(
            name,
            self._url,
            temperature=settings.temperature,
            num_ctx=settings.num_ctx,
            max_tokens=settings.max_tokens,
            seed=settings.seed,
            keep_alive=settings.keep_alive,
        )
        return llm, f"ollama:{name}"

    def _eval_questions(self, questions: Any) -> list[Question]:
        """Read and check test questions against the indexed files."""
        if isinstance(questions, Mapping):
            raise ConfigError("questions must be a list of dicts (or a file path), not one dict.")
        rows = read_questions(questions) if isinstance(questions, str | Path) else questions
        indexed = self.documents
        checked = check_questions(rows, indexed)
        if not indexed:
            raise ConfigError("no documents are indexed: add() PDFs first.")
        return checked

    def remove(self, file: str) -> bool:
        """Delete one file's chunks. Returns ``False`` if no such file is indexed."""
        hashes = [doc.file_hash for doc in self._store.documents() if doc.file == file]
        for file_hash in hashes:
            self._store.remove(file_hash)
        return bool(hashes)

    # --- tables ----------------------------------------------------------------------

    def add_table(
        self,
        path: str | Path,
        name: str | None = None,
        sheet: str | None = None,
        *,
        description: str | None = None,
        columns: Mapping[str, str] | None = None,
    ) -> list[TableInfo]:
        """Store a CSV, Excel (``.xlsx``, ``.xlsm``) or Parquet file as a table.

        Needs the ``[tables]`` extra. The data is copied, so the file is not needed later. The
        first row of a CSV file or a sheet is the header. Only the values of a workbook are
        read: a formula gives its saved result, and macros never run. A file of more than
        100 MB gives a warning, and one above ``max_table_bytes`` is refused.

        The model that writes the SQL sees ``description`` and ``columns``: explain names that
        are short or unclear. Meanings can also be in a JSON file next to the table file, named
        ``<file name without its ending>.columns.json``: ``{"disc_pct": "discount in percent"}``.

        Args:
            path: The file. CSV must be UTF-8.
            name: Name of the table: lowercase letters, digits and ``_``. ``None`` makes one
                from the file name (and the sheet name).
            sheet: Only this sheet of a workbook; ``None`` makes a table of every sheet with data.
            description: What the table holds, in up to 1,000 characters. For a workbook it is
                given to every sheet.
            columns: What columns mean: column name to a text of up to 300 characters. It wins
                over the JSON file, column by column.

        Returns:
            The new tables. If one cannot be added, none is.

        Raises:
            ExtraNotInstalledError: The ``[tables]`` extra is not installed.
            TableError: The file or its ``.columns.json`` cannot be read completely, or is too big.
            ConfigError: The name is invalid or taken, there is no such sheet, or ``description``
                or ``columns`` is invalid or names a column that does not exist.
        """
        require_extra()
        added, notes = self._tables.add(
            Path(path),
            name,
            sheet,
            self._settings.max_table_bytes,
            "" if description is None else check_description(description),
            {} if columns is None else check_meanings(columns, "columns="),
        )
        for note in notes:
            warnings.warn(note, UserWarning, stacklevel=2)
        return added

    @property
    def tables(self) -> list[str]:
        """Names of the stored tables, sorted. Needs the ``[tables]`` extra."""
        require_extra()
        return self._tables.names()

    def table_info(self) -> list[TableInfo]:
        """Source, rows and columns of each table, sorted by name."""
        require_extra()
        return [record.info for record in self._tables.records()]

    def describe_table(
        self,
        name: str,
        *,
        description: str | None = None,
        columns: Mapping[str, str | None] | None = None,
    ) -> None:
        """Change the description or the column meanings of a stored table.

        The data is not read again and the index does not become out of date. ``table_info()``
        shows the result; ``save()`` keeps it.

        Args:
            name: The table.
            description: What the table holds, in up to 1,000 characters; ``None`` keeps the
                description it has.
            columns: What columns mean, as in ``add_table()``. Columns you do not name keep
                their meaning; ``None`` as a meaning removes it.

        Raises:
            ExtraNotInstalledError: The ``[tables]`` extra is not installed.
            ConfigError: There is no such table or column, a text is invalid, or nothing was
                given to change. Nothing is changed then.
        """
        require_extra()
        if description is None and columns is None:
            raise ConfigError("describe_table() needs description= or columns=.")
        about = None if description is None else check_description(description)
        self._tables.describe(name, about, columns)

    def remove_table(self, name: str) -> bool:
        """Delete a table. Returns ``False`` if there is none with that name."""
        require_extra()
        return self._tables.remove(name)

    # --- settings --------------------------------------------------------------------

    def get_config(self) -> dict[str, Any]:
        """The settings in use, resolved: nothing is ``None`` unless ``None`` is meant.

        ``min_score``, ``seed`` and ``prompt_template`` can be ``None`` (off, not set,
        built-in prompt). ``chunker`` holds the name and settings of the chunking method,
        and ``llm_size_class`` is the override or an estimate from the model name. No
        call to Ollama is made. The dict is a copy: changing it changes nothing.
        """
        return self._values()

    def show_config(self) -> None:
        """Print the settings in groups, how the index was built and whether it is stale.

        Values that differ from the default of the chosen method are marked with ``*``.
        Only settings and counts are shown, never file names or text from documents.
        """
        docs = self._store.documents()
        info = self._store.chunking_info()
        built = ""
        if docs and info is not None:
            parts = [f"chunking={info['name']!r}"]
            parts += [f"{key}={value!r}" for key, value in info["settings"].items()]
            parts.append(f"embeddings={self._store.embedding_model()}")
            built = " ".join(parts)
        index = IndexStatus(
            n_documents=len(docs),
            n_chunks=sum(doc.n_chunks for doc in docs),
            n_parents=sum(doc.n_parents for doc in docs),
            n_pages=sum(doc.n_pages for doc in docs),
            built_with=built,
            stale=self._stale(),
        )
        chunking = self._config.chunking
        defaults = settings_values(
            resolve(RAGConfig(chunking=chunking if isinstance(chunking, str) else None)),
            self._chunker.name if isinstance(chunking, str) else "recursive",
        )
        defaults.update(llm=DEFAULT_LLM, embeddings=DEFAULT_EMBEDDINGS)
        unused = set(ignored_settings(self._settings.chunking, self._chunker, CHUNK_SETTING_NAMES))
        sys.stdout.write(format_config(self._values(), defaults, unused, index) + "\n")

    def configure(self, **settings: Any) -> ConfigChange:
        """Change settings; everything not named stays as it is.

        Takes the settings of ``RAGConfig`` plus ``llm`` (the chat model) and
        ``embeddings``. A value of ``None`` puts a setting back to automatic. Nothing is
        changed if any value is invalid. ``top_k``, ``min_score``, ``prompt_template``,
        ``seed``, the chat model and the other generation settings apply at once; the
        chunking settings, ``join_pages`` and ``embeddings`` make the index stale until
        ``reindex()``. ``base_url`` can only be set when creating the object.

        Raises:
            ConfigError: An unknown setting, or an invalid value or combination.
            ModelNotInstalledError: The new chat model is not installed (the old one stays).
            OllamaUnreachableError: The new chat model could not be checked.
        """
        return self._configure(settings, stacklevel=3)

    def reindex(self, *, progress: Progress = None, **settings: Any) -> list[DocumentSummary]:
        """Rebuild the index with the current settings, from the stored page text.

        ``reindex(**settings)`` is ``configure(**settings)`` followed by the rebuild. The
        PDF files are not needed. The new index replaces the old one only when it is
        complete; if anything fails or ``progress`` raises, the old index stays usable
        and unchanged (the settings you gave stay set, so call ``reindex()`` again).

        Args:
            progress: ``True`` prints progress to stderr; a function ``f(done, total)``
                is called with chunk counts and may raise to cancel.
            **settings: Settings for ``configure()``.

        Returns:
            The counts of every document in the new index.

        Raises:
            ConfigError: A setting is invalid, or a document has no stored pages.
            ModelNotInstalledError: The embedding model is not installed.
            OllamaUnreachableError: Ollama cannot be reached.
        """
        callback = make_progress(progress)
        started = time.perf_counter()
        if settings:
            self._configure(settings, stacklevel=4)
        docs = self._store.stored_documents()
        indexed = {doc.file_hash for doc in self._store.documents()}
        if indexed - {doc.file_hash for doc in docs}:
            raise ConfigError(
                "some indexed documents have no stored pages, so they cannot be rebuilt; "
                "add the PDFs again."
            )
        if not docs:
            self._sync_empty_index()
            return []
        if self._target_name != self._embeddings_name:
            ModelChecker(self._url, None, self._target_name).require("embeddings")
        else:
            self._checker.require("embeddings")

        new_store = rebuild_store(
            docs,
            self._chunker,
            self._target_embeddings,
            self._target_label,
            progress=callback,
        )
        old_store, self._store = self._store, new_store
        self._use_target_embeddings()  # also rebuilds the graph around the new store
        old_store.close()
        self._chunk_size_checked = False
        self._index_timing = (
            time.perf_counter() - started,
            sum(doc.page_count for doc in docs),
            frozenset(doc.file_hash for doc in docs),
        )
        return self.document_info()

    def save(
        self, path: str | Path, *, overwrite: bool = False, include_history: bool = False
    ) -> None:
        """Write the index to a folder; ``ChatboxRAG.load`` reads it back.

        The folder holds the document text, the chunks, the vectors, the prompt rules and the
        current settings in plain files (JSON, JSON lines and raw float32 numbers), and the
        tables in a DuckDB file. Anyone who
        can read it can read your documents. A ``base_url`` is never written. A stale index is
        saved with both the settings it was built with and the current ones, so it is still
        stale after loading. The folder is written aside and renamed into place, so a failure
        leaves an existing save untouched.

        Args:
            path: The folder to create.
            overwrite: Replace an existing save. A folder that is not a save is never replaced.
                A chat history already in the folder is always kept; ``clear_history()``
                deletes conversations.
            include_history: Also save the chat history (questions and answers, which can
                quote the documents). It is added to a history already in the folder, and
                from then on every turn is written to this folder at once.

        Raises:
            IndexExistsError: The path exists and ``overwrite`` is false.
            ConfigError: ``overwrite`` is true but the path is not a save folder.
            HistoryError: A history to keep or add cannot be read; nothing was changed.
            TableError: The tables cannot be read; nothing was changed.
        """
        data = self._index_data()
        if records := self._tables.records():
            data.tables = records
            data.table_files = {TABLES_DB: self._tables.database()}
        write_folder(path, data, overwrite, self._history if include_history else None)
        self._tables.saved_to(Path(path) / TABLES_DB)
        if include_history:
            old, self._history = self._history, HistoryStore(Path(path) / HISTORY_FILE)
            old.close()

    def export(
        self,
        path: str | Path,
        *,
        files: str | Sequence[str] | None = None,
        include_prompts: bool = False,
        include_settings: bool = False,
        include_history: bool = False,
        include_tables: bool = False,
        overwrite: bool = False,
    ) -> None:
        """Write the index (or some of its documents) to one ``.rag`` file.

        The file is a zip with the document text, chunks, vectors and stored pages in plain
        form: anyone who can read it can read your documents. By default it contains no
        prompt rules, no template and no settings (the manifest records that). A stale index
        is exported as it was built (the build settings only); the current settings are not
        written unless ``include_settings`` is true. ``base_url``, ``keep_alive`` and ``num_ctx``
        are never written. Checksums detect damage; the file is not signed. The file is
        written aside and moved into place, so a failure leaves an existing file untouched.

        Args:
            path: The ``.rag`` file to create.
            files: Only these file names (default: every document).
            include_prompts: Also write the prompt rules and the custom template.
            include_settings: Also write ``top_k``, ``min_score`` and the chunking settings
                in use (never connection settings).
            include_history: Also write the chat history: every stored question and answer, in
                plain text. Not possible together with ``files``.
            include_tables: Also write every table, also when ``files`` selects documents.
            overwrite: Replace an existing ``.rag`` file made by ``export()``.

        Raises:
            ConfigError: A name in ``files`` is not indexed, ``files`` is combined with
                ``include_history``, or the path exists and is not a ``.rag`` file.
            IndexExistsError: The path exists and ``overwrite`` is false.
            HistoryError: The history cannot be read.
            ExtraNotInstalledError: ``include_tables`` without the ``[tables]`` extra.
            TableError: The tables cannot be read, or have too many rows for a ``.rag`` file.
        """
        if include_tables:
            require_extra()
        if include_history and files is not None:
            raise ConfigError(
                "include_history=True needs the whole index: earlier answers can quote documents "
                "that files= leaves out. Export without files=, or without the history."
            )
        data = self._index_data(prompts=include_prompts, settings=False)
        if include_history:
            data.history = self._history.all_turns()
        if include_settings:
            used = set(
                ignored_settings(self._settings.chunking, self._chunker, CHUNK_SETTING_NAMES)
            )
            keep = {"top_k", "min_score", "chunking", *CHUNK_SETTING_NAMES} - used
            values = self._values()
            data.current = {
                "config": {k: values[k] for k in sorted(keep) if values.get(k) is not None}
            }
        if files is not None:
            wanted = [files] if isinstance(files, str) else list(files)
            known = {doc.file: doc.file_hash for doc in data.documents}
            for name in wanted:
                if name not in known:
                    raise ConfigError(
                        f"{name!r} is not indexed.{did_you_mean(name, sorted(known))} "
                        f"Indexed files: {', '.join(sorted(known)) or 'none'}."
                    )
            if not wanted:
                raise ConfigError("files is empty: name at least one indexed file, or use None.")
            data = select_documents(data, {known[name] for name in wanted})
        if not include_tables:
            write_rag(path, data, overwrite)
            return
        with tempfile.TemporaryDirectory(prefix="chatboxrag-export-") as folder:
            parquet = self._tables.export_parquet(Path(folder))
            data.tables = self._tables.records()
            data.table_files = {f"tables/{name}.parquet": file for name, file in parquet.items()}
            write_rag(path, data, overwrite)

    def import_file(
        self,
        path: str | Path,
        *,
        reembed: bool = False,
        replace: bool = False,
        progress: Progress = None,
        include_history: bool = False,
        max_total_bytes: int | None = None,
        max_text_bytes: int | None = None,
        max_vector_bytes: int | None = None,
        max_chunks: int | None = None,
        max_history_bytes: int | None = None,
        max_tables_bytes: int | None = None,
    ) -> list[AddResult]:
        """Add the documents and tables of a ``.rag`` file to this index.

        The file is untrusted: it is checked fully, and only tables are ever extracted, to a
        private temporary folder (see ``export.py``); the limits can be raised with the ``max_*``
        arguments. Nothing is changed unless everything is valid. If the file contains prompt
        rules, a template or settings, they are applied and announced with a warning that says
        exactly what was loaded. Uses this object's own ``base_url`` (a file never carries one).
        Tables in the file are added too, with a warning that lists them. Without the
        ``[tables]`` extra they are left out, and the warning says so.

        Args:
            path: The ``.rag`` file.
            reembed: The file was built with another embedding model: embed its chunk text
                again with this object's model (needs that model; the old vectors are dropped).
            replace: Replace documents that are already indexed (the same content, or another
                version under the same name). Without it, known content is skipped and a
                different document with the same name raises ``ConfigError``. The same holds
                for tables.
            progress: As for ``add()`` (used only with ``reembed``).
            include_history: Also add the chat history in the file, as new conversations (the
                current one stays the same). Conversations already stored here are skipped. A
                warning gives the counts. Needs ``history=True``.
            max_total_bytes: Replaces the limit on the total uncompressed size.
            max_text_bytes: Replaces the limit on each of pages, chunks and parents.
            max_vector_bytes: Replaces the limit on the vectors file.
            max_chunks: Replaces the limit on the number of chunks.
            max_history_bytes: Replaces the limit on the chat history.
            max_tables_bytes: Replaces the limit on the table data, packed and unpacked.

        Returns:
            One result per document in the file.

        Raises:
            IndexFormatError: The file is damaged, edited, over a limit, hostile or not understood.
            EmbeddingMismatchError: Built with another embedding model and ``reembed`` is false.
            ConfigError: The index is stale, its chunking differs from the file's, a name
                clash, or ``include_history`` while history is off.
            HistoryError: The history cannot be written; no document was added.
            TableError: A table is not what the file says; nothing was added.
        """
        if include_history and not self._settings.history:
            raise ConfigError(
                "include_history=True needs history; turn it on with configure(history=True)."
            )
        limits = make_limits(
            max_total_bytes,
            max_text_bytes,
            max_vector_bytes,
            max_chunks,
            max_history_bytes,
            max_tables_bytes,
        )
        callback = make_progress(progress)
        data = read_rag(path, limits)
        self._sync_empty_index()
        stale = self._stale()
        if stale:
            raise ConfigError(
                f"the index is out of date (built with {stale[0]}; now set to {stale[1]}). "
                "Run reindex() before importing."
            )
        mine = self._store.chunking_info()
        if self._store.count() and mine != data.chunking:
            raise ConfigError(
                "this file was built with other chunking settings than this index "
                f"({_chunking_text(data.chunking)} in the file, {_chunking_text(mine)} here). An "
                "index records one chunking setting, so a mix cannot be described or rebuilt. "
                "Import into an empty ChatboxRAG, or run reindex() here with the file's "
                "settings first."
            )
        if data.chunks and not same_model(data.embedding_model, self._target_label):
            if not reembed:
                raise EmbeddingMismatchError(
                    f"this file was built with {data.embedding_model}, but this index uses "
                    f"{self._target_label}. Vectors of different models cannot be mixed. To fix: "
                    f"create the object with embeddings={data.embedding_model!r}, or call "
                    "import_file(path, reembed=True) to embed the file's chunk text again with "
                    f"{self._target_label} (that model must be running)."
                )
            reembed_needed = True
        else:
            reembed_needed = False
            have = self._store.dimension()
            if data.chunks and have and have != data.dimension:
                raise EmbeddingMismatchError(
                    f"the vectors in the file have {data.dimension} numbers but this index has "
                    f"{have}: they come from different models. Use reembed=True."
                )

        indexed = self._store.documents()
        old_hashes = {doc.file_hash for doc in indexed}
        steps: list[tuple[str, str, str, str]] = []  # file, hash, status, indexed_as
        if replace:
            # Re-add every document; whatever holds the same content or the same name goes.
            hashes = {d.file_hash for d in data.documents}
            names = {d.file for d in data.documents}
            old_names = {doc.file for doc in indexed}
            todo = list(data.documents)
            drop = {
                doc.file_hash for doc in indexed if doc.file in names or doc.file_hash in hashes
            } - hashes
            for d in data.documents:
                known = d.file_hash in old_hashes or d.file in old_names
                steps.append((d.file, d.file_hash, "replaced" if known else "added", d.file))
        else:
            plan, outdated = plan_add([(d.file, d.file_hash) for d in data.documents], indexed)
            if any(step.status == "replaced" for step in plan):
                clash = next(step.file for step in plan if step.status == "replaced")
                raise ConfigError(
                    f"a different document named {clash!r} is already indexed. Pass "
                    "replace=True to replace it, or rename one of them."
                )
            todo = [
                d for d, step in zip(data.documents, plan, strict=True) if step.status != "skipped"
            ]
            drop = outdated - {d.file_hash for d in todo}
            steps = [(p.file, p.file_hash, p.status, p.indexed_as) for p in plan]
        rules, template, config = self._import_extras(data)
        new_tables = data.tables if data.tables and extra_installed() else []
        new_tables = self._tables.plan_import(new_tables, replace)

        by_hash: dict[str, list[int]] = {}
        for i, chunk in enumerate(data.chunks):
            by_hash.setdefault(chunk.file_hash, []).append(i)
        groups = [[data.chunks[i] for i in by_hash[d.file_hash]] for d in todo]
        if reembed_needed and todo:
            self._checker.require("embeddings")
            vectors = embed_chunks(self._target_embeddings, groups, progress=callback)
            self._check_new_vectors(vectors)
        else:
            vectors = [data.vectors[by_hash[d.file_hash]].tolist() for d in todo]

        with tempfile.TemporaryDirectory(prefix="chatboxrag-import-") as folder:
            wanted = {f"tables/{record.info.name}.parquet" for record in new_tables}
            members = {name: m for name, m in data.table_members.items() if name in wanted}
            parquet = extract_tables(path, members, Path(folder)) if members else {}
            staged = self._tables.stage_import(new_tables, parquet, limits.max_tables_bytes)

        # --- commit: everything above was checked ---------------------------------------
        was_empty = self._store.count() == 0
        added = [d.file_hash for d in todo if d.file_hash not in old_hashes]
        imported = ImportedHistory([], 0, 0)
        added_tables: list[str] = []
        try:
            for doc, chunks, vecs in zip(todo, groups, vectors, strict=True):
                self._store.add(chunks, vecs, [doc])
            if include_history and data.history:
                imported = self._history.import_sessions(data.history)
            added_tables = self._tables.commit_import(staged)
            for file_hash in drop:
                self._store.remove(file_hash)
            if was_empty and data.chunks:
                self._store.set_chunking_info(data.chunking)
                self._store.set_embedding_model(self._embeddings_label)
        except BaseException:
            for file_hash in added:  # a failure part-way: take back what was newly added
                self._store.remove(file_hash)
            with contextlib.suppress(HistoryError):
                for session_id in imported.session_ids:
                    self._history.clear(session_id)
            self._tables.discard_import(staged)
            with contextlib.suppress(TableError):
                for name in added_tables:
                    self._tables.remove(name)
            raise
        counts = {doc.file_hash: doc.n_chunks for doc in self._store.documents()}
        results = [
            AddResult(file, status, counts.get(file_hash, 0), indexed_as)  # type: ignore[arg-type]
            for file, file_hash, status, indexed_as in steps
        ]
        self._apply_import_extras(rules, template, config)
        self._report_import_history(data, include_history, imported)
        if data.tables:
            self._report_import_tables(data.tables, [record.info.name for record in new_tables])
        self._warn_stale(stacklevel=3)
        return results

    @staticmethod
    def _report_import_history(
        data: IndexData, include_history: bool, imported: ImportedHistory
    ) -> None:
        """Say what happened to the chat history of an imported file."""
        if not include_history:
            if data.history:
                logger.info("the file has a chat history; include_history=True imports it")
            return
        if data.history is None:
            message = "this file contains no chat history; only its documents were imported."
        else:
            message = (
                f"{len(imported.session_ids)} chat session(s) with {imported.n_turns} turn(s) "
                f"were imported from this file; {imported.n_skipped} already stored here were "
                "skipped. Use sessions() to see them and clear_history() to delete them."
            )
        warnings.warn(message, UserWarning, stacklevel=3)

    @staticmethod
    def _report_import_tables(records: list[TableRecord], added: list[str]) -> None:
        """Say which tables of an imported file were added."""
        names = [record.info.name for record in records]
        if not extra_installed():
            message = (
                f"this file contains {len(names)} table(s) that were NOT imported "
                f"({', '.join(names)}): the [tables] extra is missing. Run pip install "
                "'chatboxrag[tables]' and import the file again."
            )
        else:
            message = f"{len(added)} table(s) were imported from this file"
            message += f": {', '.join(added)}." if added else "."
            if len(added) < len(names):
                message += f" {len(names) - len(added)} already stored here were skipped."
            message += " Use table_info() to see them and remove_table() to delete them."
        warnings.warn(message, UserWarning, stacklevel=3)

    def _check_new_vectors(self, vectors: list[list[list[float]]]) -> None:
        """Vectors from the embedding model must all have one size, match the index, be numbers."""
        flat = [vector for group in vectors for vector in group]
        if not flat:
            return
        try:
            array = np.asarray(flat, dtype=np.float32)
        except (ValueError, TypeError) as exc:
            raise ModelError("the embedding model returned vectors of different sizes.") from exc
        have = self._store.dimension()
        if array.ndim != 2 or (have and array.shape[1] != have) or not np.isfinite(array).all():
            raise ModelError(
                "the embedding model returned vectors that do not match this index "
                "(wrong size or not numbers)."
            )

    def _import_extras(self, data: IndexData) -> tuple[list[str], str | None, dict[str, Any]]:
        """Validate the prompt rules, template and settings of a file before anything changes."""
        prompts = data.prompts or {}
        rules = [
            validate_rule(rule)
            for rule in dict.fromkeys(prompts.get("rules", []))
            if rule not in self._rules
        ]
        template = prompts.get("template")
        if template is not None:
            check_template(template)
        config = dict((data.current or {}).get("config", {}))
        if config:
            merged = merge_config(self._config, config)
            make_chunker(resolve(merged).chunking, resolve(merged).chunk)
        return rules, template, config

    def _apply_import_extras(
        self, rules: list[str], template: str | None, config: dict[str, Any]
    ) -> None:
        """Apply what a file carried and say exactly what was loaded (never silently)."""
        if rules:
            self._rules.extend(rules)
            self._warn_prompt_size(self._rules)
            shown = "; ".join(
                f"{i}. {_shorten(r)} [{len(r)} characters]" for i, r in enumerate(self._rules, 1)
            )
            warnings.warn(
                f"this file contains {len(rules)} prompt rule(s); they are active ({shown}). "
                "Use list_prompts() to read them in full and clear_prompts() to remove them.",
                UserWarning,
                stacklevel=3,
            )
        if template is not None:
            self.set_prompt_template(template)
            warnings.warn(
                f"this file contains a custom prompt template ({len(template)} characters); it "
                "is active. Use reset_prompt_template() to remove it.",
                UserWarning,
                stacklevel=3,
            )
        if config:
            self._configure(config, stacklevel=3)
            warnings.warn(
                "this file contains settings; they were applied: "
                + ", ".join(f"{k}={_shorten(repr(v), 40)}" for k, v in config.items())
                + ". Use configure() to change them.",
                UserWarning,
                stacklevel=3,
            )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        llm: str | BaseChatModel | None = None,
        embeddings: str | Embeddings | None = None,
        base_url: str | None = None,
        prompts: str | Sequence[str] | None = None,
        max_total_bytes: int | None = None,
        max_text_bytes: int | None = None,
        max_vector_bytes: int | None = None,
        max_chunks: int | None = None,
        max_tables_bytes: int | None = None,
        **settings: Any,
    ) -> "ChatboxRAG":
        """Reopen an index written by ``save()``.

        Everything is restored: documents, chunks, vectors, stored pages, prompt rules and
        template, and the settings. Nothing is sent to Ollama to read the files; models are
        checked as when creating an object. Overrides: ``llm``, ``base_url`` (never stored in
        the folder), ``prompts`` (replaces the saved rules), any setting of ``configure()``.
        An override that changes the index (chunking settings, ``join_pages``, ``embeddings``)
        makes it stale, with a warning to run ``reindex()``; questions keep using the model
        that made the vectors until then. The folder is untrusted input: it is checked fully
        and the limits can be raised with the ``max_*`` arguments.
        The saved prompt rules, template and settings are restored WITHOUT a warning (it is
        your own saved index): read a folder you did not write with ``inspect_index()`` first.
        With ``history=True`` (saved or given here) a new conversation starts, and its turns are
        written to this folder at once. To continue an old one, pass its id from ``sessions()``
        to ``ask(..., session_id=...)``.

        Raises:
            IndexFormatError: Missing, damaged, edited, over a limit or not understood.
            HistoryError: History is on and the history file in the folder cannot be used.
            ExtraNotInstalledError: The folder has tables and the ``[tables]`` extra is missing.
            TableError: The table file holds anything but the listed tables.
            EmbeddingMismatchError: The index was built with a ready-made embeddings object
                that cannot be recreated and a different model was asked for.
            ConfigError: A saved or overridden setting is invalid, or ``embeddings`` is needed.
        """
        limits = make_limits(
            max_total_bytes,
            max_text_bytes,
            max_vector_bytes,
            max_chunks,
            max_tables_bytes=max_tables_bytes,
        )
        data = read_folder(path, limits)
        # Without the extra this raises: going on without the tables would lose them at the
        # next save().
        tables = TableStore.open_saved(Path(path) / TABLES_DB, data.tables) if data.tables else None
        chat = cls._from_data(data, llm, embeddings, base_url, prompts, settings)
        if tables is not None:
            chat._tables = tables
        chat._history.close()
        chat._history = HistoryStore(Path(path) / HISTORY_FILE)
        if chat._settings.history:
            chat._history.check()
        chat._warn_stale(stacklevel=3)
        return chat

    @classmethod
    def _from_data(
        cls,
        data: IndexData,
        llm: str | BaseChatModel | None,
        embeddings: str | Embeddings | None,
        base_url: str | None,
        prompts: str | Sequence[str] | None,
        settings: dict[str, Any],
    ) -> "ChatboxRAG":
        """Build an object around checked index data (used by ``load``)."""
        saved = data.current or {}
        template = (data.prompts or {}).get("template")
        wanted: dict[str, Any] = dict(saved.get("config", {}))
        if template is not None:
            wanted["prompt_template"] = template
        # Saved values first, then the overrides, validated together (an override can fix a
        # saved value, such as the name of a chunker that is not registered here).
        config = merge_config(RAGConfig(), {**wanted, **settings})

        saved_llm = saved.get("llm")
        if llm is None:
            llm = saved_llm if saved_llm and saved_llm.startswith("ollama:") else DEFAULT_LLM
            if saved_llm and llm != saved_llm:
                warnings.warn(
                    f"the index was saved with {saved_llm}, which cannot be restored; using "
                    f"{DEFAULT_LLM}. Pass llm=... to choose another.",
                    UserWarning,
                    stacklevel=4,
                )
        built = data.embedding_model
        target = embeddings
        if target is None:
            target = saved.get("embeddings", built)
            if not target.startswith("ollama:"):
                if not same_model(target, built):
                    target = built
                if not target.startswith("ollama:"):
                    raise ConfigError(
                        f"the index was built with {built}, a ready-made object that cannot be "
                        "restored from a file. Pass embeddings=<the same model>."
                    )
        target_label = _label(target, parse_model_name(target) if isinstance(target, str) else None)
        if same_model(target_label, built):
            built_arg: str | Embeddings = target
        elif built.startswith("ollama:"):
            built_arg = built
        else:
            raise EmbeddingMismatchError(
                f"the index was built with {built}, a ready-made object that cannot be recreated, "
                f"so it cannot answer questions with {target_label}. Load with "
                "embeddings=<the same model>, then call reindex() to switch to the new one."
            )
        chat = cls(llm, built_arg, config, base_url)
        chat._restore(data)
        if built_arg is not target:
            chat.configure(embeddings=target)
        rules = (
            normalize_rules(prompts)
            if prompts is not None
            else (data.prompts or {}).get("rules", [])
        )
        for rule in rules:
            chat.add_prompt(rule)
        return chat

    def _restore(self, data: IndexData) -> None:
        """Fill the (empty) store with checked index data."""
        rows: dict[str, list[int]] = {}
        for i, chunk in enumerate(data.chunks):
            rows.setdefault(chunk.file_hash, []).append(i)
        for doc in data.documents:
            picked = rows[doc.file_hash]
            self._store.add([data.chunks[i] for i in picked], data.vectors[picked].tolist(), [doc])
        if data.chunks:
            self._store.set_chunking_info(data.chunking)
            self._store.set_embedding_model(self._embeddings_label)

    def _index_data(self, *, prompts: bool = True, settings: bool = True) -> IndexData:
        """The index as plain data for ``save()`` (everything) or ``export()`` (as asked)."""
        chunks, vectors, parents = self._store.snapshot()
        return IndexData(
            embedding_model=self._store.embedding_model() or self._embeddings_label,
            dimension=int(vectors.shape[1]) if chunks else 0,
            chunking=self._store.chunking_info() or chunking_info(self._chunker),
            documents=self._store.stored_documents(),
            chunks=chunks,
            vectors=vectors,
            parents=parents,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            prompts={"rules": list(self._rules), "template": self._template} if prompts else None,
            current={
                "llm": self._model_label,
                "embeddings": self._target_label,
                "config": explicit_settings(self._config),
            }
            if settings
            else None,
        )

    def recommend(
        self,
        query_style: str = "factual",
        *,
        apply: bool = False,
        test_embeddings: bool = False,
        candidates: Sequence[str] | None = None,
        sample: int = EMBED_TEST_SAMPLE,
        progress: Progress = None,
    ) -> Recommendation:
        """Advice on settings, documents, models, history, tables and routing (unverified rules).

        No model is called or loaded. The advice uses the size of the chat model, the context
        window, the embedding model's limit, the language and layout of the stored text, the
        memory of this computer and what the index holds. The stored text is also cut with every
        chunking method, without embedding it, to compare them. Ollama is asked for some of it
        if it is reachable; otherwise names and fixed values are used.

        Args:
            query_style: ``"factual"`` (short answers from one place) or ``"analytical"``.
            apply: Pass the recommended ``settings`` to ``configure()``, but only those you did
                not set yourself. The models and the chunking method are never changed
                and ``reindex()`` is never run:
                ``applied.needs_reindex`` and ``explain()`` say when it is needed. Calling it
                again may replace values it applied before. The embedding test never
                changes the embedding model.
            test_embeddings: Experimental. Also rank embedding models on your documents (about
                a minute per model on a GPU). The chat model writes one question for each of
                ``sample`` passages, and every model searches the same small index for them.
                The result is in ``embedding_test``; your index, settings and models are not
                changed. The questions are easier than real ones: use the ranking, then
                confirm with ``compare()``.
            candidates: Embedding models to test, such as ``["ollama:bge-m3"]``; the one in
                use is always tested. ``None``: the installed models that the embedding
                advice would name (at most 3). Only installed models; none is downloaded.
            sample: Passages to write questions for, 5 to 200.
            progress: For the embedding test: ``True`` prints the plan, an estimate and
                progress to stderr. A function ``f(done, total)`` gets ``(0, total)`` before
                any work; if it raises, the test stops and its indexes are deleted.

        Raises:
            ConfigError: ``query_style`` is not one of the two styles, an embedding-test
                argument is given without ``test_embeddings=True`` or is invalid, there are
                no stored documents to test, or the chat model is too small (tiny).
            ModelNotInstalledError: A candidate is not installed.
            OllamaUnreachableError: Ollama cannot be reached for the embedding test.
        """
        if not test_embeddings and (
            candidates is not None or progress not in (None, False) or sample != EMBED_TEST_SAMPLE
        ):
            raise ConfigError(
                "candidates, sample and progress are for the embedding test: pass "
                "test_embeddings=True as well."
            )
        if test_embeddings:
            tested = self._embed_test_setup(candidates, sample, progress)
        checked = self._checker.check()
        status, settings = checked.llm, self._settings
        tokens = self._embedding_tokens(checked.server_reachable is not False)
        stats = document_stats(
            self._store.stored_documents(),
            embedding_max_tokens=tokens,
            chunk_size=settings.chunk_size if "chunk_size" in self._user_set() else None,
        )
        advice = self._recommend_chunks(query_style, status, stats, tokens)
        size = known_size(self._llm_name, status.parameter_size, settings.llm_size_class)

        share = supported = None
        if self._llm_name is not None and status.installed:
            share = gpu_share(self._url, self._llm_name)
            if self._config.num_ctx is None:
                supported = model_context(self._url, self._llm_name)
        hint = num_ctx_hint(settings.num_ctx, supported)
        hardware = read_hardware()
        name = self._target_name
        named_method = isinstance(settings.chunking, str)
        advice = replace(
            advice,
            reasons=[*advice.reasons, *([hint] if hint else [])],
            documents_advice=documents_advice(
                stats,
                method=self._chunker.name,
                top_k=settings.top_k,
                num_ctx=settings.num_ctx,
                max_tokens=settings.max_tokens,
                embedding_max_tokens=tokens,
            ),
            embedding_advice=embedding_advice(
                name,
                multilingual=name is not None and is_multilingual(name),
                max_tokens=tokens,
                embedded_chars=(
                    embedded_size(self._chunker, settings.chunk) if named_method else None
                ),
                stats=stats,
                installed=self._checker.installed,
                ram_bytes=hardware.ram_bytes if is_local(self._url) else None,
                gpu=share,
            ),
            model_advice=model_advice(
                self._model_label,
                size,
                ram_bytes=hardware.ram_bytes,
                cpu_count=hardware.cpu_count,
                gpu=share,
                local=is_local(self._url),
            ),
        )
        advice = self._recommend_history(advice, size, status.size_class or self._size_class)
        if self._tables.names():
            advice = self._recommend_tables(advice, size, status.parameter_size)
        if test_embeddings:
            names, sample, callback, printer = tested
            ram = hardware.ram_bytes if is_local(self._url) else None
            if names is None:
                installed = [model.name for model in list_models(self._url)]
                names = embed_test_candidates(name, installed, ram_bytes=ram, gpu=share)
            advice = replace(
                advice, embedding_test=self._embedding_test(names, sample, callback, printer)
            )
        return self._apply_recommendation(advice) if apply else advice

    def _embed_test_setup(
        self, candidates: Sequence[str] | None, sample: int, progress: Progress
    ) -> tuple[list[str] | None, int, Any, StderrTestProgress | None]:
        """Check everything the embedding test needs before any work.

        Returns the candidate names (``None``: chosen later from the installed models), the
        sample size, the progress callback and the stderr printer.
        """
        if isinstance(sample, bool) or not isinstance(sample, int):
            raise ConfigError(f"sample must be a whole number; got {sample!r}.")
        if not MIN_EMBED_TEST_SAMPLE <= sample <= MAX_EMBED_TEST_SAMPLE:
            raise ConfigError(
                f"sample must be from {MIN_EMBED_TEST_SAMPLE} to {MAX_EMBED_TEST_SAMPLE}; "
                f"got {sample}."
            )
        names = None
        if candidates is not None:
            if isinstance(candidates, str) or not isinstance(candidates, Sequence):
                raise ConfigError(
                    "candidates must be a list of model names, such as ['ollama:bge-m3']."
                )
            names = []
            for candidate in candidates:
                if not isinstance(candidate, str):
                    raise ConfigError(f"a candidate must be a model name; got {candidate!r}.")
                full = candidate if candidate.startswith("ollama:") else f"ollama:{candidate}"
                names.append(parse_model_name(full))
        printer = StderrTestProgress() if progress is True else None
        callback = printer or make_progress(progress)
        if self._size_class == "tiny":
            raise ConfigError(
                f"{self._model_label} is too small to write test questions (size class tiny): "
                "questions written by a tiny model are too poor. Use a chat model of about 7B, "
                "for example 'ollama:qwen2.5:7b'."
            )
        docs = self._store.stored_documents()
        if not docs:
            raise ConfigError("no documents are indexed: add() PDFs first.")
        if {doc.file_hash for doc in self._store.documents()} - {doc.file_hash for doc in docs}:
            raise ConfigError(
                "some indexed documents have no stored pages, so the embedding test cannot use "
                "them; add the PDFs again."
            )
        if self._llm_name is not None:
            self._checker.require("llm")
        for name in dict.fromkeys(names or []):
            ModelChecker(self._url, None, name).require("embeddings")
        return names, sample, callback, printer

    def _embedding_test(
        self,
        names: Sequence[str],
        sample: int,
        progress: Any,
        printer: StderrTestProgress | None,
    ) -> EmbeddingTest:
        """Run the embedding test with the current model and ``names``."""
        current = self._target_name
        found = {normalize(name) for name in [current] if name is not None}
        models = [Candidate(self._target_label, current, self._target_embeddings, True)]
        for name in names:
            if normalize(name) in found:
                continue
            found.add(normalize(name))
            ModelChecker(self._url, None, name).require("embeddings")
            embedder = self._open_embedder(name, self._url, self._settings.keep_alive)
            models.append(Candidate(f"ollama:{name}", name, embedder, False))
        settings = self._settings
        return run_embedding_test(
            chunk_documents(self._store.stored_documents(), self._chunker),
            models,
            self._helper_llm(QUESTION_MAX_TOKENS),
            chat_model=self._model_label,
            chunking=f"{self._chunker.name}, chunk_size {settings.chunk_size}",
            sample=sample,
            k=settings.top_k,
            progress=progress,
            printer=printer,
        )

    def _embedding_tokens(self, reachable: bool) -> int | None:
        """The input limit of the embedding model that is set, if known."""
        embeddings = self._target_embeddings
        if not isinstance(embeddings, OllamaEmbedder):
            return None
        tokens = embeddings.definition.max_tokens
        if reachable:
            with contextlib.suppress(ChatboxRAGError):  # keep the table value
                tokens = embeddings.context_length() or tokens
        return tokens

    def _recommend_chunks(
        self, query_style: str, status: ModelStatus, stats: DocumentStats, tokens: int | None
    ) -> Recommendation:
        """The chunk settings for the stored documents."""
        return recommend_settings(
            query_style=query_style,
            size_class=status.size_class or self._size_class,
            num_ctx=self._settings.num_ctx,
            max_tokens=self._settings.max_tokens,
            embedding_max_tokens=tokens,
            language=stats.language,
            method=self._chunker.name,
            page_parents=self._settings.chunk.parent_chunking == "page",
            parameter_size=status.parameter_size,
            scanned_ratio=stats.empty_share,
            current=self._values(),
        )

    def _recommend_history(
        self, advice: Recommendation, size: ModelSize, model_class: SizeClass
    ) -> Recommendation:
        """Add the advice on earlier turns, if history is on or was set up."""
        settings, chosen = self._settings, self._user_set()
        if not settings.history and not chosen & {"history_turns", "rewrite_followups"}:
            return advice
        turns: list[Turn] = []
        try:
            turns = self._history.turns(self._session_id) if self._session_id else []
            turns = turns or self._history.all_turns()
        except HistoryError as error:  # a size is assumed instead
            logger.warning("the chat history could not be read: %s", error)
        used = {**advice.current, **self._applicable(advice)[0]}
        lines, advised = history_advice(
            wanted=settings.history_turns if "history_turns" in chosen else HISTORY_TURNS,
            num_ctx=settings.num_ctx,
            max_tokens=settings.max_tokens,
            top_k=used["top_k"],
            chunk_size=used["chunk_size"],
            stored=history_pairs(turns, settings.max_tokens),
            rewrite=settings.rewrite_followups,
            tiny=model_class == "tiny",
            size=size,
            history_on=settings.history,
        )
        changed = dict(advice.settings)
        if advised is not None and advised != settings.history_turns:
            changed["history_turns"] = advised
        return replace(advice, settings=changed, history_advice=lines)

    def _recommend_tables(
        self, advice: Recommendation, size: ModelSize, parameter_size: str | None
    ) -> Recommendation:
        """Add the advice on tables, and on choosing between them and the documents."""
        tables: list[TableStats] = []
        notes = []
        try:
            tables, seen, total = self._tables.column_stats()
            if seen < total:
                notes.append(
                    f"only {seen} of {total} table columns were checked for codes (time limit)"
                )
        except ChatboxRAGError as error:
            logger.warning("the table columns could not be checked: %s", error)
            notes.append("the tables could not be read, so their columns were not checked")
        routing: list[str] = []
        if self._store.count():
            routing = routing_advice(
                judge_on=self._route_judge() is not None,
                parameter_size=parameter_size,
                override=self._settings.llm_size_class,
                minimum=JUDGE_MIN_BILLIONS,
            )
        return replace(
            advice,
            tables_advice=tables_advice(size, tables),
            routing_advice=routing,
            warnings=[*advice.warnings, *notes],
        )

    def _user_set(self) -> set[str]:
        """Settings the user chose, without those that ``recommend(apply=True)`` applied."""
        return set(explicit_settings(self._config)) - self._recommended

    def _applicable(self, advice: Recommendation) -> tuple[dict[str, int], list[str]]:
        """The recommended settings that may be applied, and notes on the others."""
        names = [name for name in advice.settings if name in CHUNK_SETTING_NAMES]
        return settings_to_apply(
            advice.settings,
            advice.current,
            self._user_set(),
            ignored_settings(self._settings.chunking, self._chunker, names),
        )

    def _apply_recommendation(self, advice: Recommendation) -> Recommendation:
        """Apply what the user did not set."""
        wanted, skipped = self._applicable(advice)
        change = ConfigChange({}, self.needs_reindex)
        # Nothing to change: configure() would only make the values in use explicit.
        if any(advice.current[name] != value for name, value in wanted.items()):
            change = self._configure(wanted, stacklevel=4)
            self._recommended |= set(wanted)
        return replace(advice, applied=change, skipped=skipped)

    # --- internals -------------------------------------------------------------------

    @property
    def _size_class(self) -> SizeClass:
        """The override if there is one, else what was detected."""
        return self._settings.llm_size_class or self._detected_size

    def _values(self) -> dict[str, Any]:
        """Every setting in use, in the order ``get_config()`` documents."""
        values = settings_values(self._settings, self._chunker.name)
        out: dict[str, Any] = {"chunking": values.pop("chunking")}
        out["chunker"] = chunking_info(self._chunker)
        out.update(values)
        out["llm"] = self._model_label
        out["embeddings"] = self._target_label
        out["llm_size_class"] = self._size_class
        out["base_url"] = redact_url(self._url)
        out["prompt_template"] = self._template
        out["prompt_rules"] = list(self._rules)
        return out

    def _build_graph(self) -> Any:
        """The query graph for the current store, models and retrieval settings."""
        return build_graph(
            self._store,
            self._embeddings,
            self._llm,
            top_k=self._settings.top_k,
            min_score=self._settings.min_score,
            rewrite_followups=self._settings.rewrite_followups,
        )

    def _ask_tables(self, question: str) -> TableReply:
        """Write and run the SQL for a question."""
        settings = self._settings
        return answer_table(
            self._tables,
            self._llm,
            question,
            sample_rows=settings.table_sample_rows,
            max_rows=settings.table_max_rows,
            timeout=settings.table_timeout,
            num_ctx=settings.num_ctx,
            max_tokens=settings.max_tokens,
        )

    def _route(self, source: str, files: str | Sequence[str] | None) -> Route | None:
        """Check ``source``; ``None`` when the question has to decide."""
        choices = ("auto", "documents", "table")
        if source not in choices:
            raise ConfigError(
                f"source must be one of {', '.join(choices)}; got {source!r}."
                f"{did_you_mean(source, choices)}"
            )
        if source == "auto":
            if not self._tables.names():
                return Route("documents", "no_tables", "there are no tables")
            if files is not None:
                return Route("documents", "forced", "files= was given")
            if self._store.count() == 0:
                return Route("table", "no_documents", "there are no documents")
            return None
        if source == "documents":
            return Route("documents", "forced", "source='documents' was given")
        if not self._tables.names():
            raise ConfigError("source='table' needs a table; add one with add_table().")
        if files is not None:
            raise ConfigError("files= chooses documents; it cannot be used with source='table'.")
        return Route("table", "forced", "source='table' was given")

    def _choose_route(self, question: str) -> Route:
        """Choose documents or tables by the rules."""
        return choose_route(question, self._tables.records(), self._store.documents())

    def _route_judge(self) -> JudgeRoute | None:
        """Asks the chat model to choose; ``None`` if it is too small or its size is unknown."""
        if self._settings.llm_size_class in ("small", "medium", "large"):  # the user says so
            return self._judge_route
        billions = self._checker.llm_billions
        return self._judge_route if billions and billions > JUDGE_MIN_BILLIONS else None

    def _judge_route(self, question: str) -> Route:
        """Choose documents or tables by the chat model."""
        return judge_route(
            question,
            self._tables.records(),
            self._store.documents(),
            self._helper_llm(ROUTE_MAX_TOKENS),
            num_ctx=self._settings.num_ctx,
        )

    def _prepare(self, route: Route | None, stacklevel: int) -> None:
        """Check what the answer needs, as far as the source is known."""
        if route is None or route.source == "table":
            self._checker.require("llm")
            return
        self._checker.require("embeddings", "llm")
        self._warn_stale(stacklevel=stacklevel)

    def _stale(self) -> tuple[str, str] | None:
        """``(built with, now set to)`` when the index no longer matches, else ``None``."""
        if self._store.count() == 0:
            return None
        return stale_description(
            self._store.chunking_info(),
            self._store.embedding_model(),
            chunking_info(self._chunker),
            self._target_label,
        )

    def _warn_stale(self, stacklevel: int) -> None:
        """Warn (once per call site, by Python's default filter) that the index is stale."""
        stale = self._stale()
        if stale:
            warnings.warn(
                f"index was built with {stale[0]}, current setting is {stale[1]}, run reindex()",
                UserWarning,
                stacklevel=stacklevel,
            )

    def _sync_empty_index(self) -> None:
        """An empty index has nothing to be stale: it takes the current settings."""
        if self._store.count() == 0:
            self._store.set_chunking_info(chunking_info(self._chunker))
            self._store.set_embedding_model(self._target_label)
            if self._embeddings is not self._target_embeddings:
                self._use_target_embeddings()

    def _use_target_embeddings(self) -> None:
        """Questions and new documents now use the embedding model that is set."""
        self._embeddings = self._target_embeddings
        self._embeddings_name = self._target_name
        self._embeddings_label = self._target_label
        self._checker.set_model("embeddings", self._target_name)
        self._graph = self._build_graph()

    def _outdated(self, changes: Mapping[str, Any]) -> dict[str, None]:
        """Applied recommendations that go back to automatic with these changes.

        An applied overlap or child size was made for the applied chunk size, and applied
        sizes for the chunking method.
        """
        now = (self._config.chunking, self._config.parent_chunking)
        after = (changes.get("chunking", now[0]), changes.get("parent_chunking", now[1]))
        new_method = method_key(*now) != method_key(*after)
        return dict.fromkeys(outdated_by(changes, self._recommended, new_method=new_method))

    def _configure(self, settings: dict[str, Any], stacklevel: int) -> ConfigChange:
        """Prepare everything that can fail, then commit it in one block."""
        changes = dict(settings)
        changes.update(self._outdated(settings))
        new_model = changes.pop("llm", _KEEP)
        new_embeddings = changes.pop("embeddings", _KEEP)
        old, old_chunker = self._settings, self._chunker
        before = self._values()

        config = merge_config(self._config, changes)
        resolved = resolve(config)
        chunker = make_chunker(resolved.chunking, resolved.chunk)
        llm, llm_name, detected = self._next_llm(new_model, resolved)
        target, target_name = self._next_embeddings(new_embeddings, resolved)

        # --- commit: nothing below can fail -------------------------------------------
        self._config, self._settings, self._chunker = config, resolved, chunker
        self._recommended -= set(changes)
        if new_model is not _KEEP or llm is not self._llm:
            self._llm, self._llm_name = llm, llm_name
            self._model_label = _label(llm, llm_name)
            self._detected_size = detected
            self._checker.set_model("llm", llm_name)
        self._checker.set_size_override(resolved.llm_size_class)
        if "prompt_template" in changes:
            self._template = config.prompt_template
        embeddings_changed = target is not self._target_embeddings
        self._target_embeddings, self._target_name = target, target_name
        self._target_label = _label(target, target_name)
        for embedder in (self._embeddings, self._target_embeddings):
            if isinstance(embedder, OllamaEmbedder):
                embedder.keep_alive = resolved.keep_alive
        if self._store.count() == 0 or self._target_label == self._embeddings_label:
            self._sync_empty_index()
            if self._embeddings is not self._target_embeddings:
                self._use_target_embeddings()
        self._graph = self._build_graph()

        self._warn_after_configure(changes, new_model, old, old_chunker, stacklevel + 1)
        if embeddings_changed or any(name in changes for name in _SIZE_SETTINGS):
            self._chunk_size_checked = False
            self._check_chunk_size()
        after = self._values()
        skipped = {"chunker", "prompt_rules"}
        changed = {
            key: (before[key], after[key])
            for key in after
            if key not in skipped and before.get(key) != after[key]
        }
        return ConfigChange(changed=changed, needs_reindex=self.needs_reindex)

    def _next_llm(
        self, new_model: Any, resolved: Any
    ) -> tuple[BaseChatModel, str | None, SizeClass]:
        """The chat model after ``configure()``; a new name is checked against Ollama."""
        old = self._settings
        if new_model is not _KEEP and not isinstance(new_model, str):
            if not isinstance(new_model, BaseChatModel):
                raise ConfigError(
                    "llm must be 'ollama:<name>' or a LangChain chat model object; "
                    f"got {type(new_model).__name__}."
                )
            return new_model, None, "small"
        name, detected = self._llm_name, self._detected_size
        if new_model is not _KEEP:
            name = parse_model_name(new_model)
            installed = list_models(self._url)  # raises if the server cannot be reached
            found = next((m for m in installed if normalize(m.name) == normalize(name)), None)
            if found is None:
                raise ModelNotInstalledError(missing_message(name, [m.name for m in installed]))
            detected = size_class(name, found.parameter_size)
        changed = any(getattr(resolved, key) != getattr(old, key) for key in _MODEL_SETTINGS)
        if name is None:
            return self._llm, None, detected
        if new_model is _KEEP and not changed:
            return self._llm, name, detected
        llm = self._open_llm(
            name,
            self._url,
            temperature=resolved.temperature,
            num_ctx=resolved.num_ctx,
            max_tokens=resolved.max_tokens,
            seed=resolved.seed,
            keep_alive=resolved.keep_alive,
        )
        return llm, name, detected

    def _next_embeddings(self, new: Any, resolved: Any) -> tuple[Embeddings, str | None]:
        """The embedding model that is set after ``configure()``."""
        if new is _KEEP:
            return self._target_embeddings, self._target_name
        if isinstance(new, str):
            name = parse_model_name(new)
            return self._open_embedder(name, self._url, resolved.keep_alive), name
        if not isinstance(new, Embeddings):
            raise ConfigError(
                "embeddings must be 'ollama:<name>' or a LangChain embeddings object; "
                f"got {type(new).__name__}."
            )
        return new, None

    def _warn_after_configure(
        self,
        changes: dict[str, Any],
        new_model: Any,
        old: Any,
        old_chunker: Any,
        stacklevel: int,
    ) -> None:
        """Warnings that follow a successful ``configure()``."""
        settings = self._settings
        if isinstance(new_model, str):
            warn_if_remote(self._url)
        if self._llm_name is None:
            ignored = [name for name in _MODEL_SETTINGS if name in changes]
            if ignored:
                logger.warning(
                    "%s ignored: a chat model object keeps its own settings", ", ".join(ignored)
                )
        explicit = [name for name in CHUNK_SETTING_NAMES if getattr(self._config, name) is not None]
        now = set(ignored_settings(settings.chunking, self._chunker, explicit))
        was_ignored = set(ignored_settings(old.chunking, old_chunker, explicit))
        label = (
            repr(settings.chunking) if isinstance(settings.chunking, str) else "a Chunker object"
        )
        for name in explicit:
            if name in now and (name in changes or name not in was_ignored):
                warnings.warn(
                    f"{name} is ignored by chunking={label}", UserWarning, stacklevel=stacklevel
                )
        problem = context_budget_problem(settings)
        if problem and problem != context_budget_problem(old):
            warnings.warn(problem, UserWarning, stacklevel=stacklevel)
        if "prompt_template" in changes and self._template is not None:
            warn_if_large(self._rules, self._template, settings.num_ctx, stacklevel=stacklevel)

    def _check_session(self, session_id: str | None, use_history: bool | None = None) -> None:
        """Refuse history arguments of a question that cannot work."""
        if use_history is not None and not isinstance(use_history, bool):
            raise ConfigError(f"use_history must be True, False or None; got {use_history!r}.")
        if not self._settings.history and (session_id is not None or use_history):
            name = "session_id" if session_id is not None else "use_history=True"
            raise ConfigError(f"{name} needs history; turn it on with configure(history=True).")
        try:
            self._check_stored(session_id)
        except HistoryError as error:
            # Reading the earlier turns, or storing this one, warns the user about it.
            logger.warning("the session could not be looked up: %s", error)

    def _earlier_turns(
        self, session_id: str | None, use_history: bool | None, stacklevel: int
    ) -> list[tuple[str, str]]:
        """The earlier questions and answers the model sees. A failure only warns."""
        settings = self._settings
        wanted = session_id or self._session_id
        if not settings.history or use_history is False or not settings.history_turns or not wanted:
            return []
        try:
            turns = self._history.turns(wanted, last=settings.history_turns)
        except HistoryError as error:
            logger.warning("the chat history could not be read: %s", error)
            warnings.warn(
                f"the question is answered without the earlier conversation: {error}",
                UserWarning,
                stacklevel=stacklevel,
            )
            return []
        return history_pairs(turns, settings.max_tokens)

    def _check_stored(self, session_id: str | None) -> None:
        """Refuse an id that is not stored (the current one may not have turns yet)."""
        if session_id is None or session_id == self._session_id:
            return
        if not isinstance(session_id, str) or not self._history.has_session(session_id):
            raise ConfigError(f"there is no session {session_id!r}; see sessions() for the ids.")

    def _store_turn(
        self,
        question: str,
        answer: Answer,
        asked_at: datetime,
        session_id: str | None,
        stacklevel: int,
    ) -> str | None:
        """Store a finished turn. A failure only warns: the user must not lose the answer."""
        if session_id is None:
            self._session_id = self._session_id or uuid.uuid4().hex
            session_id = self._session_id
        sources = [TurnSource(s.file, s.page, s.page_end or s.page) for s in answer.sources]
        try:
            self._history.add_turn(
                session_id,
                question,
                answer.text,
                asked_at=asked_at,
                sources=sources,
                llm=self._model_label,
                route=answer.route,
                sql=None if answer.table is None else answer.table.sql,
            )
        except (HistoryError, ConfigError) as error:  # ConfigError: closed while streaming
            logger.warning("a turn was not stored in the chat history: %s", error)
            warnings.warn(
                f"the answer was not stored in the chat history: {error}",
                UserWarning,
                stacklevel=stacklevel,
            )
            return None
        return session_id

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
        """Warn, once, if chunks may not fit the embedding model that builds the index."""
        embeddings = self._target_embeddings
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
