"""Result types such as Answer and Source."""

import statistics
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

SizeClass = Literal["tiny", "small", "medium", "large"]
RouteSource = Literal["documents", "table"]
DescriptionSource = Literal["user", "model", "auto"]
RouteDecision = Literal["forced", "no_tables", "no_documents", "rules", "llm", "guess"]
# Two configurations this close (in questions) may differ only by chance.
NEAR_TIE_QUESTIONS = 2


@dataclass(frozen=True)
class Source:
    """A chunk that was given to the model.

    Attributes:
        file: Name of the PDF.
        page: 1-based page number in that PDF where the chunk starts.
        text: Full text of the chunk. It comes from the PDF and is untrusted.
        score: Cosine similarity to the question, -1 to 1 (higher is closer).
        page_end: Page where the chunk ends; the same as ``page`` unless the chunk
            spans pages (possible with ``join_pages``). Filled from ``page`` if omitted.
        matched_text: With ``parent_child``: the text of the best-matching child,
            which decided the score; ``text`` is then the whole parent. ``None``
            for the other chunking methods.
    """

    file: str
    page: int
    text: str
    score: float
    page_end: int | None = None
    matched_text: str | None = None

    def __post_init__(self) -> None:
        """Default ``page_end`` to ``page``."""
        if self.page_end is None:
            object.__setattr__(self, "page_end", self.page)


@dataclass(frozen=True)
class Answer:
    """Result of a question.

    Attributes:
        text: The model's reply, or the fixed "I don't know" sentence.
        sources: The chunks the model was given, best first. Empty when the model
            was not called. They are not proof that the reply is correct.
        session_id: The conversation this turn was stored in; ``None`` when it was not
            stored (history is off, or storing failed).
        search_question: For a follow-up question, the text that was searched instead of the
            question: the model's rewrite, or the previous question plus this one. ``None``
            when the question itself was searched.
        route: Where the answer came from and why.
        table: For an answer from tables, the SQL and its rows. ``sources`` is then empty.
    """

    text: str
    sources: list[Source]
    session_id: str | None = None
    search_question: str | None = None
    route: "Route | None" = None
    table: "TableResult | None" = None


@dataclass(frozen=True)
class TableResult:
    """What a table question read from the tables.

    Attributes:
        tables: Names of the tables that were read.
        sql: The statement that ran. A model wrote it: check it when the answer matters.
        columns: Column names of the result.
        rows: The rows, at most ``table_max_rows``. The values are untrusted.
        truncated: Whether there were more rows.
        attempts: 1, or 2 when the first SQL failed.
    """

    tables: list[str]
    sql: str
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool = False
    attempts: int = 1


@dataclass(frozen=True)
class Route:
    """Where an answer came from, and why.

    Attributes:
        source: ``"documents"`` or ``"table"``.
        decided_by: What made the choice.
        reason: One sentence explaining it.
    """

    source: RouteSource
    decided_by: RouteDecision
    reason: str

    @property
    def guessed(self) -> bool:
        """Whether nothing could decide, so documents were used as a guess."""
        return self.decided_by == "guess"


@dataclass(frozen=True)
class TurnSource:
    """A place in a document that an earlier answer was based on."""

    file: str
    page: int
    page_end: int


@dataclass(frozen=True)
class Turn:
    """One stored question and answer.

    Attributes:
        session_id: The conversation it belongs to.
        turn: Its number in the conversation, from 1.
        question: The question as asked.
        answer: The answer given.
        asked_at: When it was asked (UTC).
        sources: The file and pages of the chunks the model was given.
        llm: Name of the model that answered.
        route: Where the answer came from; ``None`` when that was not recorded.
        sql: The SQL that ran, for an answer from a table.
    """

    session_id: str
    turn: int
    question: str
    answer: str
    asked_at: datetime
    sources: list[TurnSource]
    llm: str
    route: Route | None = None
    sql: str | None = None


@dataclass(frozen=True)
class TableInfo:
    """One stored table.

    Attributes:
        name: Its name in the index.
        file: Name of the file it was read from.
        sheet: The sheet of the workbook; ``None`` for other files.
        file_hash: SHA-256 of that file.
        n_rows: Number of rows, without the header.
        columns: Name and DuckDB type of each column.
        size_bytes: Size of the source file.
        description: What the table holds, as given to ``add_table``; empty if it was not.
        meanings: What columns mean, for the columns that were explained.
    """

    name: str
    file: str
    sheet: str | None
    file_hash: str
    n_rows: int
    columns: list[tuple[str, str]]
    size_bytes: int
    description: str = ""
    meanings: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TableSummary:
    """One table in a saved folder or ``.rag`` file."""

    name: str
    n_rows: int
    columns: list[tuple[str, str]]


@dataclass(frozen=True)
class SessionInfo:
    """One conversation in the history.

    Attributes:
        id: Pass it as ``session_id`` to continue the conversation.
        started_at: When it was started (UTC).
        last_at: When its last question was asked (UTC).
        n_turns: Number of stored turns.
        first_question: The first question, shortened; empty without turns.
    """

    id: str
    started_at: datetime
    last_at: datetime
    n_turns: int
    first_question: str


@dataclass(frozen=True)
class AddResult:
    """What ``add`` did with one file.

    Attributes:
        file: Name of the file that was passed in.
        status: ``added``, ``replaced`` (an older version with the same name was
            removed) or ``skipped`` (identical content is already indexed).
        n_chunks: Number of embedded chunks indexed for this content. With
            ``parent_child`` these are the children; the parents are not counted.
        indexed_as: Name the content is indexed under. It differs from ``file``
            when identical content was already added under another name.
    """

    file: str
    status: Literal["added", "replaced", "skipped"]
    n_chunks: int
    indexed_as: str


class AnswerStream:
    """A streamed answer: iterate it once for the text pieces.

    Attributes:
        sources: The chunks given to the model, best first. Known before the first
            piece of text; empty when the model is not called.
        search_question: The text searched for a follow-up question, as in ``Answer``.
        route: Where the answer comes from, as in ``Answer``.
        table: For an answer from tables, the SQL and its rows; also known at once.
    """

    def __init__(
        self,
        sources: Sequence[Source],
        pieces: Generator[str],
        search_question: str | None = None,
        route: Route | None = None,
        table: TableResult | None = None,
    ) -> None:
        """Wrap the pieces of a running answer."""
        self.sources = list(sources)
        self.search_question = search_question
        self.route = route
        self.table = table
        self._pieces = pieces
        self._used = False

    def __iter__(self) -> Iterator[str]:
        """Return the text pieces.

        Raises:
            RuntimeError: The stream was already iterated.
        """
        if self._used:
            raise RuntimeError("an AnswerStream can only be iterated once")
        self._used = True
        return self._pieces

    def close(self) -> None:
        """Stop the answer early and release the underlying run."""
        self._used = True
        self._pieces.close()


@dataclass(frozen=True)
class ModelInfo:
    """A model installed in Ollama.

    Attributes:
        name: Name as Ollama lists it, including the tag.
        size_bytes: Size on disk.
        family: Model architecture family, if reported.
        parameter_size: Parameter count as reported, such as ``"494.03M"``.
        size_class: Rough class from unverified thresholds.
    """

    name: str
    size_bytes: int
    family: str | None
    parameter_size: str | None
    size_class: SizeClass


@dataclass(frozen=True)
class ModelStatus:
    """State of one configured model.

    Attributes:
        name: Model name; empty for a ready-made model object.
        installed: ``None`` when it could not be (or was not) checked.
        parameter_size: Parameter count reported by Ollama.
        size_class: For the language model only.
        message: Explanation, including what to do about a problem.
    """

    name: str
    installed: bool | None
    parameter_size: str | None
    size_class: SizeClass | None
    message: str


@dataclass(frozen=True)
class CheckResult:
    """Result of ``ChatboxRAG.check()``.

    Attributes:
        server_url: Address that was used.
        server_reachable: ``None`` when no named model needed the server.
        llm: State of the language model.
        embeddings: State of the embedding model.
        ok: Nothing is known to be wrong.
    """

    server_url: str
    server_reachable: bool | None
    llm: ModelStatus
    embeddings: ModelStatus
    ok: bool

    def __str__(self) -> str:
        """Readable summary."""
        reachable = {True: "reachable", False: "NOT reachable", None: "not used"}
        lines = [f"Ollama at {self.server_url}: {reachable[self.server_reachable]}"]
        for label, status in (("LLM", self.llm), ("Embeddings", self.embeddings)):
            detail = status.message
            if status.installed:
                extras = [status.parameter_size, status.size_class]
                detail = ", ".join(["installed", *(e for e in extras if e)])
            lines.append(f"{label} {status.name}: {detail}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ConfigChange:
    """What ``configure()`` did.

    Attributes:
        changed: For every setting whose value in use changed: ``(old, new)``. Values
            are the resolved ones, as ``get_config()`` shows them.
        needs_reindex: The index no longer matches the chunking or embedding settings;
            ``reindex()`` rebuilds it.
    """

    changed: dict[str, tuple[Any, Any]]
    needs_reindex: bool


@dataclass(frozen=True)
class DocumentSummary:
    """Counts for one indexed document.

    Attributes:
        file: Name of the PDF.
        n_pages: Pages with text that are kept (needed by ``reindex()``).
        n_chunks: Embedded chunks; with ``parent_child`` these are the children.
        n_parents: Parents given to the model; 0 unless the method is ``parent_child``.
        description: What the document is about. An automatic one is made of its title,
            headings and frequent words, so it is text from the PDF and untrusted.
        description_source: ``"user"`` when it was given to ``add``, ``"model"`` when the
            chat model wrote it (``add(describe="model")``), else ``"auto"``.
    """

    file: str
    n_pages: int
    n_chunks: int
    n_parents: int
    description: str = ""
    description_source: DescriptionSource = "auto"


@dataclass(frozen=True)
class EmbeddingScore:
    """One embedding model in ``recommend(test_embeddings=True)``.

    Attributes:
        model: ``"ollama:<name>"``, or a description of a ready-made embeddings object.
        in_use: Whether it is the embedding model that is set now.
        hit_at_1: Questions whose own passage came first.
        hit_at_k: Questions whose own passage was among the first ``k``.
        k: The ``top_k`` used.
        questions: Questions searched (the same for every model).
        seconds: Time to embed the test chunks and search the questions.
        close_to: Rank (from 1) of the model above it when both gaps are at most about 10%
            of the questions (the test exaggerates differences); ``None`` otherwise.
    """

    model: str
    in_use: bool
    hit_at_1: int
    hit_at_k: int
    k: int
    questions: int
    seconds: float
    close_to: int | None = None


@dataclass(frozen=True)
class EmbeddingTest:
    """The result of ``recommend(test_embeddings=True)`` (experimental).

    The questions were written by the chat model from the user's own text, so they are
    easier than real ones: use the ranking, not the absolute numbers.

    Attributes:
        scores: The models, best first (only meaningful when ``ranked``).
        questions: The questions used, with the file and page of their passage, for
            inspection. They come from document text: treat them as untrusted.
        passages: Passages that a question was asked for.
        dropped: Questions left out, by reason (``"empty"``, ``"too long"``, ``"refusal"``,
            ``"copied"``, ``"wrong language"``).
        word_overlap: Average share of a kept question's words found in its passage.
        index_chunks: Chunks each model searched: the passages and the others.
        chat_model: The model that wrote the questions.
        chunking: The chunking used, such as ``"recursive, chunk_size 800"``.
        ranked: ``False`` when too few questions were left to rank the models.
        close_margin: The largest gap, in questions, reported as close.
    """

    scores: list[EmbeddingScore]
    questions: list[tuple[str, str, int]]
    passages: int
    dropped: dict[str, int]
    word_overlap: float
    index_chunks: int
    chat_model: str
    chunking: str
    ranked: bool
    close_margin: int = 2

    def lines(self) -> list[str]:
        """The lines of the "Embedding test" section; never document text or questions."""
        used = len(self.questions)
        why = ", ".join(f"{count} {reason}" for reason, count in self.dropped.items() if count)
        out = [
            f"{used} questions written by {self.chat_model} from {self.passages} passages; "
            f"{sum(self.dropped.values())} dropped{f' ({why})' if why else ''}; word overlap "
            f"with the passage {self.word_overlap:.0%} on average",
            f"each model searched {self.index_chunks} chunks: the {self.passages} passages and "
            f"{self.index_chunks - self.passages} others (chunking {self.chunking})",
        ]
        if not self.ranked:
            out.append(
                f"only {used} usable questions, too few to rank the models; try a larger "
                "sample or a bigger chat model"
            )
            return out
        for rank, score in enumerate(self.scores, 1):
            k = score.k
            text = (
                f"{rank}. {score.model}{' (in use)' if score.in_use else ''}: hit@1 "
                f"{score.hit_at_1} of {score.questions}, hit@{k} {score.hit_at_k} of "
                f"{score.questions}, {score.seconds:.0f} s"
            )
            if score.close_to is not None:
                text += f"; close to {score.close_to}"
            out.append(text)
        out += [
            f"ranked by hit@k, then hit@1, then time; gaps of up to {self.close_margin} questions "
            "(about 10%) are close, because this test exaggerates differences",
            "confirm with compare() on a few real questions before changing; a new embedding "
            "model needs reindex()",
        ]
        return out


@dataclass(frozen=True)
class Recommendation:
    """Rule-based settings advice from ``ChatboxRAG.recommend()``.

    Nothing is applied unless you ask for it with ``recommend(apply=True)``; or pass
    ``settings`` to ``configure(**settings)``.

    Attributes:
        settings: Recommended values by setting name.
        reasons: How each number was reached.
        warnings: Things to know, such as a very small model.
        current: The values in use before anything was applied, for comparison.
        model_advice: Whether the chat model fits this computer.
        history_advice: How many earlier turns fit; empty when history is not used.
        tables_advice: Columns that need a description, and whether the model is big enough;
            empty without tables. It names tables and columns, never a value.
        routing_advice: Whether the chat model helps to choose between documents and tables;
            empty unless there are both.
        documents_advice: Numbers about the stored documents, a dry run of the chunking methods
            and which method to test; empty without documents. It never quotes the text.
        embedding_advice: Whether the embedding model suits the text and this computer; empty for
            a ready-made embedding object. It is never applied.
        applied: What ``apply=True`` changed; ``None`` without it.
        skipped: With ``apply=True``: recommended settings that were left alone, with the value
            in use and the reason.
        embedding_test: With ``test_embeddings=True``: the embedding models ranked on
            questions written from your text; ``None`` otherwise. It is never applied.
    """

    settings: dict[str, int]
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    current: dict[str, Any] = field(default_factory=dict)
    model_advice: str = ""
    history_advice: list[str] = field(default_factory=list)
    tables_advice: list[str] = field(default_factory=list)
    routing_advice: list[str] = field(default_factory=list)
    documents_advice: list[str] = field(default_factory=list)
    embedding_advice: list[str] = field(default_factory=list)
    applied: ConfigChange | None = None
    skipped: list[str] = field(default_factory=list)
    embedding_test: EmbeddingTest | None = None

    def explain(self) -> str:
        """Readable text: the settings with their reasons, then the other advice.

        It holds no text from documents, no table values, no prompt rules and no paths.
        """
        lines = ["Recommendation (rule-based, unverified)", "Settings"]
        in_use = "in use" if self.applied is None else "before"
        for name, value in self.settings.items():
            now = self.current.get(name)
            note = ""
            if now is not None:
                note = f"  ({in_use}: {'same' if now == value else now})"
            lines.append(f"  {name} = {value}{note}")
        lines += [f"  - {reason}" for reason in self.reasons]
        for title, advice in (
            ("Documents", self.documents_advice),
            ("Model", [self.model_advice] if self.model_advice else []),
            ("Embedding", self.embedding_advice),
            (
                "Embedding test (experimental; synthetic questions: use the ranking, not the "
                "absolute numbers)",
                self.embedding_test.lines() if self.embedding_test else [],
            ),
            ("History", self.history_advice),
            ("Tables", self.tables_advice),
            ("Routing", self.routing_advice),
            ("Warnings", self.warnings),
        ):
            if advice:
                lines += [title, *(f"  - {line}" for line in advice)]
        if self.applied is None:
            lines.append(
                "Apply with: configure(**recommendation.settings); then reindex() if needed."
            )
            return "\n".join(lines)
        changed = [f"{k}: {old} -> {new}" for k, (old, new) in self.applied.changed.items()]
        lines.append("Applied: " + (", ".join(changed) or "nothing to change"))
        if self.skipped:
            lines += ["Left alone", *(f"  - {line}" for line in self.skipped)]
        if self.applied.needs_reindex:
            lines.append("The index is out of date: run reindex().")
        return "\n".join(lines)


def _show(text: str, limit: int = 300) -> str:
    """Text from a file made safe to print: control characters become ``?``."""
    clean = "".join(ch if ch.isprintable() else "?" for ch in text)
    return clean if len(clean) <= limit else clean[:limit] + "..."


@dataclass(frozen=True)
class SavedDocument:
    """One document listed in a saved index.

    Attributes:
        file: File name of the PDF (never a path).
        file_hash: SHA-256 of the PDF bytes.
        n_pages: Pages with text that are stored (for ``reindex()``).
        page_count: Pages of the original PDF.
        n_chunks: Embedded chunks (children for ``parent_child``).
        n_parents: Stored parents; 0 unless ``parent_child``.
    """

    file: str
    file_hash: str
    n_pages: int
    page_count: int
    n_chunks: int
    n_parents: int = 0


@dataclass(frozen=True)
class IndexSummary:
    """What a saved folder or ``.rag`` file contains, read without loading it.

    ``str(summary)`` is readable. It shows file names, counts, settings and prompt rules, but
    never document text. Prompt rules come from the file and are untrusted: control characters
    are replaced when printed.

    Attributes:
        path: The path that was inspected.
        kind: ``"folder"`` (``save()``) or ``"rag"`` (``export()``).
        format_version: Version of the file format.
        library_version: Version of the package that wrote the file.
        created_at: When it was written (ISO text; may be empty).
        embedding_model: Embedding model that made the vectors (a name or a class label).
        dimension: Numbers per vector; 0 for an empty index.
        chunking_name: Chunking method the index was built with.
        chunking_settings: Settings of that method.
        documents: Every document with its counts.
        n_chunks: Total embedded chunks.
        n_parents: Total parents (``parent_child``).
        n_pages: Total stored pages.
        size_bytes: Size on disk (all files of a folder, or the ``.rag`` file).
        has_prompts: Whether prompt rules and template are included.
        prompt_rules: The rules, if included.
        prompt_template: The custom template, if included.
        has_settings: Whether settings are included.
        settings: The settings in the file (never a ``base_url``), if included.
        has_history: Whether the folder holds a chat history.
        n_sessions: Conversations in it.
        n_turns: Stored questions in it.
        tables: The tables in it, with their columns.
    """

    path: str
    kind: str
    format_version: int
    library_version: str
    created_at: str
    embedding_model: str
    dimension: int
    chunking_name: str
    chunking_settings: dict[str, Any]
    documents: list[SavedDocument]
    n_chunks: int
    n_parents: int
    n_pages: int
    size_bytes: int
    has_prompts: bool = False
    prompt_rules: list[str] = field(default_factory=list)
    prompt_template: str | None = None
    has_settings: bool = False
    settings: dict[str, Any] | None = None
    has_history: bool = False
    n_sessions: int = 0
    n_turns: int = 0
    tables: list[TableSummary] = field(default_factory=list)

    def __str__(self) -> str:
        """Readable text without any document text."""
        label = "saved folder" if self.kind == "folder" else ".rag export"
        lines = [
            f"{label}: {_show(self.path)}",
            f"  format {self.format_version}, written by chatboxrag "
            f"{_show(self.library_version, 40)}"
            + (f" on {_show(self.created_at, 40)}" if self.created_at else ""),
            f"  size on disk: {self.size_bytes:,} bytes",
            f"  embedding model: {_show(self.embedding_model)} "
            f"({self.dimension} numbers per vector)",
            f"  built with chunking={_show(self.chunking_name, 60)} "
            + " ".join(f"{k}={_show(str(v), 40)}" for k, v in self.chunking_settings.items()),
            f"  {len(self.documents)} document(s), {self.n_pages} pages, {self.n_chunks} chunks"
            + (f", {self.n_parents} parents" if self.n_parents else ""),
        ]
        for doc in self.documents:
            parents = f", {doc.n_parents} parents" if doc.n_parents else ""
            lines.append(
                f"    - {_show(doc.file, 120)}  {doc.file_hash[:12]}  "
                f"{doc.n_pages}/{doc.page_count} pages, {doc.n_chunks} chunks{parents}"
            )
        for table in self.tables:
            shown = ", ".join(name for name, _ in table.columns)
            lines.append(
                f"  table {_show(table.name)}: {table.n_rows:,} rows, "
                f"{len(table.columns)} columns ({_show(shown, 200)})"
            )
        if self.has_prompts:
            lines.append(f"  prompt rules: {len(self.prompt_rules)}")
            lines += [f"    {i}. {_show(rule)}" for i, rule in enumerate(self.prompt_rules, 1)]
            if self.prompt_template is not None:
                lines.append(f"    custom template: yes ({len(self.prompt_template)} characters)")
        else:
            lines.append("  prompt rules: not included")
        if self.has_settings and self.settings is not None:
            config = self.settings.get("config", {})
            lines.append(
                "  settings: "
                + (_show(", ".join(f"{k}={v}" for k, v in config.items())) or "none set")
            )
        else:
            lines.append("  settings: not included")
        if self.has_history:
            lines.append(f"  chat history: {self.n_sessions} session(s), {self.n_turns} turn(s)")
        return "\n".join(lines)


@dataclass(frozen=True)
class EvalResult:
    """The result of one test question from ``ChatboxRAG.evaluate()``.

    Attributes:
        question: The question.
        answer: The correct answer you gave; ``None`` when the documents cannot answer it.
        file: The file the search was limited to, or ``None``.
        page: The page search had to reach, or ``None``.
        search_correct: Whether a returned chunk holds the answer (and, with ``page``, a
            returned chunk is from that page). ``None`` when ``answer`` is ``None``.
        sources: What search returned, best first. The text comes from the PDF.
        search_seconds: How long the search took.
        reply: The model's answer (``answers=True`` only), else ``None``.
        answer_correct: Whether the reply gives every key fact of ``answer`` and nothing
            that contradicts it. ``None`` without ``answers=True`` or when ``answer`` is
            ``None``.
        idk_correct: For a question the documents cannot answer: whether the reply says it
            does not know. ``None`` otherwise.
        refused: Whether the reply says it does not know (``answers=True`` only).
        decided_by: What decided the answer result: ``"refusal"``, ``"automatic"`` or
            ``"judge"`` (approximate), or ``None``.
        judge_reason: The judge's one-sentence reason, when the judge decided.
        answer_seconds: How long the model took to answer.
        judge_seconds: How long the judge took (not part of ``answer_seconds``).
    """

    question: str
    answer: str | None
    file: str | None
    page: int | None
    search_correct: bool | None
    sources: list[Source]
    search_seconds: float
    reply: str | None = None
    answer_correct: bool | None = None
    idk_correct: bool | None = None
    refused: bool | None = None
    decided_by: str | None = None
    judge_reason: str = ""
    answer_seconds: float | None = None
    judge_seconds: float | None = None


def _share(count: int, total: int) -> str:
    """``62% (13/21)``, or ``-`` without questions."""
    return f"{count / total:.0%} ({count}/{total})" if total else "-"


@dataclass(frozen=True)
class EvalReport:
    """What ``ChatboxRAG.evaluate()`` found. ``print(report)`` shows a summary.

    Attributes:
        results: One result per question, in the order given.
        settings: What was tested: ``embeddings``, ``chunking``, ``chunk_size``, ``top_k``,
            and with ``answers=True`` also ``llm``.
        search_seconds_median: Search time per question (median).
        total_seconds: Time for the whole evaluation.
        index_seconds: Time to build the current index, when this object built it with
            ``add()`` or ``reindex()``; ``None`` (not measured) otherwise, for example
            after ``load()``, ``import_file()`` or ``remove()``.
        index_pages: Pages in the index that ``index_seconds`` covers, or ``None``.
        answers: Whether the answers were checked (``answers=True``).
        judge: The model that judged the answers the automatic checks could not decide.
    """

    results: list[EvalResult]
    settings: dict[str, Any]
    search_seconds_median: float
    total_seconds: float
    index_seconds: float | None = None
    index_pages: int | None = None
    answers: bool = False
    judge: str | None = None

    @property
    def n_questions(self) -> int:
        """Number of questions."""
        return len(self.results)

    @property
    def n_answerable(self) -> int:
        """Questions with an answer."""
        return sum(1 for result in self.results if result.answer is not None)

    @property
    def n_unanswerable(self) -> int:
        """Questions whose answer is ``None`` ("I don't know" is correct)."""
        return self.n_questions - self.n_answerable

    @property
    def search_correct(self) -> int:
        """Answerable questions where search was correct."""
        return sum(1 for result in self.results if result.search_correct)

    @property
    def search_correct_rate(self) -> float | None:
        """``search_correct / n_answerable``, or ``None`` without answerable questions."""
        return self.search_correct / self.n_answerable if self.n_answerable else None

    @property
    def answer_correct(self) -> int:
        """Answerable questions whose answer was correct (``answers=True``)."""
        return sum(1 for result in self.results if result.answer_correct)

    @property
    def answer_correct_rate(self) -> float | None:
        """``answer_correct / n_answerable``; ``None`` without answers or questions."""
        if not self.answers or not self.n_answerable:
            return None
        return self.answer_correct / self.n_answerable

    @property
    def idk_correct(self) -> int:
        """Unanswerable questions where the model said it does not know."""
        return sum(1 for result in self.results if result.idk_correct)

    @property
    def idk_correct_rate(self) -> float | None:
        """``idk_correct / n_unanswerable``; ``None`` without answers or such questions."""
        if not self.answers or not self.n_unanswerable:
            return None
        return self.idk_correct / self.n_unanswerable

    @property
    def misses(self) -> list[EvalResult]:
        """Answerable questions where search was not correct, in the order given."""
        return [result for result in self.results if result.search_correct is False]

    @property
    def wrong_answers(self) -> list[EvalResult]:
        """Answers that were not correct, and made-up answers to unanswerable questions."""
        return [
            result
            for result in self.results
            if result.answer_correct is False or result.idk_correct is False
        ]

    @property
    def why_failed(self) -> dict[str, int]:
        """Why answerable questions were not answered correctly; each counts once.

        ``said_idk``: the model said it does not know. ``search_wrong``: search did not
        find the answer. ``answer_wrong``: search found it, but the answer was wrong.
        """
        counts = {"said_idk": 0, "search_wrong": 0, "answer_wrong": 0}
        for result in self.results:
            if result.answer_correct is not False:
                continue
            if result.refused:
                counts["said_idk"] += 1
            elif not result.search_correct:
                counts["search_wrong"] += 1
            else:
                counts["answer_wrong"] += 1
        return counts

    @property
    def n_judged(self) -> int:
        """Answers decided by the AI judge (approximate)."""
        return sum(1 for result in self.results if result.decided_by == "judge")

    @property
    def answer_seconds_median(self) -> float | None:
        """Answer time per question (median), with ``answers=True``."""
        times = [r.answer_seconds for r in self.results if r.answer_seconds is not None]
        return statistics.median(times) if times else None

    @property
    def answer_seconds_slowest(self) -> float | None:
        """The slowest answer, with ``answers=True``."""
        times = [r.answer_seconds for r in self.results if r.answer_seconds is not None]
        return max(times) if times else None

    @property
    def judge_seconds(self) -> float:
        """Total time spent judging (kept out of the answer time)."""
        return sum(r.judge_seconds or 0.0 for r in self.results)

    def __str__(self) -> str:
        """Readable summary: the results, times, why answers failed and what was missed."""
        settings = self.settings
        model = f", llm {_show(str(settings['llm']), 60)}" if "llm" in settings else ""
        lines = [
            f"{self.n_questions} questions: {self.n_answerable} answerable, "
            f'{self.n_unanswerable} should be "I don\'t know"',
            f"Settings: {_show(str(settings.get('embeddings')), 80)}, "
            f"{settings.get('chunking')} {settings.get('chunk_size')}, "
            f"top_k {settings.get('top_k')}{model}",
            "",
        ]
        search = _share(self.search_correct, self.n_answerable)
        lines.append(
            "  search correct          "
            + (search if self.n_answerable else "- (no answerable questions)")
        )
        if self.answers:
            judged = ""
            if self.n_judged:
                judge = _show(self.judge or "", 60)
                judged = f"   approximate: {self.n_judged} decided by the AI judge ({judge})"
            lines.append(
                f"  answer correct          {_share(self.answer_correct, self.n_answerable)}"
                + judged
            )
            lines.append(
                f'  "I don\'t know" correct  {_share(self.idk_correct, self.n_unanswerable)}'
            )
        if self.index_seconds is not None and self.index_pages:
            lines.append(
                f"  index time              {_seconds(self.index_seconds)} "
                f"({self.index_seconds / self.index_pages:.2f} s per page, "
                f"{self.index_pages} pages)"
            )
        else:
            lines.append("  index time              not measured (index not built by this object)")
        lines.append(
            f"  search time             {self.search_seconds_median:.2f} s per question (median)"
        )
        if self.answers and self.answer_seconds_median is not None:
            lines.append(
                f"  answer time             {self.answer_seconds_median:.1f} s per question "
                f"(median), slowest {self.answer_seconds_slowest or 0:.1f} s"
            )
            if self.n_judged:
                lines.append(
                    f"  judge time              {_seconds(self.judge_seconds)} in all "
                    "(not in the answer time)"
                )
        lines.append(f"  total time              {_seconds(self.total_seconds)}")
        if self.n_answerable:
            lines += [
                "",
                f"{self.n_answerable} answerable questions: each one is "
                f"{1 / self.n_answerable:.0%} of the score.",
            ]
        if self.answers and any(self.why_failed.values()):
            why = self.why_failed
            lines += [
                "",
                "Why answers failed:",
                f"  search wrong                                  {why['search_wrong']:>3}"
                "  -> try other settings",
                f"  search correct, answer wrong                  {why['answer_wrong']:>3}"
                "  -> try a stronger model",
                f'  said "I don\'t know" but should have answered  {why["said_idk"]:>3}',
            ]
        if self.misses:
            lines += ["", f"Missed by search ({len(self.misses)}):"]
            for miss in self.misses:
                lines += _describe(miss, show_reply=self.answers)
        wrong = [r for r in self.wrong_answers if r.search_correct]
        if wrong:
            lines += ["", f"Answer not correct although search was ({len(wrong)}):"]
            for result in wrong:
                lines += _describe(result, show_reply=True)
        made_up = [r for r in self.results if r.idk_correct is False]
        if made_up:
            lines += ["", f'Answered although it should say "I don\'t know" ({len(made_up)}):']
            for result in made_up:
                lines += _describe(result, show_reply=True)
        return "\n".join(lines)


def _describe(result: EvalResult, *, show_reply: bool) -> list[str]:
    """Lines for one question in a report: question, answers, sources, judge reason."""
    expected = 'none (should be "I don\'t know")' if result.answer is None else result.answer
    lines = [f"  {_show(result.question, 120)!r}  expected {_show(expected, 80)!r}"]
    if show_reply and result.reply is not None:
        lines.append(f"    reply: {_show(' '.join(result.reply.split()), 120)!r}")
        if result.decided_by == "judge" and result.judge_reason:
            lines.append(f"    judge (approximate): {_show(result.judge_reason, 120)}")
    if not result.sources:
        lines.append("    search returned nothing")
    for number, source in enumerate(result.sources[:3]):
        label = "    search returned: " if number == 0 else " " * 21
        lines.append(
            f"{label}{_show(source.file, 60)} p.{source.page} "
            f"{_show(' '.join(source.text.split()), 70)!r}"
        )
    if len(result.sources) > 3:
        lines.append(" " * 21 + f"... {len(result.sources) - 3} more in the result's sources")
    return lines


def _seconds(value: float) -> str:
    """``2.4 s``, ``3.5 min`` or ``1.2 h``."""
    if value < 60:
        return f"{value:.1f} s"
    if value < 3600:
        return f"{value / 60:.1f} min"
    return f"{value / 3600:.1f} h"


@dataclass(frozen=True)
class CompareReport:
    """What ``ChatboxRAG.compare()`` found. ``print(result)`` shows the table.

    Attributes:
        labels: A short name per config, from the settings it sets, in the order given.
        reports: One ``EvalReport`` per config, in the order given. Each has its own
            index time (configs that share an index show the same time).
        settings: The settings each config sets, as ``reindex(**...)`` takes them.
        shared_with: Per config, the position of an earlier config whose index it
            reused, or ``None`` when its index was built for it.
        best_index: Position of the best config, or ``None`` without answerable questions.
            Search only: most "search correct", then the faster index. With answers: most
            "answer correct", then "I don't know" correct, then search correct.
        total_seconds: Time for the whole comparison.
    """

    labels: list[str]
    reports: list[EvalReport]
    settings: list[dict[str, Any]]
    shared_with: list[int | None]
    best_index: int | None
    total_seconds: float

    @property
    def best(self) -> dict[str, Any]:
        """The best config's settings, for ``rag.reindex(**result.best)``; ``{}`` if none."""
        return {} if self.best_index is None else dict(self.settings[self.best_index])

    @property
    def best_label(self) -> str | None:
        """The best config's label, or ``None``."""
        return None if self.best_index is None else self.labels[self.best_index]

    def _score(self, number: int) -> int:
        """What the ranking uses: answer correct with ``answers=True``, else search correct."""
        report = self.reports[number]
        return report.answer_correct if report.answers else report.search_correct

    def __str__(self) -> str:
        """Readable table, best first, with the near-tie note and the best config's details."""
        first = self.reports[0]
        answers = first.answers
        measure = "answer correct" if answers else "search correct"
        lines = [
            f"{len(self.labels)} configurations, {first.n_questions} questions: "
            f'{first.n_answerable} answerable, {first.n_unanswerable} should be "I don\'t know"',
            "",
        ]
        order = sorted(
            range(len(self.reports)),
            key=lambda n: (n != self.best_index, -self._score(n), n),
        )
        header = ["configuration", "search correct"]
        if answers:
            header += ["answer correct", '"I don\'t know" correct']
        header += ["index time", "search /q"]
        if answers:
            header.append("answer /q (median)")
        rows = []
        for number in order:
            report = self.reports[number]
            shared = self.shared_with[number]
            if shared is not None:
                index = f"same index as {_show(self.labels[shared], 30)}"
            elif report.index_seconds is not None and report.index_pages:
                index = (
                    f"{_seconds(report.index_seconds)} "
                    f"({report.index_seconds / report.index_pages:.2f} s/page)"
                )
            else:
                index = "-"
            row = [
                _show(self.labels[number], 60),
                _share(report.search_correct, report.n_answerable),
            ]
            if answers:
                row += [
                    _share(report.answer_correct, report.n_answerable),
                    _share(report.idk_correct, report.n_unanswerable),
                ]
            row += [index, f"{report.search_seconds_median:.2f} s"]
            if answers:
                median = report.answer_seconds_median
                row.append("-" if median is None else f"{median:.1f} s")
            rows.append(row)
        widths = [max(len(header[c]), *(len(row[c]) for row in rows)) for c in range(len(header))]
        for row in [header, *rows]:
            cells = (f"{cell:<{width}}" for cell, width in zip(row, widths, strict=True))
            lines.append(("  " + "  ".join(cells)).rstrip())
        lines.append("")
        if self.best_index is None:
            lines.append("No answerable questions, so there is no best configuration.")
        else:
            best = self.best_index
            lines.append(f"Best: {_show(self.labels[best], 60)}.")
            if len(self.reports) > 1:
                runner = max(
                    (n for n in range(len(self.reports)) if n != best),
                    key=lambda n: (self._score(n), -n),
                )
                name = _show(self.labels[runner], 60)
                gap = self._score(best) - self._score(runner)
                if gap == 0:
                    lines.append(f"Tied with {name} on {measure}.")
                elif gap <= NEAR_TIE_QUESTIONS:
                    word = "question" if gap == 1 else "questions"
                    lines.append(
                        f"The gap to {name} is {gap} {word} ({measure}), which may be chance."
                    )
            lines.append("Apply it with: rag.reindex(**result.best)")
            if self.reports[best].n_answerable:
                lines.append(
                    f"Each answerable question is {1 / self.reports[best].n_answerable:.0%} "
                    "of the score."
                )
        if answers and first.judge:
            lines.append(
                f"Answers the automatic checks could not decide were judged by "
                f"{_show(first.judge, 60)} (approximate)."
            )
        lines.append(f"Total test time: {_seconds(self.total_seconds)}.")
        if self.best_index is not None:
            text = str(self.reports[self.best_index])
            starts = [
                text.find(marker)
                for marker in (
                    "\nWhy answers failed:",
                    "\nMissed by search (",
                    "\nAnswer not correct",
                )
                if marker in text
            ]
            if starts:
                lines += ["", "Best configuration:", text[min(starts) + 1 :]]
        return "\n".join(lines)
