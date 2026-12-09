"""Result types such as Answer and Source."""

from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

SizeClass = Literal["tiny", "small", "medium", "large"]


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
    """

    text: str
    sources: list[Source]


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
    """

    def __init__(self, sources: Sequence[Source], pieces: Generator[str]) -> None:
        """Wrap the pieces of a running answer."""
        self.sources = list(sources)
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
    """

    file: str
    n_pages: int
    n_chunks: int
    n_parents: int


@dataclass(frozen=True)
class Recommendation:
    """Rule-based settings advice from ``ChatboxRAG.recommend()``.

    Nothing is applied: pass ``settings`` to ``configure(**settings)`` to use it.

    Attributes:
        settings: Recommended values by setting name.
        reasons: How each number was reached.
        warnings: Things to know, such as a very small model.
        current: The values in use for the same settings, for comparison.
    """

    settings: dict[str, int]
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    current: dict[str, Any] = field(default_factory=dict)

    def explain(self) -> str:
        """Readable text: settings (with the current value), reasons and warnings."""
        lines = ["Recommended settings (rule-based, unverified)"]
        for name, value in self.settings.items():
            now = self.current.get(name)
            note = ""
            if now is not None:
                note = "  (in use: same)" if now == value else f"  (in use: {now})"
            lines.append(f"  {name} = {value}{note}")
        lines.append("Why")
        lines += [f"  - {reason}" for reason in self.reasons]
        if self.warnings:
            lines.append("Warnings")
            lines += [f"  - {warning}" for warning in self.warnings]
        lines.append("Apply with: configure(**recommendation.settings); then reindex() if needed.")
        return "\n".join(lines)
