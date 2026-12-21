"""Configuration dataclass and settings."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, get_args

from chatboxrag.chunking import (
    CHUNK_SETTING_NAMES,
    CHUNKING,
    JOIN_PAGES,
    Chunker,
    ChunkSettings,
    check_chunking,
    check_parent_child,
    default_child_overlap,
    default_child_size,
    default_min_chunk_chars,
    default_overlap,
)
from chatboxrag.errors import ConfigError, did_you_mean
from chatboxrag.models import parse_model_name
from chatboxrag.prompts import check_template
from chatboxrag.recommend import (
    BUDGET_CHARS_PER_TOKEN,
    CHUNK_SIZE,
    GROUP_SIZE,
    HISTORY,
    HISTORY_QUESTION_CHARS,
    HISTORY_TURNS,
    KEEP_ALIVE,
    MAX_HISTORY_TURNS,
    MAX_TABLE_BYTES,
    MAX_TABLE_SAMPLE_ROWS,
    MAX_TABLE_TIMEOUT,
    MAX_TOKENS,
    METHOD_DEFAULTS,
    NUM_CTX,
    OVERLAP_PARAGRAPHS,
    OVERLAP_SENTENCES,
    PARENT_CHUNKING,
    PROMPT_OVERHEAD,
    REWRITE_FOLLOWUPS,
    TABLE_MAX_ROWS,
    TABLE_ROWS_LIMIT,
    TABLE_SAMPLE_ROWS,
    TABLE_TIMEOUT,
    TEMPERATURE,
    TOP_K,
    method_key,
)
from chatboxrag.types import SizeClass

# The model settings: RAGConfig fields that pick models (also configure() settings).
MODEL_SETTINGS = ("llm", "embeddings")


# The fallbacks live in the table in recommend.py; the names are kept here.
@dataclass(frozen=True)
class RAGConfig:
    """Settings chosen by the user. ``None`` means "not set": the fallback is used.

    Attributes:
        chunk_size: Maximum chunk length in characters, in every chunking method.
        chunk_overlap: Characters shared by neighbouring chunks (``recursive``, and ``page``
            when a page is split).
        chunking: ``"recursive"``, ``"paragraph"``, ``"paragraph_group"``, ``"page"``,
            ``"parent_child"``, another registered name, or a ``Chunker`` object.
        join_pages: Join pages before splitting, so a chunk may span pages (not for ``page``).
        min_chunk_chars: Paragraphs shorter than this are joined to a neighbour.
        group_size: Paragraphs per chunk for ``paragraph_group``.
        overlap_paragraphs: Paragraphs repeated in the next group.
        overlap_sentences: Sentences repeated when a long paragraph is split.
        child_size: Maximum child length for ``parent_child``.
        child_overlap: Characters shared by neighbouring children (``parent_child``).
        parent_chunking: How ``parent_child`` builds parents: ``"recursive"``,
            ``"paragraph"`` or ``"page"``.
        top_k: Number of chunks (for ``parent_child``: parents) given to the model.
        min_score: Minimum similarity (-1 to 1) needed to answer; ``None`` is off.
        temperature: Randomness of the model.
        num_ctx: Context window sent to Ollama.
        max_tokens: Maximum answer length.
        seed: Seed for repeatable output.
        prompt_template: Optional custom template with exactly the ``{context}`` and
            ``{question}`` fields; ``None`` uses the built-in prompt.
        keep_alive: Seconds a model stays loaded after a request; -1 keeps it loaded.
        llm_size_class: Overrides the detected size class of the language model. With
            ``"small"``, ``"medium"`` or ``"large"`` the model may also choose between documents
            and tables when the rules cannot, whatever its detected size.
        llm: Chat model name, ``ollama:<model>``; the same as ``ChatboxRAG(llm=...)``.
            A ready model object goes to ``ChatboxRAG(llm=...)``, not here.
        embeddings: Embedding model name, ``ollama:<model>``; the same as
            ``ChatboxRAG(embeddings=...)``. Used by ``compare()`` to test other models.
        history: Store every question and answer (off by default).
        history_turns: With ``history``, how many earlier turns the model sees (0 to 20); 0
            answers every question on its own.
        rewrite_followups: Let the model rewrite a follow-up question so that search can
            understand it (one extra call); off searches for the previous question plus this one.
        max_table_bytes: ``add_table()`` refuses a bigger file.
        table_sample_rows: Rows of each table the model sees when it writes SQL (0 to 20).
        table_max_rows: Rows a table question returns at most (1 to 100,000).
        table_timeout: Seconds one SQL query may run.
    """

    chunk_size: int | None = None
    chunk_overlap: int | None = None
    chunking: str | Chunker | None = None
    join_pages: bool | None = None
    min_chunk_chars: int | None = None
    group_size: int | None = None
    overlap_paragraphs: int | None = None
    overlap_sentences: int | None = None
    child_size: int | None = None
    child_overlap: int | None = None
    parent_chunking: str | None = None
    top_k: int | None = None
    min_score: float | None = None
    temperature: float | None = None
    num_ctx: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    prompt_template: str | None = None
    keep_alive: int | None = None
    llm_size_class: SizeClass | None = None
    llm: str | None = None
    embeddings: str | None = None
    history: bool | None = None
    history_turns: int | None = None
    rewrite_followups: bool | None = None
    max_table_bytes: int | None = None
    table_sample_rows: int | None = None
    table_max_rows: int | None = None
    table_timeout: float | None = None

    def __post_init__(self) -> None:
        """Reject values that can never work.

        Every message names the setting, the value given and what is allowed.

        Raises:
            ConfigError: A setting has the wrong type or is out of range.
        """
        for name in ("top_k", "num_ctx", "max_tokens", "max_table_bytes"):
            _check_whole(name, getattr(self, name), 1)
        if self.seed is not None:
            _check_whole("seed", self.seed, None)
        if self.keep_alive is not None and (
            isinstance(self.keep_alive, bool)
            or not isinstance(self.keep_alive, int)
            or self.keep_alive < -1
        ):
            raise ConfigError(
                f"keep_alive must be whole seconds (0 or more) or -1 to keep the models "
                f"loaded; got {self.keep_alive!r}."
            )
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, int | float)
            or self.temperature < 0
        ):
            raise ConfigError(f"temperature must be a number, 0 or more; got {self.temperature!r}.")
        if self.min_score is not None and (
            isinstance(self.min_score, bool)
            or not isinstance(self.min_score, int | float)
            or not -1 <= self.min_score <= 1
        ):
            raise ConfigError(
                f"min_score must be a number from -1 to 1, or None to turn it off; "
                f"got {self.min_score!r}."
            )
        for name in ("history", "rewrite_followups"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ConfigError(f"{name} must be True or False; got {value!r}.")
        for name, low, high in (
            ("history_turns", 0, MAX_HISTORY_TURNS),
            ("table_sample_rows", 0, MAX_TABLE_SAMPLE_ROWS),
            ("table_max_rows", 1, TABLE_ROWS_LIMIT),
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high
            ):
                raise ConfigError(
                    f"{name} must be a whole number from {low} to {high}; got {value!r}."
                )
        seconds = self.table_timeout
        if seconds is not None and (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not 0 < seconds <= MAX_TABLE_TIMEOUT
        ):
            raise ConfigError(
                f"table_timeout must be seconds, above 0 and at most {MAX_TABLE_TIMEOUT}; "
                f"got {seconds!r}."
            )
        if self.llm_size_class is not None and self.llm_size_class not in get_args(SizeClass):
            classes = get_args(SizeClass)
            raise ConfigError(
                f"llm_size_class must be one of {', '.join(classes)}; "
                f"got {self.llm_size_class!r}.{did_you_mean(self.llm_size_class, classes)}"
            )
        for name in MODEL_SETTINGS:
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str):
                raise ConfigError(
                    f"{name} in RAGConfig must be a model name such as 'ollama:<model>'; "
                    f"got {type(value).__name__}. Pass a model object to "
                    f"ChatboxRAG({name}=...) instead."
                )
            parse_model_name(value)  # raises for a malformed or cloud name
        if self.prompt_template is not None:
            check_template(self.prompt_template)
        if self.chunking is not None:
            check_chunking(self.chunking)
        chunk_settings(self)  # validates the chunking values together


def _check_whole(name: str, value: object, minimum: int | None) -> None:
    """Require a whole number (not a bool), at least ``minimum`` if one is given."""
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or (minimum is not None and value < minimum)
    ):
        allowed = "a whole number" if minimum is None else f"a whole number, {minimum} or more"
        raise ConfigError(f"{name} must be {allowed}; got {value!r}.")


def _method_default(config: RAGConfig, name: str, fallback: int) -> int:
    """A fallback that depends on the chosen method, else the global one."""
    key = method_key(config.chunking, config.parent_chunking)
    return METHOD_DEFAULTS.get(key, {}).get(name, fallback)


def chunk_settings(config: RAGConfig) -> ChunkSettings:
    """Resolve the chunking values; unset ones get fallbacks that fit ``chunk_size``.

    Raises:
        ConfigError: A value or combination is invalid.
    """
    size = config.chunk_size
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ConfigError(f"chunk_size must be a whole number, 1 or more; got {size!r}.")
    size = _method_default(config, "chunk_size", CHUNK_SIZE) if size is None else size
    c = config
    child = c.child_size
    if child is None:
        child = default_child_size(size)
    child_overlap = c.child_overlap
    if child_overlap is None:
        # A wrong child_size type is reported by ChunkSettings, not here.
        valid = isinstance(child, int) and not isinstance(child, bool)
        child_overlap = default_child_overlap(child) if valid else 0
    # Values are passed on unchanged, so ChunkSettings rejects wrong types.
    settings = ChunkSettings(
        chunk_size=size,
        chunk_overlap=default_overlap(size) if c.chunk_overlap is None else c.chunk_overlap,
        join_pages=JOIN_PAGES if c.join_pages is None else c.join_pages,
        min_chunk_chars=(
            default_min_chunk_chars(size) if c.min_chunk_chars is None else c.min_chunk_chars
        ),
        group_size=GROUP_SIZE if c.group_size is None else c.group_size,
        overlap_paragraphs=(
            OVERLAP_PARAGRAPHS if c.overlap_paragraphs is None else c.overlap_paragraphs
        ),
        overlap_sentences=OVERLAP_SENTENCES if c.overlap_sentences is None else c.overlap_sentences,
        child_size=child,
        child_overlap=child_overlap,
        parent_chunking=PARENT_CHUNKING if c.parent_chunking is None else c.parent_chunking,
    )
    if c.chunking == "parent_child":
        check_parent_child(settings)
    return settings


@dataclass(frozen=True)
class Settings:
    """The values actually in effect."""

    chunk_size: int
    chunk_overlap: int
    chunking: str | Chunker
    chunk: ChunkSettings
    top_k: int
    min_score: float | None
    temperature: float
    num_ctx: int
    max_tokens: int
    seed: int | None
    prompt_template: str | None
    keep_alive: int
    llm_size_class: SizeClass | None
    history: bool
    history_turns: int
    rewrite_followups: bool
    max_table_bytes: int
    table_sample_rows: int
    table_max_rows: int
    table_timeout: float


def resolve(config: RAGConfig) -> Settings:
    """Fill every unset value with its fallback."""
    chunk = chunk_settings(config)
    return Settings(
        chunk_size=chunk.chunk_size,
        chunk_overlap=chunk.chunk_overlap,
        chunking=CHUNKING if config.chunking is None else config.chunking,
        chunk=chunk,
        top_k=_method_default(config, "top_k", TOP_K) if config.top_k is None else config.top_k,
        min_score=config.min_score,
        temperature=TEMPERATURE if config.temperature is None else config.temperature,
        num_ctx=NUM_CTX if config.num_ctx is None else config.num_ctx,
        max_tokens=MAX_TOKENS if config.max_tokens is None else config.max_tokens,
        seed=config.seed,
        keep_alive=KEEP_ALIVE if config.keep_alive is None else config.keep_alive,
        llm_size_class=config.llm_size_class,
        prompt_template=config.prompt_template,
        history=HISTORY if config.history is None else config.history,
        history_turns=HISTORY_TURNS if config.history_turns is None else config.history_turns,
        rewrite_followups=(
            REWRITE_FOLLOWUPS if config.rewrite_followups is None else config.rewrite_followups
        ),
        max_table_bytes=(
            MAX_TABLE_BYTES if config.max_table_bytes is None else config.max_table_bytes
        ),
        table_sample_rows=(
            TABLE_SAMPLE_ROWS if config.table_sample_rows is None else config.table_sample_rows
        ),
        table_max_rows=TABLE_MAX_ROWS if config.table_max_rows is None else config.table_max_rows,
        table_timeout=TABLE_TIMEOUT if config.table_timeout is None else config.table_timeout,
    )


def context_budget_problem(settings: Settings) -> str | None:
    """Explain why the retrieved text may not fit ``num_ctx``, or ``None`` if it fits.

    Estimate: ``top_k`` chunks of ``chunk_size`` characters at 3 characters per token,
    against ``num_ctx`` minus the prompt overhead and ``max_tokens``. With ``history`` on, each
    earlier turn counts as a question of the greatest length shown plus ``max_tokens``.
    """
    needed = math.ceil(settings.top_k * settings.chunk_size / BUDGET_CHARS_PER_TOKEN)
    usable = settings.num_ctx - PROMPT_OVERHEAD - settings.max_tokens
    turns = settings.history_turns if settings.history else 0
    if turns:
        question = math.ceil(HISTORY_QUESTION_CHARS / BUDGET_CHARS_PER_TOKEN)
        needed += turns * (question + settings.max_tokens)
    if needed <= usable:
        return None
    if turns:
        return (
            f"top_k ({settings.top_k}) x chunk_size ({settings.chunk_size}) plus history_turns "
            f"({turns}) is about {needed} tokens, more than the {usable} left in num_ctx "
            f"({settings.num_ctx}) after the prompt and max_tokens; lower top_k, chunk_size or "
            f"history_turns, or raise num_ctx."
        )
    return (
        f"top_k ({settings.top_k}) x chunk_size ({settings.chunk_size}) is about {needed} "
        f"tokens, more than the {usable} left in num_ctx ({settings.num_ctx}) after the "
        f"prompt and max_tokens; lower top_k or chunk_size, or raise num_ctx."
    )


# --- changing settings ---------------------------------------------------------------

# The settings without the models. The models are tracked by ChatboxRAG itself, so they
# are never part of its stored config or a save file.
CONFIG_FIELDS = tuple(f.name for f in fields(RAGConfig) if f.name not in MODEL_SETTINGS)


def explicit_settings(config: RAGConfig) -> dict[str, Any]:
    """The settings the user set, as plain values for a save file.

    ``prompt_template`` is left out (it is saved with the prompts) and a chunker object is
    saved by name. There is no ``base_url``: it is not a ``RAGConfig`` field and is never stored.
    """
    out: dict[str, Any] = {}
    for name in CONFIG_FIELDS:
        value = getattr(config, name)
        if value is None or name == "prompt_template":
            continue
        out[name] = value if isinstance(value, str | int | float | bool) else value.name
    return out


def merge_config(config: RAGConfig, changes: Mapping[str, Any]) -> RAGConfig:
    """A new config with ``changes`` applied; everything else stays as it was.

    A value of ``None`` puts that setting back to automatic. The result is validated as
    at construction, so a bad value raises before anything is applied.

    Raises:
        ConfigError: An unknown setting name, or any invalid value or combination.
    """
    for name in changes:
        if name in CONFIG_FIELDS:
            continue
        valid = ", ".join(sorted({*CONFIG_FIELDS, *MODEL_SETTINGS}))
        if name == "model":
            raise ConfigError(
                "unknown setting 'model': use llm=... to change the chat model "
                "(for example llm='ollama:qwen2.5:7b')."
            )
        if name == "base_url":
            raise ConfigError(
                "base_url cannot be changed after construction: another server changes which "
                "models exist and where your text goes. Create a new ChatboxRAG(base_url=...)."
            )
        raise ConfigError(
            f"unknown setting {name!r}.{did_you_mean(name, [*CONFIG_FIELDS, *MODEL_SETTINGS])} "
            f"Valid settings: {valid}."
        )
    values = {name: getattr(config, name) for name in CONFIG_FIELDS}
    values.update(changes)
    return RAGConfig(**values)


def settings_values(settings: Settings, chunker_name: str) -> dict[str, Any]:
    """The resolved values in the order ``get_config()`` shows them (no models, no prompt)."""
    chunk = settings.chunk
    return {
        "chunking": chunker_name,
        "chunk_size": chunk.chunk_size,
        "chunk_overlap": chunk.chunk_overlap,
        "join_pages": chunk.join_pages,
        "min_chunk_chars": chunk.min_chunk_chars,
        "group_size": chunk.group_size,
        "overlap_paragraphs": chunk.overlap_paragraphs,
        "overlap_sentences": chunk.overlap_sentences,
        "child_size": chunk.child_size,
        "child_overlap": chunk.child_overlap,
        "parent_chunking": chunk.parent_chunking,
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "temperature": settings.temperature,
        "num_ctx": settings.num_ctx,
        "max_tokens": settings.max_tokens,
        "seed": settings.seed,
        "keep_alive": settings.keep_alive,
        "history": settings.history,
        "history_turns": settings.history_turns,
        "rewrite_followups": settings.rewrite_followups,
        "max_table_bytes": settings.max_table_bytes,
        "table_sample_rows": settings.table_sample_rows,
        "table_max_rows": settings.table_max_rows,
        "table_timeout": settings.table_timeout,
    }


def stale_description(
    built: Mapping[str, Any] | None,
    built_embeddings: str | None,
    current: Mapping[str, Any],
    current_embeddings: str,
) -> tuple[str, str] | None:
    """Compare how an index was built with the current settings.

    Args:
        built: Chunker ``{"name", "settings"}`` recorded with the index.
        built_embeddings: Embedding model label recorded with the index.
        current: The same for the current chunker.
        current_embeddings: Label of the embedding model that is set now.

    Returns:
        ``None`` if they match, else ``(old, new)`` texts listing only what differs.
    """

    def flat(info: Mapping[str, Any] | None) -> dict[str, Any]:
        return {} if info is None else {"chunking": info["name"], **info["settings"]}

    old, new = flat(built), flat(current)
    missing = object()
    differing = [
        key
        for key in dict.fromkeys([*old, *new])
        if json.dumps(old.get(key, missing), default=repr)
        != json.dumps(new.get(key, missing), default=repr)
    ]
    old_parts = [f"{key}={old[key]!r}" for key in differing if key in old]
    new_parts = [f"{key}={new[key]!r}" for key in differing if key in new]
    if built_embeddings != current_embeddings:
        old_parts.append(f"embeddings={built_embeddings}")
        new_parts.append(f"embeddings={current_embeddings}")
    if not old_parts and not new_parts:
        return None
    return " ".join(old_parts), " ".join(new_parts)


@dataclass(frozen=True)
class IndexStatus:
    """What ``show_config()`` prints about the index; counts only."""

    n_documents: int
    n_chunks: int
    n_parents: int
    n_pages: int
    built_with: str
    stale: tuple[str, str] | None


_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Chunking", ("chunking", *CHUNK_SETTING_NAMES)),
    ("Retrieval", ("top_k", "min_score")),
    (
        "Models",
        (
            "llm",
            "embeddings",
            "llm_size_class",
            "temperature",
            "num_ctx",
            "max_tokens",
            "seed",
            "keep_alive",
            "base_url",
        ),
    ),
    ("History", ("history", "history_turns", "rewrite_followups")),
    ("Tables", ("max_table_bytes", "table_sample_rows", "table_max_rows", "table_timeout")),
)


def format_config(
    values: Mapping[str, Any],
    defaults: Mapping[str, Any],
    unused: set[str],
    index: IndexStatus,
) -> str:
    """Readable settings text.

    It holds only settings and counts, never file names or any text from documents,
    rules or templates.

    Args:
        values: ``get_config()``.
        defaults: The default value of each setting for the chosen method.
        unused: Chunking settings the method does not use.
        index: Counts and staleness of the index.
    """
    lines = ["ChatboxRAG settings  (* = differs from the default for this method)"]
    for title, names in _GROUPS:
        lines.append("")
        lines.append(title)
        for name in names:
            if name not in values:
                continue
            value = values[name]
            shown = "off" if name == "min_score" and value is None else repr(value)
            if name in ("chunking", "llm", "embeddings", "base_url"):
                shown = str(value)
            note = ""
            if name in defaults and value != defaults[name]:
                note = f" *  (default {defaults[name]!r})"
            if name in unused:
                note += "  (not used by this method)"
            if name == "llm_size_class":
                note += "  (estimated from the name unless set)"
            lines.append(f"  {name:<19}{shown}{note}")
    template = "custom" if values.get("prompt_template") is not None else "built-in"
    lines += ["", "Prompt", f"  rules: {len(values.get('prompt_rules', []))}, template: {template}"]
    lines += ["", "Index"]
    lines.append(
        f"  documents: {index.n_documents}, chunks: {index.n_chunks}, "
        f"parents: {index.n_parents}, pages kept: {index.n_pages}"
    )
    lines.append(f"  built with: {index.built_with or 'nothing indexed yet'}")
    if index.stale is None:
        lines.append("  status: up to date")
    else:
        old, new = index.stale
        lines.append(f"  status: STALE. Built with {old}; now set to {new}. Run reindex().")
    return "\n".join(lines)
