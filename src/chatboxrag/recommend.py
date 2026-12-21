"""Rule-based (Layer 1) settings recommendation, and the one table of default numbers.

This module has two jobs that share their numbers:

* the **table** below holds every default and every recommendation constant, so a later
  evaluation can change them in one place (``chunking.py`` and ``config.py`` import their
  fallbacks from here);
* ``recommend_settings`` applies the recommendation formula to plain values. It needs no model
  and imports nothing from the rest of the package except the result types.

The other advice (model size, history, tables, routing) comes from the pure functions at the end.
"""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from chatboxrag.errors import ConfigError
from chatboxrag.types import Recommendation, SizeClass, _show

# ======================================================================================
# THE TABLE: every default and recommended number. Change them here and nowhere else.
# ======================================================================================

# --- fallbacks: what you get when a setting is not set -------------------------
CHUNK_SIZE = 800  # characters; recursive, paragraph, paragraph_group, custom methods
MAX_DEFAULT_OVERLAP = 80  # overlap fallback is about 10% of chunk_size, at most this
MIN_CHUNK_CHARS = 200
GROUP_SIZE = 2
OVERLAP_PARAGRAPHS = 0
OVERLAP_SENTENCES = 1
TOP_K = 4
TEMPERATURE = 0.0
NUM_CTX = 4096
MAX_TOKENS = 256
KEEP_ALIVE = 1800  # seconds
HISTORY = False  # questions and answers are stored only when the user asks for it
HISTORY_TURNS = 3  # earlier turns the model sees
MAX_HISTORY_TURNS = 20
REWRITE_FOLLOWUPS = True
HISTORY_QUESTION_CHARS = 500  # an earlier question is cut at this length in prompts
MAX_TABLE_BYTES = 1 << 30  # 1 GiB: a bigger table file is refused
TABLE_SAMPLE_ROWS = 3  # sample rows per table in the SQL prompt
MAX_TABLE_SAMPLE_ROWS = 20
TABLE_MAX_ROWS = 1_000  # rows returned for a table question
TABLE_ROWS_LIMIT = 100_000  # the most table_max_rows may be
TABLE_TIMEOUT = 10  # seconds one SQL query may run
MAX_TABLE_TIMEOUT = 86_400
TABLE_WARN_BYTES = 100_000_000  # a table file above this size gives a warning

# parent_child (slice 8: 7e measured 2000/400/top_k 2 as clearly worst, 800/300/top_k 4 best)
PARENT_CHUNK_SIZE = 800  # the parent; children are what is embedded
PARENT_TOP_K = 4  # parents given to the model
CHILD_SIZE = 300  # child fallback is min(CHILD_SIZE, chunk_size // 2)
CHILD_OVERLAP = 40  # child overlap fallback is about 10% of child_size, at most this
PARENT_CHUNKING = "recursive"

# --- the recommendation formula ------------------------------------------------------------
FACTUAL_TOKENS = 200  # chunk size for factual questions, in tokens
ANALYTICAL_TOKENS = 800  # chunk size for analytical questions, in tokens
EMBEDDING_FRACTION = 0.8  # share of the embedding model's context one chunk may use
UNKNOWN_EMBEDDING_TOKENS = 512  # assumed when the embedding context is not known
PROMPT_OVERHEAD = 150  # tokens kept for the prompt's own text
SIZE_CAP_TOKENS: Mapping[str, int] = {"tiny": 1200, "small": 2000, "medium": 3000, "large": 4000}
MIN_TOP_K = 2
MAX_TOP_K = 4
OVERLAP_FRACTION = 0.10
MIN_OVERLAP_TOKENS = 128  # below this chunk size no overlap is recommended
CHARS_PER_TOKEN_EN = 4  # used to turn the recommended tokens into characters
CHARS_PER_TOKEN_OTHER = 3
BUDGET_CHARS_PER_TOKEN = 3  # cautious estimate for the context budget check
SCANNED_PAGE_WARNING = 0.2  # warn when more pages than this share have no text
MIN_ENGLISH_STOPWORD_SHARE = 0.12  # share of common English words in English prose

# --- size of the chat model (unverified) ---------------------------------------------------
# Billions of parameters: below 2 is tiny, below 5 small, up to 10 medium, above that large.
SMALL_FROM_BILLIONS = 2.0
MEDIUM_FROM_BILLIONS = 5.0
MEDIUM_MAX_BILLIONS = 10.0
REWRITE_MIN_BILLIONS = 3.0  # advised for rewriting follow-up questions
TABLE_MIN_BILLIONS = 3.0  # advised for table questions


@dataclass(frozen=True)
class RamRule:
    """The model size advised from ``from_gb`` GB of memory on."""

    from_gb: float
    advised: str
    size_class: SizeClass  # models of this class or a smaller one count as fitting
    example: str


# A GB is 10^9 bytes here: a "16 GB" computer reports a little less than 16 * 2^30 bytes.
BYTES_PER_GB = 1_000_000_000
RAM_TABLE = (
    RamRule(0, "up to about 1.5B", "tiny", "ollama:qwen2.5:1.5b"),
    RamRule(8, "about 3B", "small", "ollama:qwen2.5:3b"),
    RamRule(16, "7 to 8B", "medium", "ollama:qwen2.5:7b"),
    RamRule(32, "up to about 14B", "large", "ollama:qwen2.5:14b"),
)
RAM_MAX_BILLIONS = 15.0  # the most the last row allows ("14B" models have 14.8B)
GPU_MOSTLY = 0.5  # above this share of the model in GPU memory it "runs on the GPU"
GPU_TIMEOUT = 2.0  # seconds; asking Ollama about loaded models and context must not hang
MUCH_LARGER_CONTEXT = 4  # hint when the model supports this many times num_ctx

# --- columns that need a description -------------------------------------------------------
CODE_MAX_VALUES = 10  # a column with at most this many different values can hold codes
CODE_MAX_CHARS = 3  # ... if they are whole numbers or text of at most this length
CODE_SCAN_SECONDS = 5.0  # time for looking at the columns of all tables
SHORT_NAME_LETTERS = 3  # a column name this short is probably an abbreviation
SHOWN_COLUMNS = 5  # columns named per hint
# Whole numbers under these names explain themselves.
PLAIN_NUMBER_NAMES = frozenset({"year", "month", "day", "quarter"})
NORMAL_NAMES = frozenset(
    {
        *("id", "city", "date", "name", "type", "year"),
        *("age", "day", "tax", "sex", "zip", "url"),
    }
)
ABBREVIATIONS = frozenset({"cd", "dt", "amt", "qty", "pct", "nm", "nr"})

# --- performance, not quality --------------------------------------------------------------
EMBED_BATCH_SIZE = 32  # texts per embedding request

# Per-method fallbacks that differ from the global ones (a value the user sets always wins).
METHOD_DEFAULTS: dict[str, dict[str, int]] = {
    "parent_child": {"chunk_size": PARENT_CHUNK_SIZE, "top_k": PARENT_TOP_K},
}

# ======================================================================================

QUERY_STYLES = ("factual", "analytical")
# Methods that use ``chunk_overlap`` (the others would ignore and warn about it).
OVERLAP_METHODS = ("recursive",)

_STOPWORDS = frozenset(
    {
        *("the", "of", "and", "to", "in", "is", "that", "it", "for", "was", "on", "are"),
        *("as", "with", "be", "this", "by", "from", "or", "an", "at", "which", "not"),
        *("have", "has", "but", "we", "can", "their", "these", "they", "also", "its"),
        *("been", "were", "more", "such"),
    }
)


def detect_language(text: str) -> str:
    """Guess ``"en"`` or ``"other"`` from the share of common English words.

    Text with too few words to judge counts as English, so no false warning appears.
    """
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if len(words) < 50:
        return "en"
    share = sum(1 for word in words if word in _STOPWORDS) / len(words)
    return "en" if share >= MIN_ENGLISH_STOPWORD_SHARE else "other"


def recommend_settings(
    *,
    query_style: str,
    size_class: SizeClass,
    num_ctx: int,
    max_tokens: int,
    embedding_max_tokens: int | None,
    language: str = "en",
    method: str = "recursive",
    parameter_size: str | None = None,
    scanned_ratio: float = 0.0,
    current: Mapping[str, object] | None = None,
) -> Recommendation:
    """Apply the Layer 1 formula to plain values.

    Args:
        query_style: ``"factual"`` or ``"analytical"``.
        size_class: Size class of the language model.
        num_ctx: Context window sent to Ollama.
        max_tokens: Maximum answer length.
        embedding_max_tokens: Context of the embedding model; ``None`` if unknown.
        language: ``"en"`` or anything else.
        method: The chunking method in use; decides which settings are returned.
        parameter_size: Parameter count as Ollama reports it, for the messages only.
        scanned_ratio: Share of pages without extractable text.
        current: The settings in use, shown next to the recommendation.

    Raises:
        ConfigError: ``query_style`` is not one of the two styles.
    """
    if query_style not in QUERY_STYLES:
        raise ConfigError(
            f"query_style must be one of {', '.join(QUERY_STYLES)}; got {query_style!r}."
        )
    reasons: list[str] = []
    warnings: list[str] = []

    chunk = FACTUAL_TOKENS if query_style == "factual" else ANALYTICAL_TOKENS
    reasons.append(f"{query_style} questions: about {chunk} tokens per chunk")

    embedding = embedding_max_tokens or UNKNOWN_EMBEDDING_TOKENS
    limit = int(embedding * EMBEDDING_FRACTION)
    if chunk > limit:
        chunk = limit
        reasons.append(
            f"chunk capped at {limit} tokens: {EMBEDDING_FRACTION:.0%} of the "
            f"embedding context ({embedding})"
        )
        warnings.append(
            f"the embedding model reads only {embedding} tokens, so chunks are capped at {limit}; "
            "a model with a longer context would allow larger chunks"
        )

    usable = num_ctx - PROMPT_OVERHEAD - max_tokens
    if usable <= 0:
        warnings.append(
            f"num_ctx ({num_ctx}) leaves no room after the prompt ({PROMPT_OVERHEAD} tokens) "
            f"and max_tokens ({max_tokens}); raise num_ctx or lower max_tokens"
        )
    cap = SIZE_CAP_TOKENS[size_class]
    budget = max(min(usable, cap), 2)
    reasons.append(
        f"context budget {budget} tokens = min(num_ctx {num_ctx} - {PROMPT_OVERHEAD} prompt "
        f"- {max_tokens} answer = {usable}, limit for a {size_class} model {cap})"
    )
    if chunk > budget // 2:
        chunk = max(budget // 2, 1)
        reasons.append(f"chunk lowered to {chunk} tokens so that at least 2 chunks fit")
    top_k = min(max(budget // chunk, MIN_TOP_K), MAX_TOP_K)
    reasons.append(f"top_k {top_k}: budget // chunk, kept between {MIN_TOP_K} and {MAX_TOP_K}")
    overlap = 0 if chunk < MIN_OVERLAP_TOKENS else round(chunk * OVERLAP_FRACTION)

    per_token = CHARS_PER_TOKEN_EN if language == "en" else CHARS_PER_TOKEN_OTHER
    chunk_size = chunk * per_token
    reasons.append(f"{per_token} characters per token for this language: chunk_size {chunk_size}")

    settings: dict[str, int] = {"chunk_size": chunk_size, "top_k": top_k}
    if method == "parent_child":
        child = max(1, min(CHILD_SIZE, chunk_size // 2, limit * per_token))
        settings["child_size"] = child
        settings["child_overlap"] = min(CHILD_OVERLAP, child // 10)
        reasons.append("parent_child: chunk_size is the parent; children are searched")
    elif method in OVERLAP_METHODS:
        settings["chunk_overlap"] = overlap * per_token

    if size_class == "tiny":
        size = f" ({parameter_size} parameters)" if parameter_size else ""
        warnings.append(
            f"the language model is very small{size}. Models of this size are demo quality: "
            "they often answer wrongly even when the right text was found. For real use, "
            "choose a model of about 7B parameters or more"
        )
    if scanned_ratio > SCANNED_PAGE_WARNING:
        warnings.append(
            f"{scanned_ratio:.0%} of the pages have no extractable text; they may be scans "
            "(OCR is not supported)"
        )
    if language != "en":
        warnings.append(
            "the text does not look English; consider a multilingual embedding model such as "
            "bge-m3 (reindex() is needed after changing it)"
        )
    warnings.append(
        "min_score is not recommended yet (no universal value); use search() to see scores"
    )
    return Recommendation(settings, reasons, warnings, dict(current or {}))


# --- size of the chat model ----------------------------------------------------------------


@dataclass(frozen=True)
class ModelSize:
    """What is known about the size of the chat model.

    Attributes:
        text: The size as shown to the user, such as ``"7.6B"``; empty if unknown.
        billions: Billions of parameters, if a number is known.
        size_class: The class, if anything is known.
    """

    text: str = ""
    billions: float | None = None
    size_class: SizeClass | None = None


def class_of(billions: float) -> SizeClass:
    """The size class for a number of parameters."""
    if billions < SMALL_FROM_BILLIONS:
        return "tiny"
    if billions < MEDIUM_FROM_BILLIONS:
        return "small"
    return "medium" if billions <= MEDIUM_MAX_BILLIONS else "large"


def ram_rule(ram_bytes: float) -> RamRule:
    """The row of the table for this much memory."""
    gigabytes = ram_bytes / BYTES_PER_GB
    return [rule for rule in RAM_TABLE if gigabytes >= rule.from_gb][-1]


def _ram_text(ram_bytes: int) -> str:
    """``"17 GB RAM"``; with a decimal when rounding would show another row of the table."""
    gigabytes = ram_bytes / BYTES_PER_GB
    if gigabytes >= 1 and ram_rule(round(gigabytes) * BYTES_PER_GB) == ram_rule(ram_bytes):
        return f"{round(gigabytes)} GB RAM"
    return f"{math.floor(gigabytes * 10) / 10:g} GB RAM"


def _fits(size: ModelSize, rule: RamRule) -> bool:
    order = list(SIZE_CAP_TOKENS)  # tiny to large
    if size.size_class is None or order.index(size.size_class) > order.index(rule.size_class):
        return False
    return size.billions is None or size.billions <= RAM_MAX_BILLIONS


def model_advice(
    label: str,
    size: ModelSize,
    *,
    ram_bytes: int | None,
    cpu_count: int | None = None,
    gpu: float | None = None,
    local: bool = True,
) -> str:
    """Whether the chat model fits this computer, in one line.

    Args:
        label: The chat model, as the user wrote it.
        size: What is known about its size.
        ram_bytes: Memory of this computer; ``None`` if it could not be read.
        cpu_count: CPU cores, shown only.
        gpu: Share of the loaded model that is in GPU memory; ``None`` if unknown.
        local: Whether Ollama runs on this computer.
    """
    label = _show(label, 80)
    on_gpu = gpu is not None and gpu > GPU_MOSTLY
    facts = []
    if local and ram_bytes is not None:
        facts.append(_ram_text(ram_bytes))
        if cpu_count and not on_gpu:
            facts.append(f"{cpu_count} CPU core{'' if cpu_count == 1 else 's'}")
    if size.text:
        facts.append(f"model {size.text}")
    known = ", ".join(facts)

    if on_gpu:
        text = f"{label} is running on the GPU ({gpu:.0%} of it), so no smaller model is advised"
        text += f": {known}" if known else ""
    elif size.size_class is None:
        text = (
            "the size of the chat model is not known, so there is no size advice; "
            "set llm_size_class"
        )
    elif not local:
        text = (
            "Ollama runs on another computer, whose RAM is not known, so there is no size "
            f"advice: {known}"
        )
    elif ram_bytes is None:
        text = (
            "the RAM of this computer could not be read, so there is no size advice: "
            f"model {size.text}"
        )
    else:
        rule = ram_rule(ram_bytes)
        verdict = (
            "should fit" if _fits(size, rule) else f"may be slow or not fit; try {rule.example}"
        )
        text = f"{label} {verdict}: {known}; advised for this RAM: {rule.advised}"

    if gpu is None:
        found = "GPU use unknown"
    elif on_gpu:
        found = "running on the GPU"
    else:
        found = f"{gpu:.0%} on the GPU" if gpu > 0 else "GPU not detected"
    return f"{text} (rule-based, unverified; {found})"


def num_ctx_hint(num_ctx: int, supported: int | None) -> str | None:
    """A hint that the model could read more than the default ``num_ctx``. Never applied."""
    if supported is None or supported < num_ctx * MUCH_LARGER_CONTEXT:
        return None
    return (
        f"num_ctx is the default {num_ctx}, but the model supports {supported}: raising it (for "
        f"example num_ctx={num_ctx * 2}) gives more room for chunks and earlier turns, but uses "
        "more memory and is slower"
    )


# --- history -------------------------------------------------------------------------------


def history_advice(
    *,
    wanted: int,
    num_ctx: int,
    max_tokens: int,
    top_k: int,
    chunk_size: int,
    stored: Sequence[tuple[str, str]] = (),
    rewrite: bool = True,
    tiny: bool = False,
    size: ModelSize | None = None,
    history_on: bool = True,
) -> tuple[list[str], int | None]:
    """How many earlier turns fit, and whether the model can rewrite follow-up questions.

    Args:
        wanted: The ``history_turns`` the user set, else the fallback.
        num_ctx: Context window.
        max_tokens: Maximum answer length.
        top_k: Chunks given to the model.
        chunk_size: Characters per chunk.
        stored: Questions and answers of earlier turns, as the prompt shows them.
        rewrite: Whether follow-up questions are rewritten.
        tiny: Whether the chat model counts as tiny.
        size: Size of the chat model, for the message.
        history_on: Whether history is on.

    Returns:
        The lines (they never quote a turn), and the ``history_turns`` to use; ``None`` when
        not even one turn fits.
    """
    if wanted == 0:  # the model sees no earlier turns, and nothing is rewritten
        return [], 0
    if stored:
        characters = sum(len(question) + len(answer) for question, answer in stored)
        cost = max(1, math.ceil(characters / len(stored) / BUDGET_CHARS_PER_TOKEN))
        turns = "1 stored turn" if len(stored) == 1 else f"{len(stored)} stored turns"
        basis = f"average of {turns}"
    else:
        cost = math.ceil(HISTORY_QUESTION_CHARS / BUDGET_CHARS_PER_TOKEN) + max_tokens
        basis = "assumed"
    chunks = math.ceil(top_k * chunk_size / BUDGET_CHARS_PER_TOKEN)
    free = num_ctx - PROMPT_OVERHEAD - max_tokens - chunks
    numbers = (
        f"about {cost} tokens per turn ({basis}), {free} tokens free = num_ctx {num_ctx} - "
        f"{PROMPT_OVERHEAD} prompt - {max_tokens} answer - {chunks} for {top_k} "
        f"chunk{'' if top_k == 1 else 's'}"
    )
    advised: int | None = min(wanted, max(free, 0) // cost)
    if advised == wanted:
        lines = [f"history_turns {wanted} fits: {numbers}"]
    elif advised:
        lines = [f"history_turns {wanted} does not fit; use {advised}: {numbers}"]
    else:
        advised = None
        lines = [f"no earlier turn fits: {numbers}; raise num_ctx, or lower top_k or chunk_size"]
    if tiny and rewrite:
        shown = f" ({size.text})" if size and size.text else ""
        lines.append(
            f"a tiny model{shown} rewrites follow-up questions unreliably: set "
            f"rewrite_followups=False or use a model of about {REWRITE_MIN_BILLIONS:g}B or more"
        )
    if not history_on:
        lines = [f"when history is on: {line}" for line in lines]
    return lines, advised


# --- tables and routing --------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnStats:
    """Counts for a table column without a description; never a value from it.

    Attributes:
        name: The column.
        whole_numbers: Whether it holds whole numbers (otherwise text, or another type).
        distinct: Different values, counted up to ``CODE_MAX_VALUES + 1``; ``None`` if the type
            cannot hold codes or the column was not looked at.
        longest: Length of the longest value of a text column.
    """

    name: str
    whole_numbers: bool = False
    distinct: int | None = None
    longest: int = 0


@dataclass(frozen=True)
class TableStats:
    """What the table advice needs to know about one table."""

    name: str
    n_rows: int
    columns: Sequence[ColumnStats]


def is_coded(column: ColumnStats, n_rows: int) -> bool:
    """Whether the values look like codes, such as 1, 2 and 3 for a status."""
    if not column.distinct or column.distinct > CODE_MAX_VALUES or n_rows <= column.distinct:
        return False
    if column.whole_numbers:
        return column.name.casefold() not in PLAIN_NUMBER_NAMES
    return column.longest <= CODE_MAX_CHARS


def is_cryptic(name: str) -> bool:
    """Whether a column name looks like an abbreviation. Only Latin letters are judged."""
    lowered = name.casefold()
    letters = re.sub(r"[^a-z]", "", lowered)
    if not name.isascii() or not letters or lowered in NORMAL_NAMES:
        return False
    if len(letters) <= SHORT_NAME_LETTERS:
        return True
    parts = re.findall(r"[a-z]{2,}", lowered)
    return any(part in ABBREVIATIONS or not re.search("[aeiouy]", part) for part in parts)


def _name_list(names: Sequence[str]) -> str:
    shown = ", ".join(_show(name, 60) for name in names[:SHOWN_COLUMNS])
    more = len(names) - SHOWN_COLUMNS
    return f"{shown} and {more} more" if more > 0 else shown


def tables_advice(size: ModelSize, tables: Sequence[TableStats]) -> list[str]:
    """Whether the model is big enough for tables, and which columns need a description.

    It names tables and columns only, never a value.
    """
    lines = []
    need = f"table questions need a model of about {TABLE_MIN_BILLIONS:g}B or more"
    if size.size_class is None:
        lines.append(f"{need}; the size of this one is not known")
    elif size.size_class == "tiny" or (
        size.billions is not None and size.billions < TABLE_MIN_BILLIONS
    ):
        lines.append(f"{need}; this one has {size.text}")
    for table in tables:
        name = _show(table.name, 80)
        how = f"describe_table({name!r}, columns={{...}})"
        coded = [c.name for c in table.columns if is_coded(c, table.n_rows)]
        cryptic = [c.name for c in table.columns if c.name not in coded and is_cryptic(c.name)]
        if coded:
            look = "looks like a code" if len(coded) == 1 else "look like codes"
            lines.append(
                f"table {name}: {_name_list(coded)} {look} (whole numbers or text of at most "
                f"{CODE_MAX_CHARS} characters, {CODE_MAX_VALUES} or fewer different values): say "
                f"what each code means with {how}"
            )
        if cryptic:
            one = len(cryptic) == 1
            what = f"the name{'' if one else 's'} {_name_list(cryptic)} {'is' if one else 'are'}"
            lines.append(
                f"table {name}: {what} hard to understand: describe {'it' if one else 'them'} "
                + ("in the same way" if coded else f"with {how}")
            )
    return lines


def routing_advice(
    *, judge_on: bool, parameter_size: str | None, override: SizeClass | None, minimum: float
) -> list[str]:
    """Whether the chat model helps to choose between documents and tables.

    Args:
        judge_on: Whether it does, by the rule that ``ask()`` uses.
        parameter_size: Parameter count as Ollama reports it.
        override: ``llm_size_class`` as set by the user.
        minimum: Billions of parameters a model must have more than.
    """
    if judge_on:
        why = (
            f"llm_size_class is {override!r}"
            if override not in (None, "tiny")
            else f"model {parameter_size}, more than {minimum:g}B"
        )
        return [
            "when the rules are unsure, the chat model chooses between documents and tables "
            f"({why})"
        ]
    why = (
        f"the model has {parameter_size} parameters"
        if parameter_size
        else "the size of the model is not known"
    )
    return [
        f"when the rules are unsure, documents are used as a guess: {why}, and choosing needs "
        f"more than {minimum:g}B. Use a bigger model, or set llm_size_class to small, medium or "
        "large"
    ]


# --- applying ------------------------------------------------------------------------------

# Values that were computed from another setting and only make sense together with it.
_GOES_WITH = {
    "chunk_overlap": ("chunk_size",),
    "child_size": ("chunk_size",),
    "child_overlap": ("chunk_size", "child_size"),
}


def settings_to_apply(
    settings: Mapping[str, int],
    current: Mapping[str, Any],
    user_set: Collection[str],
    ignored: Collection[str] = (),
) -> tuple[dict[str, int], list[str]]:
    """The recommended settings that may be applied, and why the others are left alone.

    Args:
        settings: The recommended values.
        current: The values in use.
        user_set: Settings the user chose; they always win.
        ignored: Settings the chunking method does not use.
    """
    kept: dict[str, str] = {}
    for name in settings:
        if name in user_set:
            kept[name] = "set by you"
        elif name in ignored:
            kept[name] = "not used by this chunking method"

    def too_big(name: str, limit: int) -> bool:
        return name in user_set and int(current[name]) >= limit

    if "chunk_size" in settings and "chunk_size" not in kept:
        size = settings["chunk_size"]
        limits = {"chunk_overlap": size, "min_chunk_chars": size + 1}
        if "child_size" in settings:
            limits["child_size"] = size
        for name, limit in limits.items():
            if too_big(name, limit):
                kept["chunk_size"] = f"your {name} does not fit the recommended value"
    if (
        "child_size" in settings
        and "child_size" not in kept
        and too_big("child_overlap", settings["child_size"])
    ):
        kept["child_size"] = "your child_overlap does not fit the recommended value"
    for name, others in _GOES_WITH.items():
        if name in settings and name not in kept:
            other = next((o for o in others if o in kept), None)
            if other:
                kept[name] = f"goes with {'your' if other in user_set else 'the current'} {other}"
    skipped = [
        f"{name} = {current[name]} ({why}; recommended {settings[name]})"
        for name, why in kept.items()
    ]
    return {name: value for name, value in settings.items() if name not in kept}, skipped


def outdated_by(changes: Collection[str], recommended: Collection[str]) -> list[str]:
    """Applied recommendations that no longer make sense after the user changes ``changes``."""
    return [
        name
        for name, others in _GOES_WITH.items()
        if name in recommended and name not in changes and any(o in changes for o in others)
    ]
