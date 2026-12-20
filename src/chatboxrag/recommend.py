"""Rule-based (Layer 1) settings recommendation, and the one table of default numbers.

This module has two jobs that share their numbers:

* the **table** below holds every default and every recommendation constant, so a later
  evaluation can change them in one place (``chunking.py`` and ``config.py`` import their
  fallbacks from here);
* ``recommend_settings`` applies the formula of SPEC §7 to plain values. It needs no model
  and imports nothing from the rest of the package except the result types.
"""

import re
from collections.abc import Mapping

from chatboxrag.errors import ConfigError
from chatboxrag.types import Recommendation, SizeClass

# ======================================================================================
# THE TABLE: every default and recommended number. Change them here and nowhere else.
# ======================================================================================

# --- fallbacks: what you get when a setting is not set (SPEC §6) -------------------------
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

# --- the formula of SPEC §7 ------------------------------------------------------------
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
    """Apply the Layer 1 formula (SPEC §7) to plain values.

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
