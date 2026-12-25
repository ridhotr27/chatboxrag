"""Rule-based (Layer 1) settings recommendation, and the one table of default numbers.

This module has two jobs that share their numbers:

* the **table** below holds every default and every recommendation constant, so a later
  evaluation can change them in one place (``chunking.py`` and ``config.py`` import their
  fallbacks from here);
* ``recommend_settings`` applies the recommendation formula to plain values. It needs no model
  and imports nothing from the rest of the package except the result types.

The other advice (documents, embedding model, model size, history, tables, routing) comes from
the pure functions at the end. The numbers about the documents are made in ``docstats.py``.
"""

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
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
TOP_K = 12  # slice 18b-2: search correct 20 -> 41 of 58 against top_k 4 (pdfQA, nomic)
TEMPERATURE = 0.0
# 12 chunks of 800 characters + 3 history turns + prompt + answer is about 4,875 tokens (at 3
# characters per token); 6144 leaves a margin of over 10%.
NUM_CTX = 6144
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

# page, and parent_child with whole pages as parents. 3 chunks of 3,600 characters are about
# 3,600 tokens, 1,200 per chunk: below the 2,048 of nomic-embed-text.
PAGE_CHUNK_SIZE = 3600  # a longer page is split
PAGE_TOP_K = 3

# --- the recommendation formula ------------------------------------------------------------
FACTUAL_TOKENS = 200  # chunk size for factual questions, in tokens
ANALYTICAL_TOKENS = 800  # chunk size for analytical questions, in tokens
EMBEDDING_FRACTION = 0.8  # share of the embedding model's context one chunk may use
UNKNOWN_EMBEDDING_TOKENS = 512  # assumed when the embedding context is not known
PROMPT_OVERHEAD = 150  # tokens kept for the prompt's own text
SIZE_CAP_TOKENS: Mapping[str, int] = {"tiny": 1200, "small": 2000, "medium": 3000, "large": 4000}
MIN_TOP_K = 2
MAX_TOP_K = 12  # slice 18b-2: more chunks helped a 7B model (was 4)
OVERLAP_FRACTION = 0.10
MIN_OVERLAP_TOKENS = 128  # below this chunk size no overlap is recommended
CHARS_PER_TOKEN_EN = 4  # used to turn the recommended tokens into characters
CHARS_PER_TOKEN_OTHER = 3
BUDGET_CHARS_PER_TOKEN = 3  # cautious estimate for the context budget check
SCANNED_PAGE_WARNING = 0.2  # warn when more pages than this share have no text

# --- language of the documents -------------------------------------------------------------
MIN_ENGLISH_STOPWORD_SHARE = 0.12  # share of common English words in English prose
MIN_INDONESIAN_STOPWORD_SHARE = 0.12  # the same for Indonesian
MIN_LANGUAGE_WORDS = 50  # a page with fewer words is not judged
MAIN_LANGUAGE_SHARE = 0.8  # above this share of the pages it is the language, else "mixed"

# --- statistics of the documents and the dry run of the chunking methods (unverified) ------
STATS_MAX_PAGES = 1_000  # with more pages or characters, evenly spread pages are used
STATS_MAX_CHARS = 5_000_000
JUDGED_PAGE_CHARS = 200  # shorter pages (such as titles) say nothing about paragraphs
RELIABLE_PAGE_SHARE = 0.8  # share of pages with blank lines that makes paragraphs reliable
HEADING_CHARS = 80  # a paragraph below this length is probably a heading
LONG_PARAGRAPH_SHARE = 0.2  # "many long paragraphs": this share is longer than chunk_size
SHORT_PARAGRAPH_CHARS = 400  # "mostly short": the median is at most this
DRY_RUN_GROUP = (2, 1)  # group_size and overlap_paragraphs of paragraph_group
DRY_RUN_MIN_TOKENS = 100  # a sensible chunk has at least this many tokens
DRY_RUN_MAX_TOKENS = 1_000  # ... and at most this many, or what the embedding model reads well
PAGES_FIT_SHARE = 0.8  # page chunks are an option when this share of the pages fits
LONG_PAGE_SHARE = 0.1  # advise a longer context when more pages than this are too long

# --- embedding model (unverified) ----------------------------------------------------------
SMALL_EMBEDDER_GB = 8  # with less memory only the smallest model is named
BIG_EMBEDDER_GB = 32  # from here on (or on a GPU) the big model may be named


@dataclass(frozen=True)
class EmbedderChoice:
    """An embedding model that may be named: multilingual, with a long context."""

    name: str
    max_tokens: int


# In order of preference.
EMBEDDER = EmbedderChoice("bge-m3", 8192)
SMALL_EMBEDDER = EmbedderChoice("qwen3-embedding:0.6b", 32768)
BIG_EMBEDDER = EmbedderChoice("qwen3-embedding:4b", 32768)

# --- embedding test: recommend(test_embeddings=True) ---------------------------------------
EMBED_TEST_SAMPLE = 30  # passages a question is written for
MIN_EMBED_TEST_SAMPLE = 5
MAX_EMBED_TEST_SAMPLE = 200
EMBED_TEST_DISTRACTORS = 500  # other chunks searched with them, same documents first
EMBED_TEST_MIN_CHARS = 400  # shorter chunks get no question
EMBED_TEST_SEED = 7
EMBED_TEST_CANDIDATES = 3  # installed models tested besides the one in use
QUESTION_MAX_TOKENS = 60
QUESTION_MAX_WORDS = 40
COPIED_RUN_WORDS = 6  # this many words in a row from the passage: copied
COPIED_SHARE = 0.9  # or this share of its content words ...
COPIED_MIN_WORDS = 8  # ... when it has at least this many (short questions reuse terms)
MIN_TEST_QUESTIONS = 10  # fewer usable questions: no ranking
# The test exaggerates differences: a gap up to this share of the questions is "close".
CLOSE_SHARE = 0.10
MIN_CLOSE_QUESTIONS = 2  # ... and never fewer than this many
# For the time estimate only (measured once on an RX 6700 XT; a CPU is several times slower).
QUESTION_SECONDS = 0.6  # measured: 0.6 s per question with qwen2.5:7b
EMBED_SECONDS_PER_CHUNK: Mapping[str, float] = {
    "nomic-embed-text": 0.015,
    "bge-m3": 0.046,
    "qwen3-embedding:0.6b": 0.054,
    "qwen3-embedding:4b": 0.15,
}
UNKNOWN_EMBED_SECONDS = 0.05
MODEL_LOAD_SECONDS = 5.0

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
# The keys come from ``method_key``.
PAGE_PARENTS = "parent_child with page parents"
METHOD_DEFAULTS: dict[str, dict[str, int]] = {
    "parent_child": {"chunk_size": PARENT_CHUNK_SIZE, "top_k": PARENT_TOP_K},
    "page": {"chunk_size": PAGE_CHUNK_SIZE, "top_k": PAGE_TOP_K},
    PAGE_PARENTS: {"chunk_size": PAGE_CHUNK_SIZE, "top_k": PAGE_TOP_K},
}

# ======================================================================================

QUERY_STYLES = ("factual", "analytical")
# Methods that use ``chunk_overlap`` (the others would ignore and warn about it).
OVERLAP_METHODS = ("recursive", "page")

_STOPWORDS = frozenset(
    {
        *("the", "of", "and", "to", "in", "is", "that", "it", "for", "was", "on", "are"),
        *("as", "with", "be", "this", "by", "from", "or", "an", "at", "which", "not"),
        *("have", "has", "but", "we", "can", "their", "these", "they", "also", "its"),
        *("been", "were", "more", "such"),
    }
)


_INDONESIAN_STOPWORDS = frozenset(
    {
        *("ada", "adalah", "agar", "akan", "anda", "antara", "apa", "atau", "bagi", "bahwa"),
        *("banyak", "bisa", "dalam", "dan", "dapat", "dari", "dengan", "di", "dia", "harus"),
        *("hanya", "ini", "itu", "jika", "juga", "kami", "karena", "ke", "kepada", "kita"),
        *("lebih", "maka", "mereka", "namun", "oleh", "pada", "para", "saat", "saja", "saya"),
        *("sebagai", "sebuah", "secara", "sehingga", "semua", "seperti", "serta", "setiap"),
        *("sudah", "telah", "tentang", "tersebut", "tidak", "untuk", "yang"),
    }
)
LANGUAGES = {"en": "English", "id": "Indonesian", "other": "other"}


def method_key(chunking: object, parent_chunking: str | None) -> str:
    """The key of a chunking method in ``METHOD_DEFAULTS``; ``None`` is the default method."""
    if chunking is None:
        return "recursive"
    if not isinstance(chunking, str):
        return "a Chunker object"
    if chunking == "parent_child" and parent_chunking == "page":
        return PAGE_PARENTS
    return chunking


def page_language(text: str) -> str | None:
    """Guess ``"en"``, ``"id"`` or ``"other"`` from the share of common words.

    ``None`` when there are too few words to judge.
    """
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if len(words) < MIN_LANGUAGE_WORDS:
        return None
    english = sum(word in _STOPWORDS for word in words) / len(words)
    indonesian = sum(word in _INDONESIAN_STOPWORDS for word in words) / len(words)
    if indonesian >= MIN_INDONESIAN_STOPWORD_SHARE and indonesian > english:
        return "id"
    return "en" if english >= MIN_ENGLISH_STOPWORD_SHARE else "other"


def recommend_settings(
    *,
    query_style: str,
    size_class: SizeClass,
    num_ctx: int,
    max_tokens: int,
    embedding_max_tokens: int | None,
    language: str = "en",
    method: str = "recursive",
    page_parents: bool = False,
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
        language: ``"en"`` or anything else (``"mixed"`` too).
        method: The chunking method in use; decides which settings are returned.
        page_parents: Whether ``parent_child`` uses whole pages as parents.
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

    per_token = CHARS_PER_TOKEN_EN if language == "en" else CHARS_PER_TOKEN_OTHER
    whole_pages = method == "page" or (method == "parent_child" and page_parents)
    if whole_pages:  # the kind of question does not change the size of a page
        chunk = PAGE_CHUNK_SIZE // per_token
        reasons.append(f"whole pages: up to {PAGE_CHUNK_SIZE} characters per chunk")
    else:
        chunk = FACTUAL_TOKENS if query_style == "factual" else ANALYTICAL_TOKENS
        reasons.append(f"{query_style} questions: about {chunk} tokens per chunk")

    embedding = embedding_max_tokens or UNKNOWN_EMBEDDING_TOKENS
    limit = int(embedding * EMBEDDING_FRACTION)
    # Page parents are not embedded, only their children are.
    if chunk > limit and not (whole_pages and method == "parent_child"):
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
    # Only recursive chunks were tested with more than 4 (parents and pages keep their defaults).
    most = PAGE_TOP_K if whole_pages else PARENT_TOP_K if method == "parent_child" else MAX_TOP_K
    top_k = min(max(budget // chunk, MIN_TOP_K), most)
    reasons.append(f"top_k {top_k}: budget // chunk, kept between {MIN_TOP_K} and {most}")
    overlap = 0 if chunk < MIN_OVERLAP_TOKENS else round(chunk * OVERLAP_FRACTION)

    chunk_size = chunk * per_token
    reasons.append(f"{per_token} characters per token for this language: chunk_size {chunk_size}")

    settings: dict[str, int] = {"chunk_size": chunk_size, "top_k": top_k}
    if method == "parent_child":
        child = max(1, min(CHILD_SIZE, chunk_size // 2, limit * per_token))
        settings["child_size"] = child
        settings["child_overlap"] = min(CHILD_OVERLAP, child // 10)
        reasons.append("parent_child: chunk_size is the parent; children are searched")
    elif whole_pages:  # used only where a long page is split
        settings["chunk_overlap"] = min(MAX_DEFAULT_OVERLAP, chunk_size // 10)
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
    warnings.append(
        "min_score is not recommended yet (no universal value); use search() to see scores"
    )
    return Recommendation(settings, reasons, warnings, dict(current or {}))


# --- documents -----------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodScore:
    """The dry run of one chunking method: numbers only.

    Attributes:
        method: Name of the method.
        sizes: Its sizes, for display, such as ``"800/300"``.
        chunks: Pieces that would be embedded.
        parents: Parents of ``parent_child``.
        in_range: Share of the pieces the model reads that have a sensible size.
        range_tokens: That range.
        uncut: Share of paragraphs inside one piece; ``None`` when paragraphs are not reliable.
    """

    method: str
    sizes: str
    chunks: int
    in_range: float
    range_tokens: tuple[int, int]
    parents: int | None = None
    uncut: float | None = None


@dataclass(frozen=True)
class DocumentStats:
    """Numbers about the stored pages. It holds no text and no file names.

    Attributes:
        documents: Stored documents.
        pages: Pages with text.
        empty_pages: Pages without text.
        looked_at: Pages the numbers below come from; fewer than ``pages`` for a sample.
        page_median: Median page length in characters.
        page_p90: 90% of the pages are at most this long.
        judged_pages: Pages long enough to look for paragraphs.
        blank_share: Share of the judged pages with blank lines between paragraphs.
        paragraph_median: Median paragraph length.
        paragraph_p90: 90% of the paragraphs are at most this long.
        heading_share: Share of very short paragraphs.
        long_share: Share of paragraphs longer than ``long_limit``.
        long_limit: The ``chunk_size`` that ``long_share`` was counted with.
        sentence_median: Median sentence length.
        languages: Pages per language (``en``, ``id``, ``other``), without the unjudged ones.
        pages_fit: Share of the pages that the embedding model reads well; ``None`` if its
            limit is not known.
        pages_too_long: Share of the pages above its real limit; ``None`` if not known.
        scores: The dry run.
    """

    documents: int = 0
    pages: int = 0
    empty_pages: int = 0
    looked_at: int = 0
    page_median: int = 0
    page_p90: int = 0
    judged_pages: int = 0
    blank_share: float = 0.0
    paragraph_median: int = 0
    paragraph_p90: int = 0
    heading_share: float = 0.0
    long_share: float = 0.0
    long_limit: int = CHUNK_SIZE
    sentence_median: int = 0
    languages: Mapping[str, int] = field(default_factory=dict)
    pages_fit: float | None = None
    pages_too_long: float | None = None
    scores: Sequence[MethodScore] = ()

    @property
    def reliable(self) -> bool:
        """Whether the paragraph borders come from blank lines on enough pages."""
        return self.judged_pages > 0 and self.blank_share >= RELIABLE_PAGE_SHARE

    @property
    def language(self) -> str:
        """``"en"``, ``"id"``, ``"other"`` or ``"mixed"``; English if nothing could be judged."""
        total = sum(self.languages.values())
        if not total:
            return "en"
        name, count = max(self.languages.items(), key=lambda item: item[1])
        return name if count / total > MAIN_LANGUAGE_SHARE else "mixed"

    @property
    def empty_share(self) -> float:
        """Share of all pages that have no text."""
        total = self.pages + self.empty_pages
        return self.empty_pages / total if total else 0.0


def _language_shares(stats: DocumentStats) -> str:
    total = sum(stats.languages.values())
    return ", ".join(
        f"{label} {stats.languages.get(name, 0) / total:.0%}" for name, label in LANGUAGES.items()
    )


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def documents_advice(
    stats: DocumentStats,
    *,
    method: str,
    top_k: int,
    num_ctx: int,
    max_tokens: int,
    embedding_max_tokens: int | None,
) -> list[str]:
    """What the documents look like, the dry run, and which chunking method to test.

    Args:
        stats: The numbers.
        method: The chunking method in use.
        top_k: Chunks given to the model.
        num_ctx: Context window.
        max_tokens: Maximum answer length.
        embedding_max_tokens: Context of the embedding model; ``None`` if unknown.
    """
    if not stats.pages:
        return []
    lines = [
        f"{_count(stats.pages, 'page')} with text in {_count(stats.documents, 'document')}, "
        f"{stats.empty_pages} without text; page length: median {stats.page_median}, 90% up to "
        f"{stats.page_p90} characters"
    ]
    if stats.looked_at < stats.pages:
        lines.append(
            f"the numbers below come from {_count(stats.looked_at, 'page')}, spread evenly over "
            "all documents"
        )
    if stats.languages:
        mixed = " (mixed)" if stats.language == "mixed" else ""
        lines.append(f"language: {_language_shares(stats)}{mixed}")
    else:
        lines.append("language: not judged, the pages have too few words")

    if not stats.judged_pages:
        lines.append("paragraphs: not judged, the pages are too short")
    else:
        found = f"paragraphs: blank lines on {stats.blank_share:.0%} of the pages, so the borders "
        lines.append(
            found + "are reliable"
            if stats.reliable
            else found + f"are {'partly ' if stats.blank_share else ''}guesses from line lengths "
            f"(reliable from {RELIABLE_PAGE_SHARE:.0%})"
        )
        guessed = "" if stats.reliable else " (guessed)"
        lines.append(
            f"paragraph length{guessed}: median {stats.paragraph_median}, 90% up to "
            f"{stats.paragraph_p90} characters; {stats.heading_share:.0%} under {HEADING_CHARS} "
            f"(headings), {stats.long_share:.0%} over chunk_size {stats.long_limit}; sentences: "
            f"median {stats.sentence_median}"
        )
    lines += [_score_line(score, about=stats.looked_at < stats.pages) for score in stats.scores]
    if not stats.reliable:
        lines.append(
            "paragraph and paragraph_group are not scored, and uncut paragraphs are not counted: "
            "the paragraph borders are not reliable"
        )
    lines.append(
        _method_advice(
            stats, method, top_k, num_ctx - PROMPT_OVERHEAD - max_tokens, embedding_max_tokens
        )
    )
    if stats.pages_fit is not None and stats.pages_fit >= PAGES_FIT_SHARE:
        lines.append(
            f'{stats.pages_fit:.0%} of the pages fit the embedding model: chunking="page", or '
            '"parent_child" with parent_chunking="page", are options to test'
        )
    lines.append("confirm with compare() on a few of your own questions")
    return lines


def _score_line(score: MethodScore, about: bool) -> str:
    counted = "about " if about else ""
    if score.parents is None:
        counted += _count(score.chunks, "chunk")
    else:
        children = "1 child" if score.chunks == 1 else f"{score.chunks} children"
        counted += f"{children} in {_count(score.parents, 'parent')}"
    low, high = score.range_tokens
    line = (
        f"dry run, {score.method} ({score.sizes}): {counted}, {score.in_range:.0%} of {low} to "
        f"{high} tokens"
    )
    return line if score.uncut is None else f"{line}, {score.uncut:.0%} of paragraphs uncut"


def _method_advice(
    stats: DocumentStats, method: str, top_k: int, usable: int, embedding_max_tokens: int | None
) -> str:
    """The chunking method that fits the paragraphs. Advice only; it is never applied."""
    shown = _show(method, 60)
    if not stats.reliable:
        why = "it does not depend on paragraph borders"
        if method == "recursive":
            return f"keep recursive: {why}"
        if method in ("paragraph", "paragraph_group"):
            return f"recursive is safer than {method} here: {why}"
        return f"keep {shown}, or use recursive: {why}"
    if stats.long_share >= LONG_PARAGRAPH_SHARE:
        embedding = embedding_max_tokens or UNKNOWN_EMBEDDING_TOKENS
        room = min(int(embedding * EMBEDDING_FRACTION), usable // max(top_k, 1))
        size = min(math.ceil(stats.paragraph_p90 / 100) * 100, room * BUDGET_CHARS_PER_TOKEN)
        size = size // 100 * 100
        larger = f", or a larger chunk_size such as {size}" if size > stats.long_limit else ""
        verb = "keep" if method == "paragraph" else "try"
        return (
            f"many long paragraphs ({stats.long_share:.0%} over {stats.long_limit} characters): "
            f'{verb} chunking="paragraph"{larger}'
        )
    if stats.paragraph_median <= SHORT_PARAGRAPH_CHARS:
        group, overlap = DRY_RUN_GROUP
        return (
            f"mostly short paragraphs (median {stats.paragraph_median} characters): try "
            f'chunking="paragraph_group", group_size={group}, overlap_paragraphs={overlap}'
        )
    return f"no method stands out for these paragraphs: keep {shown}"


# --- embedding model -----------------------------------------------------------------------


def embedding_advice(
    model: str | None,
    *,
    multilingual: bool,
    max_tokens: int | None,
    embedded_chars: int | None,
    stats: DocumentStats,
    installed: Collection[str] | None,
    ram_bytes: int | None,
    gpu: float | None = None,
) -> list[str]:
    """Whether the embedding model suits the documents and the computer. Never applied.

    Args:
        model: Name in Ollama; ``None`` for a ready-made object, which gets no advice.
        multilingual: Whether the model is known to read many languages.
        max_tokens: Its real input limit; ``None`` if unknown.
        embedded_chars: Longest text the chunking in use sends to it; ``None`` if unknown.
        stats: Numbers about the documents.
        installed: Names of the installed models; ``None`` if Ollama did not say.
        ram_bytes: Memory of the computer that runs Ollama; ``None`` if unknown.
        gpu: Share of the loaded chat model that is in GPU memory; ``None`` if unknown.
    """
    if model is None:
        return []
    name = model.casefold().removesuffix(":latest")
    label = f"ollama:{_show(model, 80)}"
    have = None if installed is None else {m.casefold().removesuffix(":latest") for m in installed}
    low, big = _computer_size(ram_bytes, gpu)

    def show(choice: EmbedderChoice) -> str:
        if have is None:
            state = "Ollama could not be asked whether it is installed"
        elif choice.name in have:
            state = "installed"
        else:
            state = f"not installed: ollama pull {choice.name}"
        return f"ollama:{choice.name} ({state})"

    def pick() -> EmbedderChoice | None:
        """The first installed choice with a longer input, else the first one."""
        choices = _embedder_choices(low, big)
        fits = [c for c in choices if c.name != name and c.max_tokens > (max_tokens or 0)]
        return next((c for c in fits if have and c.name in have), fits[0] if fits else None)

    after = "reindex() is needed after changing it"
    language = stats.language
    if not stats.languages:
        text = ""
    elif language == "mixed":
        text = f"the text is mixed ({_language_shares(stats)})"
    else:
        share = stats.languages[language] / sum(stats.languages.values())
        known = "not English or Indonesian" if language == "other" else LANGUAGES[language]
        text = f"the text is {share:.0%} {known}"
    tokens = None
    if embedded_chars is not None:
        tokens = math.ceil(embedded_chars / BUDGET_CHARS_PER_TOKEN)
    problems = []
    if language != "en" and not multilingual:
        problems.append(f"{text} and {label} is not known to be multilingual")
    if tokens is not None and max_tokens is not None and tokens > max_tokens:
        problems.append(f"chunks of up to {tokens} tokens may not fit {label} (limit {max_tokens})")

    lines = []
    chosen = None
    if problems:
        chosen = pick()
        use = f"use {show(chosen)}; {after}" if chosen else "use a smaller chunk_size"
        lines.append(f"{'; '.join(problems)}: {use}")
    else:
        facts = [text] if text else []
        if tokens is not None:
            facts.append(f"chunks have up to {tokens} tokens")
        facts.append(f"its limit is {max_tokens}" if max_tokens else "its limit is not known")
        lines.append(f"{label} fits: {', '.join(facts)}")
        if (stats.pages_too_long or 0) > LONG_PAGE_SHARE and (longer := pick()):
            chosen = longer
            lines.append(
                f"{stats.pages_too_long:.0%} of the pages are longer than its limit, which matters "
                f"only for whole pages as chunks: then use {show(longer)}; {after}"
            )
    bigger = name.startswith("qwen3-embedding") and name != SMALL_EMBEDDER.name
    if big and chosen is not BIG_EMBEDDER and not bigger:
        lines.append(
            f"this computer may also run {show(BIG_EMBEDDER)}: it found more than "
            f"nomic-embed-text in one test, but indexing was about 10 times slower; {after}"
        )
    return lines


def _computer_size(ram_bytes: int | None, gpu: float | None) -> tuple[bool, bool]:
    """Whether the computer is small (smallest model only), and whether it may run the big one."""
    memory = None if ram_bytes is None else ram_bytes / BYTES_PER_GB
    low = memory is not None and memory < SMALL_EMBEDDER_GB
    on_gpu = gpu is not None and gpu > GPU_MOSTLY
    big = not low and (on_gpu or (memory is not None and memory >= BIG_EMBEDDER_GB))
    return low, big


def _embedder_choices(low: bool, big: bool) -> list[EmbedderChoice]:
    """The embedding models that may be named, in order of preference."""
    choices = [SMALL_EMBEDDER] if low else [EMBEDDER, SMALL_EMBEDDER]
    return choices + ([BIG_EMBEDDER] if big else [])


def embed_test_candidates(
    current: str | None,
    installed: Collection[str],
    *,
    ram_bytes: int | None,
    gpu: float | None = None,
) -> list[str]:
    """The installed models the embedding test tries besides ``current``, best guess first.

    The same models and order as ``embedding_advice``, at most ``EMBED_TEST_CANDIDATES``.
    """
    have = {m.casefold().removesuffix(":latest") for m in installed}
    now = None if current is None else current.casefold().removesuffix(":latest")
    names = [c.name for c in _embedder_choices(*_computer_size(ram_bytes, gpu))]
    return [n for n in names if n in have and n != now][:EMBED_TEST_CANDIDATES]


def embed_test_seconds(models: Sequence[str | None], chunks: int, questions: int) -> float:
    """A rough time for the embedding test: writing questions, then each model's index."""
    seconds = questions * QUESTION_SECONDS
    for model in models:
        name = None if model is None else model.casefold().removesuffix(":latest")
        per_chunk = EMBED_SECONDS_PER_CHUNK.get(name or "", UNKNOWN_EMBED_SECONDS)
        seconds += MODEL_LOAD_SECONDS + per_chunk * (chunks + questions)
    return seconds


def close_margin(questions: int) -> int:
    """The largest gap, in questions, that the embedding test reports as close."""
    return max(MIN_CLOSE_QUESTIONS, round(CLOSE_SHARE * questions))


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


def outdated_by(
    changes: Collection[str], recommended: Collection[str], *, new_method: bool = False
) -> list[str]:
    """Applied recommendations that no longer make sense after the user changes ``changes``.

    With ``new_method`` the chunking method changes too: the applied sizes were made for the
    old one, so they all go back to automatic.
    """
    sizes = ("chunk_size", "top_k", *_GOES_WITH) if new_method else ()
    return [
        name
        for name in dict.fromkeys((*sizes, *_GOES_WITH))
        if name in recommended
        and name not in changes
        and (name in sizes or any(other in changes for other in _GOES_WITH[name]))
    ]
