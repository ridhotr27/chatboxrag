"""Numbers about the stored pages, and a dry run of the chunking methods.

Everything here is computed from the cleaned page text with the built-in chunkers; no model is
used. The results hold counts and lengths only, never text or file names. The thresholds are in
``recommend.py``, which also turns the numbers into advice.
"""

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

from chatboxrag.chunking import (
    has_blank_lines,
    make_chunker,
    page_borders,
    paragraph_spans,
    sentence_spans,
)
from chatboxrag.config import RAGConfig, chunk_settings
from chatboxrag.errors import ConfigError
from chatboxrag.loaders import LoadedPDF, Page
from chatboxrag.recommend import (
    BUDGET_CHARS_PER_TOKEN,
    CHARS_PER_TOKEN_EN,
    CHARS_PER_TOKEN_OTHER,
    CHUNK_SIZE,
    DRY_RUN_GROUP,
    DRY_RUN_MAX_TOKENS,
    DRY_RUN_MIN_TOKENS,
    EMBEDDING_FRACTION,
    HEADING_CHARS,
    JUDGED_PAGE_CHARS,
    STATS_MAX_CHARS,
    STATS_MAX_PAGES,
    DocumentStats,
    MethodScore,
    page_language,
)

_PARAGRAPH_METHODS = ("paragraph", "paragraph_group")
_DRY_RUN: tuple[tuple[str, dict[str, Any]], ...] = (
    ("recursive", {}),
    ("paragraph", {}),
    (
        "paragraph_group",
        dict(zip(("group_size", "overlap_paragraphs"), DRY_RUN_GROUP, strict=True)),
    ),
    ("page", {}),
    ("parent_child", {}),
)


def document_stats(
    documents: Sequence[LoadedPDF],
    *,
    embedding_max_tokens: int | None = None,
    chunk_size: int | None = None,
) -> DocumentStats:
    """Count what the advice on chunking and embeddings needs.

    Args:
        documents: The stored documents.
        embedding_max_tokens: Context of the embedding model; ``None`` if unknown.
        chunk_size: The user's own ``chunk_size``; ``None`` uses the default of each method.
    """
    everything = [page for document in documents for page in document.pages]
    empty = sum(document.page_count - len(document.pages) for document in documents)
    if not everything:
        return DocumentStats(documents=len(documents), empty_pages=empty)
    pages = _sample(everything)
    lengths = [len(page.text) for page in everything]

    judged = [page for page in pages if len(page.text) >= JUDGED_PAGE_CHARS]
    paragraphs = [(page.text, span) for page in judged for span in paragraph_spans(page.text)]
    sizes = [end - start for _, (start, end) in paragraphs]
    sentences = [
        end - start for text, span in paragraphs for start, end in sentence_spans(text, span)
    ]
    limit = chunk_size or CHUNK_SIZE
    languages = Counter(found for page in pages if (found := page_language(page.text)))

    fit = too_long = None
    if embedding_max_tokens is not None:
        longest = embedding_max_tokens * BUDGET_CHARS_PER_TOKEN
        fit = _share(length <= longest * EMBEDDING_FRACTION for length in lengths)
        too_long = _share(length > longest for length in lengths)
    stats = DocumentStats(
        documents=len(documents),
        pages=len(everything),
        empty_pages=empty,
        looked_at=len(pages),
        page_median=_median(lengths),
        page_p90=_p90(lengths),
        judged_pages=len(judged),
        blank_share=_share(has_blank_lines(page.text) for page in judged),
        paragraph_median=_median(sizes),
        paragraph_p90=_p90(sizes),
        heading_share=_share(size < HEADING_CHARS for size in sizes),
        long_share=_share(size > limit for size in sizes),
        long_limit=limit,
        sentence_median=_median(sentences),
        languages=dict(languages),
        pages_fit=fit,
        pages_too_long=too_long,
    )
    scores = _dry_run(pages, stats, embedding_max_tokens, chunk_size)
    return DocumentStats(**{**vars(stats), "scores": scores})


def _sample(pages: list[Page]) -> list[Page]:
    """All pages, or evenly spread ones when there are very many."""
    total = sum(len(page.text) for page in pages)
    keep = min(len(pages), STATS_MAX_PAGES)
    if total > STATS_MAX_CHARS:
        keep = min(keep, max(1, len(pages) * STATS_MAX_CHARS // total))
    return [pages[index * len(pages) // keep] for index in range(keep)]


def _dry_run(
    pages: Sequence[Page], stats: DocumentStats, embedding: int | None, chunk_size: int | None
) -> tuple[MethodScore, ...]:
    """Cut the pages with every method and score the pieces."""
    per_token = CHARS_PER_TOKEN_EN if stats.language == "en" else CHARS_PER_TOKEN_OTHER
    scores = []
    for method, extra in _DRY_RUN:
        if method in _PARAGRAPH_METHODS and not stats.reliable:
            continue
        try:
            settings = chunk_settings(RAGConfig(chunking=method, chunk_size=chunk_size, **extra))
            chunker = make_chunker(method, settings)
        except ConfigError:  # the user's chunk_size is too small for this method
            continue
        most = DRY_RUN_MAX_TOKENS
        sizes = str(settings.chunk_size)
        if method == "parent_child":  # the parents are not embedded
            sizes += f"/{settings.child_size}"
        elif embedding is not None:
            most = min(most, int(embedding * EMBEDDING_FRACTION))
        if method == "paragraph_group":
            sizes += f", {settings.group_size}/{settings.overlap_paragraphs}"
        least = min(DRY_RUN_MIN_TOKENS, most)

        pieces = embedded = sensible = paragraphs = uncut = 0
        for page in pages:
            blocks, spans, count = page_borders(chunker, page)
            embedded += count
            pieces += len(spans)
            sensible += sum(
                least * per_token <= end - start <= most * per_token for start, end in spans
            )
            paragraphs += len(blocks)
            uncut += _inside(blocks, spans)
        scale = stats.pages / len(pages)
        scores.append(
            MethodScore(
                method=method,
                sizes=sizes,
                chunks=round(embedded * scale),
                parents=round(pieces * scale) if method == "parent_child" else None,
                in_range=sensible / pieces if pieces else 0.0,
                range_tokens=(least, most),
                uncut=uncut / paragraphs if stats.reliable and paragraphs else None,
            )
        )
    return tuple(scores)


def _inside(blocks: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]]) -> int:
    """How many blocks lie completely inside one span. Both are in reading order."""
    count = first = 0
    for start, end in blocks:
        while first < len(spans) and spans[first][1] < end:
            first += 1
        # Ends never decrease, so the first span that reaches the end starts earliest.
        count += first < len(spans) and spans[first][0] <= start
    return count


def _share(flags: Any) -> float:
    values = list(flags)
    return sum(values) / len(values) if values else 0.0


def _median(values: Sequence[int]) -> int:
    return round(statistics.median(values)) if values else 0


def _p90(values: Sequence[int]) -> int:
    """The smallest value that at least 90% of the values do not exceed."""
    return sorted(values)[math.ceil(0.9 * len(values)) - 1] if values else 0
