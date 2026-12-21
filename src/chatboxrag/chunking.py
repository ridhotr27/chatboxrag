"""Pluggable text splitting with chunk metadata and deterministic IDs.

A chunker turns the cleaned pages of one PDF into ``TextChunk`` objects; ``chunk_pdf``
then gives them IDs and file metadata. Built-in methods live in ``CHUNKERS`` and more
can be added with ``register_chunker``. Every built-in method keeps each chunk at or
below ``chunk_size`` characters.

``parent_child`` returns children: small pieces that are embedded and searched, each
carrying the larger parent text that is given to the model.
"""

import bisect
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

from langchain_text_splitters import RecursiveCharacterTextSplitter

from chatboxrag.errors import ConfigError, did_you_mean
from chatboxrag.loaders import LoadedPDF, Page

# The fallbacks live in the table in recommend.py; the names are kept here.
from chatboxrag.recommend import (  # noqa: F401  (re-exported for config.py and tests)
    CHILD_OVERLAP,
    CHILD_SIZE,
    CHUNK_SIZE,
    GROUP_SIZE,
    MAX_DEFAULT_OVERLAP,
    METHOD_DEFAULTS,
    MIN_CHUNK_CHARS,
    OVERLAP_PARAGRAPHS,
    OVERLAP_SENTENCES,
    PARENT_CHUNKING,
)

CHUNKING = "recursive"
JOIN_PAGES = False

PARENT_METHODS = ("recursive", "paragraph", "page")

# Every chunking setting of RAGConfig, in a fixed order.
CHUNK_SETTING_NAMES = (
    "chunk_size",
    "chunk_overlap",
    "join_pages",
    "min_chunk_chars",
    "group_size",
    "overlap_paragraphs",
    "overlap_sentences",
    "child_size",
    "child_overlap",
    "parent_chunking",
)

# Layout fallback for paragraph detection.
_LINE_PERCENTILE = 0.75
_SHORT_LINE_RATIO = 0.7
_END_PUNCTUATION = ".!?:"
_OPENERS = "\"'“‘«([{"
_BLANK_LINE = re.compile(r"\n[ \t]*\n\s*")
_SENTENCE_END = re.compile(r"[.!?]\s+")


def default_overlap(chunk_size: int) -> int:
    """Overlap used when only ``chunk_size`` is set: about 10%, at most 80."""
    return min(MAX_DEFAULT_OVERLAP, chunk_size // 10)


def default_min_chunk_chars(chunk_size: int) -> int:
    """``min_chunk_chars`` used when it is not set; never above ``chunk_size``."""
    return min(MIN_CHUNK_CHARS, chunk_size)


def default_child_size(chunk_size: int) -> int:
    """``child_size`` used when it is not set: ``CHILD_SIZE``, or less to stay below the parent."""
    return max(1, min(CHILD_SIZE, chunk_size // 2))


def default_child_overlap(child_size: int) -> int:
    """``child_overlap`` used when it is not set: about 10%, at most 40."""
    return min(CHILD_OVERLAP, child_size // 10)


@dataclass(frozen=True)
class ChunkSettings:
    """Settings handed to a chunker class by ``from_settings``.

    Attributes:
        chunk_size: Maximum chunk length in characters (a hard limit).
        chunk_overlap: Characters shared by neighbouring chunks (``recursive``, and ``page``
            when a page is split).
        join_pages: Join the pages before splitting, so chunks may span pages.
        min_chunk_chars: Shorter paragraphs are joined to a neighbour.
        group_size: Paragraphs per chunk (``paragraph_group``).
        overlap_paragraphs: Paragraphs repeated in the next group.
        overlap_sentences: Sentences repeated when a long paragraph is split.
        child_size: Maximum child length (``parent_child``).
        child_overlap: Characters shared by neighbouring children (``parent_child``).
        parent_chunking: How ``parent_child`` builds parents: ``"recursive"``,
            ``"paragraph"`` or ``"page"``.
    """

    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = MAX_DEFAULT_OVERLAP
    join_pages: bool = JOIN_PAGES
    min_chunk_chars: int = MIN_CHUNK_CHARS
    group_size: int = GROUP_SIZE
    overlap_paragraphs: int = OVERLAP_PARAGRAPHS
    overlap_sentences: int = OVERLAP_SENTENCES
    child_size: int = CHILD_SIZE
    child_overlap: int = min(CHILD_OVERLAP, CHILD_SIZE // 10)
    parent_chunking: str = PARENT_CHUNKING

    def __post_init__(self) -> None:
        """Reject values that can never work.

        Raises:
            ConfigError: A setting is out of range or has the wrong type.
        """
        for name in (
            "chunk_size",
            "chunk_overlap",
            "min_chunk_chars",
            "group_size",
            "overlap_paragraphs",
            "overlap_sentences",
            "child_size",
            "child_overlap",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{name} must be a whole number, got {value!r}.")
        if not isinstance(self.join_pages, bool):
            raise ConfigError(f"join_pages must be True or False, got {self.join_pages!r}.")
        size = self.chunk_size
        if size <= 0:
            raise ConfigError(f"chunk_size must be positive, got {size}.")
        if not 0 <= self.chunk_overlap < size:
            raise ConfigError(
                f"chunk_overlap must be at least 0 and smaller than chunk_size ({size}), "
                f"got {self.chunk_overlap}."
            )
        if not 0 <= self.min_chunk_chars <= size:
            raise ConfigError(
                f"min_chunk_chars must be between 0 and chunk_size ({size}), "
                f"got {self.min_chunk_chars}."
            )
        if self.group_size < 1:
            raise ConfigError(f"group_size must be at least 1, got {self.group_size}.")
        if not 0 <= self.overlap_paragraphs < self.group_size:
            raise ConfigError(
                f"overlap_paragraphs must be at least 0 and smaller than group_size "
                f"({self.group_size}), got {self.overlap_paragraphs}."
            )
        if self.overlap_sentences < 0:
            raise ConfigError(
                f"overlap_sentences must not be negative, got {self.overlap_sentences}."
            )
        if self.child_size <= 0:
            raise ConfigError(f"child_size must be positive, got {self.child_size}.")
        if self.child_overlap < 0:
            raise ConfigError(f"child_overlap must not be negative, got {self.child_overlap}.")
        if self.parent_chunking not in PARENT_METHODS:
            raise ConfigError(
                f"parent_chunking must be one of {', '.join(PARENT_METHODS)}; "
                f"got {self.parent_chunking!r}.{did_you_mean(self.parent_chunking, PARENT_METHODS)}"
            )


def check_parent_child(settings: ChunkSettings) -> None:
    """The rules that only apply to ``parent_child``.

    Raises:
        ConfigError: A child is not smaller than its parent, or the overlap too large.
    """
    if settings.child_size >= settings.chunk_size:
        raise ConfigError(
            f"child_size must be smaller than chunk_size ({settings.chunk_size}), "
            f"got {settings.child_size}."
        )
    if settings.child_overlap >= settings.child_size:
        raise ConfigError(
            f"child_overlap must be smaller than child_size ({settings.child_size}), "
            f"got {settings.child_overlap}."
        )


@dataclass(frozen=True)
class TextChunk:
    """What a chunker returns for one chunk.

    Attributes:
        embed_text: Text that is embedded and searched.
        text: Text given to the model when the chunk is retrieved. Every built-in
            method uses the same text for both.
        page_start: Page of the first character (1-based, as in the PDF).
        page_end: Page of the last character; equal to ``page_start`` within a page.
        parent: For a child (``parent_child``): the parent chunk, whose ``text`` equals
            this chunk's ``text``. ``embed_text`` is then the child's own text and the
            pages are the child's. Children of one parent come one after another.
    """

    embed_text: str
    text: str
    page_start: int
    page_end: int
    parent: "TextChunk | None" = None


@runtime_checkable
class Chunker(Protocol):
    """Splits the cleaned pages of one PDF into chunks.

    ``settings`` must be JSON-serializable; it is stored with the index so the
    same chunks can be rebuilt later.
    """

    @property
    def name(self) -> str:
        """Short name of the method."""
        ...

    @property
    def settings(self) -> dict[str, Any]:
        """The settings that affect the output, as JSON-serializable values."""
        ...

    def chunk(self, pages: Sequence[Page]) -> list[TextChunk]:
        """Split the pages (in reading order) into chunks."""
        ...


@dataclass(frozen=True)
class ParentRecord:
    """A parent of ``parent_child``: stored as plain text, never embedded."""

    id: str
    text: str
    file: str
    file_hash: str
    page: int
    page_end: int


@dataclass(frozen=True)
class Chunk:
    """A stored chunk: one piece of a PDF with the metadata every chunk carries.

    ``page`` is the first page and ``page_end`` the last. ``embed_text`` is what is
    embedded; ``text`` is what the model is given. The store keeps ``text``, except for
    a child: it keeps the child's ``embed_text``, and ``text`` is the ``parent``'s.
    """

    id: str
    text: str
    file: str
    file_hash: str
    page: int
    page_end: int
    embed_text: str
    parent: ParentRecord | None = None
    child_index: int | None = None


# --- registry ----------------------------------------------------------------

CHUNKERS: dict[str, type[Any]] = {}


def register_chunker(name: str, cls: type[Any]) -> None:
    """Make a chunker class available under ``name`` (for ``RAGConfig(chunking=name)``).

    The class needs a ``from_settings(settings: ChunkSettings)`` class method that
    returns a ``Chunker``.

    Raises:
        ConfigError: The name is empty or taken, or the class has no ``from_settings``.
    """
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ConfigError(
            f"a chunker name must be non-empty text without spaces around it, got {name!r}."
        )
    if name in CHUNKERS:
        raise ConfigError(f"a chunker named {name!r} is already registered.")
    if not callable(getattr(cls, "from_settings", None)):
        raise ConfigError(f"chunker class {cls!r} needs a from_settings(settings) class method.")
    CHUNKERS[name] = cls


def check_chunking(chunking: object) -> None:
    """Accept a registered name or a ``Chunker`` object.

    Raises:
        ConfigError: Anything else, listing the registered names.
    """
    if isinstance(chunking, str):
        if chunking not in CHUNKERS:
            raise ConfigError(
                f"unknown chunking method {chunking!r}; choose from: "
                f"{', '.join(sorted(CHUNKERS))}, or pass a Chunker object."
                f"{did_you_mean(chunking, CHUNKERS)}"
            )
    elif not isinstance(chunking, Chunker):
        raise ConfigError(
            f"chunking must be a method name ({', '.join(sorted(CHUNKERS))}) or a Chunker "
            f"object, got {type(chunking).__name__}."
        )


def make_chunker(chunking: str | Chunker, settings: ChunkSettings) -> Chunker:
    """Build the chunker for a name, or check a ready ``Chunker`` object.

    Raises:
        ConfigError: Unknown name, or the chunker's name or settings are unusable.
    """
    check_chunking(chunking)
    chunker = CHUNKERS[chunking].from_settings(settings) if isinstance(chunking, str) else chunking
    if not isinstance(chunker, Chunker):
        raise ConfigError(f"from_settings of {chunking!r} did not return a Chunker.")
    chunking_info(chunker)
    return chunker


def chunking_info(chunker: Chunker) -> dict[str, Any]:
    """Name and settings of a chunker, as stored with the index.

    Raises:
        ConfigError: The name is not text or the settings are not JSON-serializable.
    """
    name, settings = chunker.name, chunker.settings
    if not isinstance(name, str) or not name:
        raise ConfigError(f"a chunker needs a non-empty name, got {name!r}.")
    if not isinstance(settings, dict):
        raise ConfigError(f"chunker {name!r}: settings must be a dict.")
    try:
        # A round trip copies the values and proves they can be saved.
        copied = json.loads(json.dumps(settings, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"chunker {name!r}: settings must be JSON-serializable.") from exc
    return {"name": name, "settings": copied}


# --- chunk_pdf -------------------------------------------------------------------


def chunk_pdf(doc: LoadedPDF, chunker: Chunker) -> list[Chunk]:
    """Split a loaded PDF into stored chunks.

    IDs are ``{file_hash}:{chunk_index}`` with the index counted over the whole
    document, in the order the chunker returns them. Children (chunks with a
    ``parent``) get ``{file_hash}:{parent_index}.{child_index}``, and their parent
    ``{file_hash}:{parent_index}``.

    Raises:
        ConfigError: The chunker returned something that is not a valid chunk.
    """
    pieces = chunker.chunk(doc.pages)
    numbers = {page.number for page in doc.pages}
    for piece in pieces:
        _check_piece(chunker, piece, numbers)
    with_parent = [isinstance(piece, TextChunk) and piece.parent is not None for piece in pieces]
    if any(with_parent):
        if not all(with_parent):
            raise ConfigError(
                f"chunker {chunker.name!r} returned chunks with and without a parent."
            )
        return _children(doc, chunker, pieces, numbers)

    chunks = []
    for index, piece in enumerate(pieces):
        chunks.append(
            Chunk(
                id=f"{doc.file_hash}:{index}",
                text=piece.text,
                file=doc.file,
                file_hash=doc.file_hash,
                page=piece.page_start,
                page_end=piece.page_end,
                embed_text=piece.embed_text,
            )
        )
    return chunks


def _children(
    doc: LoadedPDF, chunker: Chunker, pieces: list[TextChunk], numbers: set[int]
) -> list[Chunk]:
    """Number children per parent and check that each lies inside its parent."""
    chunks: list[Chunk] = []
    record: ParentRecord | None = None
    previous: TextChunk | None = None
    parent_index = child_index = -1
    for piece in pieces:
        parent = piece.parent
        assert parent is not None
        if record is None or parent != previous:
            _check_piece(chunker, parent, numbers)
            if parent.parent is not None:
                raise ConfigError(f"chunker {chunker.name!r}: a parent cannot have a parent.")
            parent_index, child_index, previous = parent_index + 1, -1, parent
            record = ParentRecord(
                id=f"{doc.file_hash}:{parent_index}",
                text=parent.text,
                file=doc.file,
                file_hash=doc.file_hash,
                page=parent.page_start,
                page_end=parent.page_end,
            )
        inside = parent.page_start <= piece.page_start and piece.page_end <= parent.page_end
        if piece.text != parent.text or piece.embed_text not in parent.text or not inside:
            raise ConfigError(
                f"chunker {chunker.name!r}: a child must lie inside its parent and carry "
                "the parent's text."
            )
        child_index += 1
        chunks.append(
            Chunk(
                id=f"{record.id}.{child_index}",
                text=parent.text,
                file=doc.file,
                file_hash=doc.file_hash,
                page=piece.page_start,
                page_end=piece.page_end,
                embed_text=piece.embed_text,
                parent=record,
                child_index=child_index,
            )
        )
    return chunks


def _check_piece(chunker: Chunker, piece: object, pages: set[int]) -> None:
    name = getattr(chunker, "name", type(chunker).__name__)
    if not isinstance(piece, TextChunk):
        raise ConfigError(f"chunker {name!r} must return TextChunk objects, got {piece!r}.")
    for text in (piece.text, piece.embed_text):
        if not isinstance(text, str) or not text.strip():
            raise ConfigError(f"chunker {name!r} returned an empty chunk.")
    if piece.page_start not in pages or piece.page_end not in pages:
        raise ConfigError(f"chunker {name!r} returned a page number that is not in the PDF.")
    if piece.page_start > piece.page_end:
        raise ConfigError(f"chunker {name!r} returned page_start after page_end.")


# --- text segments and spans -----------------------------------------------------

Span = tuple[int, int]  # [start, end) offsets into a segment's text


@dataclass(frozen=True)
class _Segment:
    """Text that is split as one piece: a single page, or all pages joined."""

    text: str
    starts: list[int]  # offset where each page's text begins
    numbers: list[int]  # the page number for each entry of ``starts``
    paragraphs: list[Span]

    def page_at(self, offset: int) -> int:
        return self.numbers[bisect.bisect_right(self.starts, offset) - 1]

    def piece(self, span: Span) -> TextChunk:
        text = self.text[span[0] : span[1]]
        return TextChunk(text, text, self.page_at(span[0]), self.page_at(span[1] - 1))


def _segments(pages: Sequence[Page], join_pages: bool) -> list[_Segment]:
    if not join_pages:
        return [_Segment(p.text, [0], [p.number], paragraph_spans(p.text)) for p in pages]
    return [_join(pages)] if pages else []


def _ends_sentence(text: str) -> bool:
    return text.rstrip()[-1:] in tuple(_END_PUNCTUATION)


def _join(pages: Sequence[Page]) -> _Segment:
    """Join pages: a paragraph break after a finished sentence, else one space."""
    text = ""
    starts: list[int] = []
    paragraphs: list[Span] = []
    for number, page in enumerate(pages):
        continues = number > 0 and not _ends_sentence(pages[number - 1].text)
        if number > 0:
            text += " " if continues else "\n\n"
        offset = len(text)
        starts.append(offset)
        text += page.text
        spans = [(start + offset, end + offset) for start, end in paragraph_spans(page.text)]
        if continues and paragraphs and spans:
            # The sentence runs on: the page's first paragraph continues the last one.
            paragraphs[-1] = (paragraphs[-1][0], spans[0][1])
            spans = spans[1:]
        paragraphs += spans
    return _Segment(text, starts, [page.number for page in pages], paragraphs)


def _trim(text: str, start: int, end: int) -> Span | None:
    """Shrink a span to exclude surrounding whitespace; ``None`` if nothing is left."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def has_blank_lines(text: str) -> bool:
    """Whether blank lines separate paragraphs; otherwise ``paragraph_spans`` guesses."""
    return _BLANK_LINE.search(text) is not None


def paragraph_spans(text: str) -> list[Span]:
    """Paragraphs of one page.

    Blank lines separate paragraphs when the text has any. Otherwise a layout
    heuristic is used: a line that ends with ``. ! ? :`` and is shorter than 70% of
    the 75th-percentile line length ends a paragraph.
    """
    if has_blank_lines(text):
        bounds = [0]
        for match in _BLANK_LINE.finditer(text):
            bounds += [match.start(), match.end()]
        bounds.append(len(text))
        pairs = zip(bounds[::2], bounds[1::2], strict=True)
        return [span for start, end in pairs if (span := _trim(text, start, end))]

    lines: list[Span] = []
    offset = 0
    for line in text.split("\n"):
        lines.append((offset, offset + len(line)))
        offset += len(line) + 1
    lengths = sorted(len(text[s:e].strip()) for s, e in lines if text[s:e].strip())
    if not lengths:
        return []
    p75 = lengths[max(0, math.ceil(_LINE_PERCENTILE * len(lengths)) - 1)]

    spans: list[Span] = []
    start = 0
    for line_start, line_end in lines:
        line = text[line_start:line_end].strip()
        if line and line[-1] in _END_PUNCTUATION and len(line) < _SHORT_LINE_RATIO * p75:
            if span := _trim(text, start, line_end):
                spans.append(span)
            start = line_end
    if span := _trim(text, start, len(text)):
        spans.append(span)
    return spans


def sentence_spans(text: str, span: Span) -> list[Span]:
    """Sentences in ``span``, as offsets into ``text``.

    A sentence ends at ``. ! ?`` followed by whitespace and then an uppercase letter,
    a digit, a quote or a bracket. Abbreviations such as "Dr." can end one wrongly.
    """
    start, end = span
    sentences: list[Span] = []
    for match in _SENTENCE_END.finditer(text, start, end):
        following = text[match.end()] if match.end() < end else ""
        if following and (following.isupper() or following.isdigit() or following in _OPENERS):
            if piece := _trim(text, start, match.start() + 1):
                sentences.append(piece)
            start = match.end()
    if piece := _trim(text, start, end):
        sentences.append(piece)
    return sentences


def _cut_at_spaces(text: str, span: Span, size: int) -> list[Span]:
    """Cut a span into pieces of at most ``size`` characters, at spaces if possible."""
    start, end = span
    pieces: list[Span] = []
    while end - start > size:
        cut = text.rfind(" ", start + 1, start + size + 1)
        if cut <= start:
            cut = start + size  # no space: cut inside the word
        if piece := _trim(text, start, cut):
            pieces.append(piece)
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if piece := _trim(text, start, end):
        pieces.append(piece)
    return pieces


def split_long(text: str, span: Span, size: int, overlap_sentences: int) -> list[Span]:
    """Split a span longer than ``size`` at sentence ends.

    Whole sentences are packed up to ``size``. The last ``overlap_sentences``
    sentences of a piece start the next one, unless that would exceed ``size``. A
    single sentence longer than ``size`` is cut at spaces.
    """
    sentences = sentence_spans(text, span)
    pieces: list[Span] = []
    i = 0
    while i < len(sentences):
        first = sentences[i]
        if first[1] - first[0] > size:
            pieces += _cut_at_spaces(text, first, size)
            i += 1
            continue
        last = i
        while last + 1 < len(sentences) and sentences[last + 1][1] - first[0] <= size:
            last += 1
        pieces.append((first[0], sentences[last][1]))
        if last + 1 >= len(sentences):
            break
        following = sentences[last + 1]
        nxt = max(last + 1 - overlap_sentences, i + 1)
        # The size limit wins over the overlap.
        while nxt <= last and following[1] - sentences[nxt][0] > size:
            nxt += 1
        i = nxt
    return pieces


def _merge_short(paragraphs: list[Span], min_chars: int, size: int) -> list[Span]:
    """Join paragraphs shorter than ``min_chars`` to the next one.

    A short paragraph at the end joins the previous one if the result fits ``size``.
    """
    units: list[Span] = []
    pending: Span | None = None
    for span in paragraphs:
        if pending is not None:
            span = (pending[0], span[1])
            pending = None
        if span[1] - span[0] < min_chars:
            pending = span
            continue
        units.append(span)
    if pending is not None:
        if units and pending[1] - units[-1][0] <= size:
            units[-1] = (units[-1][0], pending[1])
        else:
            units.append(pending)
    return units


# --- built-in chunkers -------------------------------------------------------------


class _BuiltinChunker:
    """Shared plumbing: settings, segments and the size guarantee."""

    name: ClassVar[str]
    _keys: ClassVar[tuple[str, ...]]

    def __init__(self, settings: ChunkSettings | None = None) -> None:
        """Use ``settings``, or the fallbacks when not given."""
        self._settings = settings or ChunkSettings()

    @classmethod
    def from_settings(cls, settings: ChunkSettings) -> "_BuiltinChunker":
        """Build the chunker from the resolved settings."""
        return cls(settings)

    @property
    def settings(self) -> dict[str, Any]:
        """The settings that affect this method's output."""
        return {key: getattr(self._settings, key) for key in self._keys}

    @property
    def _joins_pages(self) -> bool:
        return self._settings.join_pages

    def chunk(self, pages: Sequence[Page]) -> list[TextChunk]:
        """Split the pages into chunks of at most ``chunk_size`` characters."""
        size = self._settings.chunk_size
        pieces = [
            piece
            for segment in _segments(pages, self._joins_pages)
            for piece in self._split(segment)
        ]
        too_long = [len(p.text) for p in pieces if len(p.text) > size]
        if too_long:  # a bug in this module, not a user error
            raise RuntimeError(f"{self.name} chunker exceeded chunk_size {size}: {too_long}")
        return pieces

    def _split(self, segment: _Segment) -> list[TextChunk]:
        return [segment.piece(span) for span in self._spans(segment)]

    def _spans(self, segment: _Segment) -> list[Span]:
        raise NotImplementedError


def _splitter_spans(text: str, size: int, overlap: int, offset: int = 0) -> list[Span]:
    """The recursive splitter's pieces of ``text`` as offsets (plus ``offset``)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, add_start_index=True
    )
    spans = []
    for document in splitter.create_documents([text]):
        start = offset + int(document.metadata["start_index"])
        spans.append((start, start + len(document.page_content)))
    return spans


class RecursiveChunker(_BuiltinChunker):
    """LangChain's recursive splitter: paragraphs, then lines, words, characters."""

    name = "recursive"
    _keys = ("chunk_size", "chunk_overlap", "join_pages")

    def _split(self, segment: _Segment) -> list[TextChunk]:
        s = self._settings
        if not s.join_pages:
            # Exactly the original per-page behaviour (see the legacy snapshot test).
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap
            )
            page = segment.numbers[0]
            return [TextChunk(t, t, page, page) for t in splitter.split_text(segment.text)]
        return super()._split(segment)

    def _spans(self, segment: _Segment) -> list[Span]:
        s = self._settings
        return _splitter_spans(segment.text, s.chunk_size, s.chunk_overlap)


class ParagraphChunker(_BuiltinChunker):
    """One chunk per paragraph; short ones are joined, long ones split at sentences."""

    name = "paragraph"
    _keys = ("chunk_size", "join_pages", "min_chunk_chars", "overlap_sentences")

    def _spans(self, segment: _Segment) -> list[Span]:
        s = self._settings
        spans: list[Span] = []
        for unit in _merge_short(segment.paragraphs, s.min_chunk_chars, s.chunk_size):
            if unit[1] - unit[0] <= s.chunk_size:
                spans.append(unit)
            else:
                spans += split_long(segment.text, unit, s.chunk_size, s.overlap_sentences)
        return spans


class ParagraphGroupChunker(_BuiltinChunker):
    """Groups of ``group_size`` consecutive paragraphs per chunk.

    Groups overlap by ``overlap_paragraphs``, and hold fewer paragraphs when a full
    group would exceed ``chunk_size``.
    """

    name = "paragraph_group"
    _keys = (
        "chunk_size",
        "join_pages",
        "min_chunk_chars",
        "group_size",
        "overlap_paragraphs",
        "overlap_sentences",
    )

    def _spans(self, segment: _Segment) -> list[Span]:
        s = self._settings
        units = _merge_short(segment.paragraphs, s.min_chunk_chars, s.chunk_size)
        spans: list[Span] = []
        i = 0
        while i < len(units):
            first = units[i]
            if first[1] - first[0] > s.chunk_size:
                spans += split_long(segment.text, first, s.chunk_size, s.overlap_sentences)
                i += 1
                continue
            last = i
            while (
                last + 1 < len(units)
                and last + 1 - i < s.group_size
                and units[last + 1][1] - first[0] <= s.chunk_size
            ):
                last += 1
            spans.append((first[0], units[last][1]))
            if last + 1 >= len(units):
                break
            i += max(1, last - i + 1 - s.overlap_paragraphs)
        return spans


class PageChunker(_BuiltinChunker):
    """One chunk per page. A page longer than ``chunk_size`` is split inside the page.

    The split uses the recursive splitter, and ``chunk_overlap`` applies only there. Pages are
    never joined, so ``join_pages`` is not used.
    """

    name = "page"
    _keys = ("chunk_size", "chunk_overlap")
    _joins_pages = False

    def __init__(self, settings: ChunkSettings | None = None) -> None:
        """Use ``settings``, or the fallbacks (3,600 characters)."""
        super().__init__(
            settings or ChunkSettings(chunk_size=METHOD_DEFAULTS["page"]["chunk_size"])
        )

    def _spans(self, segment: _Segment) -> list[Span]:
        s = self._settings
        whole = _trim(segment.text, 0, len(segment.text))
        if whole is None or whole[1] - whole[0] <= s.chunk_size:
            return [whole] if whole else []
        return _splitter_spans(segment.text, s.chunk_size, s.chunk_overlap)


_PARENT_CLASSES: dict[str, type[_BuiltinChunker]] = {
    "recursive": RecursiveChunker,
    "paragraph": ParagraphChunker,
    "page": PageChunker,
}


class ParentChildChunker(_BuiltinChunker):
    """Parents of up to ``chunk_size`` characters, each cut into children.

    Parents come from ``parent_chunking`` (``recursive``, ``paragraph`` or ``page``).
    Children come from the recursive splitter run on the parent text (``child_size``,
    ``child_overlap``), so a child never crosses a parent border. A parent no longer
    than ``child_size`` has one child equal to it.
    """

    name = "parent_child"

    def __init__(self, settings: ChunkSettings | None = None) -> None:
        """Use ``settings``, or the fallbacks (an 800-character parent).

        Raises:
            ConfigError: ``child_size`` or ``child_overlap`` does not fit.
        """
        default = ChunkSettings(chunk_size=METHOD_DEFAULTS["parent_child"]["chunk_size"])
        super().__init__(settings or default)
        check_parent_child(self._settings)
        self._parent = _PARENT_CLASSES[self._settings.parent_chunking](self._settings)

    @property
    def settings(self) -> dict[str, Any]:
        """The settings that affect the output, including the parent method's own."""
        keys = ["chunk_size", "child_size", "child_overlap", "parent_chunking"]
        if "join_pages" in self._parent._keys:
            keys.append("join_pages")
        keys += [key for key in self._parent._keys if key not in keys]
        return {key: getattr(self._settings, key) for key in keys}

    @property
    def _joins_pages(self) -> bool:
        return self._parent._joins_pages

    def chunk(self, pages: Sequence[Page]) -> list[TextChunk]:
        """Split the pages into children that carry their parent."""
        pieces = super().chunk(pages)
        size = self._settings.child_size
        too_long = [len(p.embed_text) for p in pieces if len(p.embed_text) > size]
        if too_long:  # a bug in this module, not a user error
            raise RuntimeError(f"parent_child exceeded child_size {size}: {too_long}")
        return pieces

    def _split(self, segment: _Segment) -> list[TextChunk]:
        s = self._settings
        pieces = []
        for start, end in self._parent._spans(segment):
            parent = segment.piece((start, end))
            if end - start <= s.child_size:
                children = [(start, end)]
            else:
                children = _splitter_spans(
                    segment.text[start:end], s.child_size, s.child_overlap, offset=start
                )
            for child_start, child_end in children:
                pieces.append(
                    TextChunk(
                        embed_text=segment.text[child_start:child_end],
                        text=parent.text,
                        page_start=segment.page_at(child_start),
                        page_end=segment.page_at(child_end - 1),
                        parent=parent,
                    )
                )
        return pieces


for _cls in (
    RecursiveChunker,
    ParagraphChunker,
    ParagraphGroupChunker,
    PageChunker,
    ParentChildChunker,
):
    register_chunker(_cls.name, _cls)


def page_borders(chunker: Chunker, page: Page) -> tuple[list[Span], list[Span], int]:
    """How a built-in method cuts one page, without making chunks (for the dry run).

    Returns:
        The paragraphs of the page, the pieces the model would read (parents for
        ``parent_child``) and the number of pieces that would be embedded.
    """
    if not isinstance(chunker, _BuiltinChunker):
        raise TypeError("page_borders needs a built-in chunker")
    segment = _segments([page], join_pages=False)[0]
    if isinstance(chunker, ParentChildChunker):
        return (
            segment.paragraphs,
            chunker._parent._spans(segment),
            len(chunker._split(segment)),
        )
    spans = chunker._spans(segment)
    return segment.paragraphs, spans, len(spans)


def embedded_size(chunker: Chunker, settings: ChunkSettings) -> int:
    """Largest text the chunker sends to the embedding model."""
    return settings.child_size if isinstance(chunker, ParentChildChunker) else settings.chunk_size


def ignored_settings(chunking: str | Chunker, chunker: Chunker, names: Iterable[str]) -> list[str]:
    """The chunking settings among ``names`` that the chosen method does not use.

    A ``Chunker`` object ignores them all. A custom registered name receives them all,
    so none is reported for it.
    """
    if not isinstance(chunking, str):
        return list(names)
    if not isinstance(chunker, _BuiltinChunker):
        return []
    used = set(chunker.settings)
    return [name for name in names if name not in used]
