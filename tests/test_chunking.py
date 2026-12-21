import json
import runpy
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import (
    CHUNKERS,
    ChatboxRAG,
    Chunker,
    ChunkSettings,
    ConfigError,
    Page,
    RAGConfig,
    TextChunk,
    register_chunker,
)
from chatboxrag.chunking import (
    ParagraphChunker,
    ParagraphGroupChunker,
    RecursiveChunker,
    chunk_pdf,
    make_chunker,
    paragraph_spans,
    sentence_spans,
)
from chatboxrag.loaders import LoadedPDF, load_pdf
from conftest import FakeChatModel, FakeEmbeddings

DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "sample.pdf"
WORDS = " ".join(f"word{i:03d}" for i in range(100))
snapshots = runpy.run_path(str(DATA / "make_chunk_snapshots.py"), run_name="tests")


def make_doc(*pages: Page) -> LoadedPDF:
    return LoadedPDF(file="doc.pdf", file_hash="abc", page_count=9, pages=list(pages))


def recursive(size: int, overlap: int, join_pages: bool = False) -> RecursiveChunker:
    settings = ChunkSettings(
        chunk_size=size,
        chunk_overlap=overlap,
        join_pages=join_pages,
        min_chunk_chars=min(200, size),
    )
    return RecursiveChunker(settings)


def paragraph(size: int = 800, **settings: Any) -> ParagraphChunker:
    settings.setdefault("min_chunk_chars", min(200, size))
    return ParagraphChunker(ChunkSettings(chunk_size=size, chunk_overlap=0, **settings))


def group(size: int = 800, **settings: Any) -> ParagraphGroupChunker:
    settings.setdefault("min_chunk_chars", 0)
    return ParagraphGroupChunker(ChunkSettings(chunk_size=size, chunk_overlap=0, **settings))


def para(length: int, label: str = "Bicycle") -> str:
    """A paragraph of exactly ``length`` characters, made of short sentences."""
    sentence = f"{label} work at the Marigold shop is careful and calm. "
    text = (sentence * (length // len(sentence) + 1))[: length - 1].rstrip()
    text = text.ljust(length - 1, "x")
    assert not text.endswith(" ")
    return text + "."


def texts(chunker: Chunker, *pages: Page) -> list[str]:
    return [c.text for c in chunk_pdf(make_doc(*pages), chunker)]


# --- recursive (the previous behaviour) ------------------------------------------


def test_size_and_overlap_are_respected() -> None:
    chunks = texts(recursive(80, 24), Page(1, WORDS))

    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    for left, right in zip(chunks, chunks[1:], strict=False):
        shared = max(n for n in range(len(right) + 1) if left.endswith(right[:n]))
        assert 0 < shared <= 24


def test_zero_overlap_shares_nothing() -> None:
    assert " ".join(texts(recursive(80, 0), Page(1, WORDS))) == WORDS


def test_text_without_separators_is_still_cut() -> None:
    assert all(len(c) <= 100 for c in texts(recursive(100, 10), Page(1, "x" * 250)))


def test_ids_metadata_and_page_numbers() -> None:
    doc = make_doc(Page(2, WORDS), Page(5, "short last page"))
    chunks = chunk_pdf(doc, recursive(200, 20))

    assert [c.id for c in chunks] == [f"abc:{i}" for i in range(len(chunks))]
    assert {(c.file, c.file_hash) for c in chunks} == {("doc.pdf", "abc")}
    assert [c.page for c in chunks] == [2] * (len(chunks) - 1) + [5]
    assert all(c.page_end == c.page for c in chunks)
    assert all(c.embed_text == c.text for c in chunks)
    assert chunks[-1].text == "short last page"


def test_same_input_gives_same_chunks() -> None:
    first = chunk_pdf(load_pdf(SAMPLE), recursive(60, 10))
    second = chunk_pdf(load_pdf(SAMPLE), recursive(60, 10))

    assert first == second
    assert {c.page for c in first} == {1, 2, 4}


def test_legacy_snapshot_is_unchanged() -> None:
    """The recursive method at the old settings gives exactly the old chunks."""
    legacy = json.loads(snapshots["LEGACY"].read_text(encoding="utf-8"))
    chunker = recursive(legacy["chunk_size"], legacy["chunk_overlap"])
    for name, doc in snapshots["snapshot_docs"]().items():
        chunks = chunk_pdf(doc, chunker)
        assert snapshots["as_records"](chunks, with_page_end=False) == legacy["documents"][name]
        assert all(c.page_end == c.page for c in chunks)


def test_new_default_baseline() -> None:
    baseline = json.loads(snapshots["BASELINE"].read_text(encoding="utf-8"))
    assert (baseline["chunk_size"], baseline["chunk_overlap"]) == (800, 80)
    assert snapshots["baseline"]() == baseline


# --- registry --------------------------------------------------------------------


@pytest.fixture
def clean_registry() -> Iterator[None]:
    before = dict(CHUNKERS)
    yield
    CHUNKERS.clear()
    CHUNKERS.update(before)


def test_registry_lookup() -> None:
    assert {"recursive", "paragraph", "paragraph_group"} <= set(CHUNKERS)
    settings = ChunkSettings(chunk_size=500, chunk_overlap=50)
    for name, cls in [
        ("recursive", RecursiveChunker),
        ("paragraph", ParagraphChunker),
        ("paragraph_group", ParagraphGroupChunker),
    ]:
        chunker = make_chunker(name, settings)
        assert type(chunker) is cls and chunker.name == name
        assert isinstance(chunker, Chunker)
        assert chunker.settings["chunk_size"] == 500


def test_unknown_name_lists_valid_names() -> None:
    with pytest.raises(ConfigError, match="paragraph, paragraph_group, parent_child, recursive"):
        make_chunker("semantic", ChunkSettings())
    with pytest.raises(ConfigError, match="unknown chunking method"):
        RAGConfig(chunking="late_chunking")


class WholePage:
    """A custom chunker: one chunk per page, embedded with a marker."""

    name = "whole_page"

    def __init__(self, marker: str = "doc: ") -> None:
        self.marker = marker

    @property
    def settings(self) -> dict[str, Any]:
        return {"marker": self.marker}

    @classmethod
    def from_settings(cls, settings: ChunkSettings) -> "WholePage":
        return cls()

    def chunk(self, pages: Sequence[Page]) -> list[TextChunk]:
        return [TextChunk(self.marker + p.text, p.text, p.number, p.number) for p in pages]


@pytest.mark.usefixtures("clean_registry")
def test_register_chunker() -> None:
    register_chunker("whole_page", WholePage)
    assert isinstance(make_chunker("whole_page", ChunkSettings()), WholePage)
    assert RAGConfig(chunking="whole_page").chunking == "whole_page"

    with pytest.raises(ConfigError, match="already registered"):
        register_chunker("whole_page", WholePage)
    with pytest.raises(ConfigError, match="already registered"):
        register_chunker("recursive", WholePage)
    with pytest.raises(ConfigError, match="from_settings"):
        register_chunker("plain", object)
    for bad in ["", " padded ", 3]:
        with pytest.raises(ConfigError, match="name"):
            register_chunker(bad, WholePage)  # type: ignore[arg-type]


@pytest.mark.usefixtures("clean_registry")
@pytest.mark.parametrize("by_name", [True, False])
def test_custom_chunker_end_to_end(
    by_name: bool, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel, tmp_path: Path
) -> None:
    register_chunker("whole_page", WholePage)
    path = tmp_path / "fruit.pdf"
    make_pdf = runpy.run_path(str(DATA / "make_sample_pdf.py"))["make_pdf"]
    make_pdf([["bananas are yellow"], ["rockets fly"]]).write(path)

    chunking: str | Chunker = "whole_page" if by_name else WholePage(marker="custom: ")
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking=chunking))
    assert chat.add(path)[0].n_chunks == 2

    marker = "doc: " if by_name else "custom: "
    assert fake_embeddings.documents == [marker + "bananas are yellow", marker + "rockets fly"]
    sources = chat.search("bananas are yellow", k=1)
    assert (sources[0].text, sources[0].page, sources[0].page_end) == ("bananas are yellow", 1, 1)
    assert chat._store.chunking_info() == {"name": "whole_page", "settings": {"marker": marker}}


class BadChunker(WholePage):
    def __init__(self, result: list[Any], settings: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.result = result
        self._settings = {"x": 1} if settings is None else settings

    @property
    def settings(self) -> dict[str, Any]:
        return self._settings

    def chunk(self, pages: Sequence[Page]) -> list[TextChunk]:
        return self.result


@pytest.mark.parametrize(
    "result",
    [
        [TextChunk("", "", 1, 1)],
        [TextChunk("x", "  ", 1, 1)],
        [TextChunk("x", "x", 3, 3)],
        [TextChunk("x", "x", 2, 1)],
        ["plain text"],
    ],
)
def test_invalid_custom_chunks_are_rejected(result: list[Any]) -> None:
    doc = make_doc(Page(1, "one"), Page(2, "two"))
    with pytest.raises(ConfigError, match="whole_page"):
        chunk_pdf(doc, BadChunker(result))


@pytest.mark.parametrize("settings", [{"when": object()}, {"x": float("nan")}])
def test_chunker_settings_must_be_json(settings: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match="JSON"):
        make_chunker(BadChunker([], settings), ChunkSettings())
    with pytest.raises(ConfigError, match="Chunker"):
        make_chunker(object(), ChunkSettings())  # type: ignore[arg-type]


# --- paragraph detection and sentences ----------------------------------------------


def test_blank_lines_separate_paragraphs() -> None:
    text = "First para\nstill first.\n\n  \nSecond para.\n\n\nThird."
    assert [text[s:e] for s, e in paragraph_spans(text)] == [
        "First para\nstill first.",
        "Second para.",
        "Third.",
    ]


FULL = "The shop opens at nine and closes at six on most weekdays"
WRAPPED = [  # paragraphs as wrapped lines, without blank lines, like many PDFs
    [FULL, FULL, FULL, FULL, "Closed on Monday."],
    [FULL, FULL, FULL, "Thanks for riding."],
]


def wrapped(*paragraphs: list[str]) -> str:
    return "\n".join(line for lines in paragraphs for line in lines)


def test_layout_fallback_without_blank_lines() -> None:
    text = wrapped(*WRAPPED)
    assert "\n\n" not in text
    assert [text[s:e] for s, e in paragraph_spans(text)] == ["\n".join(lines) for lines in WRAPPED]


def test_layout_fallback_misses_a_paragraph_ending_on_a_full_line() -> None:
    # Documented limitation: the last line of the first paragraph is not short.
    first = "abcdefghi " * 11 + "end."
    text = "\n".join([first[i : i + 60] for i in range(0, len(first), 60)] + ["Next one."])
    assert len(text.split("\n")[1]) > 0.7 * 60
    assert len(paragraph_spans(text)) == 1


def test_sentence_boundaries() -> None:
    text = 'One. Two? "Three. 4 apples!" (Five.) six. e.g. lower. Dr. Smith came.'
    found = [text[s:e] for s, e in sentence_spans(text, (0, len(text)))]
    assert found == [
        "One.",
        "Two?",
        '"Three.',
        # A closing quote or bracket after the mark prevents a split.
        '4 apples!" (Five.) six. e.g. lower.',  # and so does a lowercase word
        "Dr.",  # documented: abbreviations can end a sentence wrongly
        "Smith came.",
    ]


# --- paragraph method ---------------------------------------------------------------


def test_bicycle_sample_gives_one_chunk_per_paragraph() -> None:
    paragraphs = [para(493), para(409, "Repair"), para(303, "Delivery")]
    assert [len(p) for p in paragraphs] == [493, 409, 303]

    chunks = texts(paragraph(1400), Page(1, "\n\n".join(paragraphs)))
    assert chunks == paragraphs


def test_heading_joins_the_next_paragraph() -> None:
    body = para(300)
    chunks = texts(paragraph(800), Page(1, f"Opening hours\n\n{body}\n\n{para(250, 'Tool')}"))
    assert len(chunks) == 2
    assert chunks[0] == f"Opening hours\n\n{body}"


def test_short_trailing_paragraph_joins_the_previous_one() -> None:
    first, second = para(300), para(250, "Tool")
    assert texts(paragraph(800), Page(1, f"{first}\n\n{second}\n\nThanks.")) == [
        first,
        f"{second}\n\nThanks.",
    ]
    # It stays on its own when joining would exceed chunk_size.
    assert texts(paragraph(300), Page(1, f"{first}\n\nThanks.")) == [first, "Thanks."]


def test_long_paragraph_splits_on_sentences_with_overlap() -> None:
    sentences = [f"Sentence number {i} talks about wheels and brakes." for i in range(12)]
    text = " ".join(sentences)
    chunks = texts(paragraph(200, overlap_sentences=1), Page(1, text))

    assert len(chunks) > 2
    assert all(len(c) <= 200 for c in chunks)
    assert all(c.endswith(".") for c in chunks)  # every chunk ends on a full sentence
    for left, right in zip(chunks, chunks[1:], strict=False):
        last = [s for s in sentences if left.endswith(s)][0]
        assert right.startswith(last)
    assert all(any(s in c for c in chunks) for s in sentences)


def test_long_paragraph_without_overlap() -> None:
    sentences = [f"Sentence number {i} talks about wheels and brakes." for i in range(12)]
    chunks = texts(paragraph(200, overlap_sentences=0), Page(1, " ".join(sentences)))
    assert " ".join(chunks) == " ".join(sentences)


def test_overlap_is_dropped_when_it_would_exceed_chunk_size() -> None:
    long_one = "A" + "a" * 120 + "."
    text = f"{long_one} {long_one} Short."
    chunks = texts(paragraph(130, min_chunk_chars=0, overlap_sentences=1), Page(1, text))
    # Repeating the first sentence would not leave room for the second one.
    assert chunks == [long_one, f"{long_one} Short."]


def test_giant_sentence_is_cut_at_spaces() -> None:
    sentence = " ".join(["spoke"] * 120) + "."
    chunks = texts(paragraph(100, min_chunk_chars=0), Page(1, sentence))
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks) == sentence

    no_spaces = texts(paragraph(100, min_chunk_chars=0), Page(1, "x" * 250))
    assert [len(c) for c in no_spaces] == [100, 100, 50]


def test_paragraph_method_on_text_without_blank_lines() -> None:
    expected = ["\n".join(lines) for lines in WRAPPED]
    assert texts(paragraph(800, min_chunk_chars=100), Page(1, wrapped(*WRAPPED))) == expected
    # The second paragraph is short at the default min_chunk_chars of 200, so it joins.
    assert len(expected[1]) < 200
    assert texts(paragraph(800), Page(1, wrapped(*WRAPPED))) == ["\n".join(expected)]


# --- paragraph_group method ----------------------------------------------------------


FIVE = [para(100, f"P{i}") for i in range(5)]


def test_groups_without_overlap() -> None:
    chunks = texts(group(800, group_size=2), Page(1, "\n\n".join(FIVE)))
    assert chunks == ["\n\n".join(FIVE[0:2]), "\n\n".join(FIVE[2:4]), FIVE[4]]


def test_groups_with_overlap() -> None:
    chunks = texts(group(800, group_size=2, overlap_paragraphs=1), Page(1, "\n\n".join(FIVE)))
    assert chunks == ["\n\n".join(FIVE[i : i + 2]) for i in range(4)]


def test_groups_of_three_with_overlap() -> None:
    chunks = texts(group(800, group_size=3, overlap_paragraphs=1), Page(1, "\n\n".join(FIVE)))
    assert chunks == ["\n\n".join(FIVE[0:3]), "\n\n".join(FIVE[2:5])]


def test_group_uses_fewer_paragraphs_then_sentence_splitting() -> None:
    # Two paragraphs do not fit 150 characters, so each chunk holds one.
    assert texts(group(150, group_size=2), Page(1, "\n\n".join(FIVE[:3]))) == FIVE[:3]

    long_para = " ".join(f"Sentence {i} about the chain." for i in range(10))
    chunks = texts(group(120, group_size=2), Page(1, f"{FIVE[0]}\n\n{long_para}"))
    assert chunks[0] == FIVE[0]
    assert len(chunks) > 2 and all(len(c) <= 120 and c.endswith(".") for c in chunks)


def test_group_joins_short_paragraphs_first() -> None:
    chunks = texts(
        group(800, group_size=2, min_chunk_chars=50), Page(1, f"Heading\n\n{FIVE[0]}\n\n{FIVE[1]}")
    )
    assert chunks == [f"Heading\n\n{FIVE[0]}\n\n{FIVE[1]}"]


# --- join_pages ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make", [lambda: paragraph(800, join_pages=True), lambda: recursive(800, 80, True)]
)
def test_sentence_continuing_on_the_next_page(make: Any) -> None:
    doc = make_doc(
        Page(2, f"{para(250)}\n\nThe mechanics check every wheel and"),
        Page(3, f"every brake before a bicycle goes home.\n\n{para(250, 'Tyre')}"),
    )
    chunks = chunk_pdf(doc, make())
    spanning = [c for c in chunks if "wheel and every brake" in c.text]
    assert len(spanning) == 1
    assert (spanning[0].page, spanning[0].page_end) == (2, 3)
    assert chunks[0].page == 2 and chunks[-1].page_end == 3


def test_page_ending_a_sentence_is_a_paragraph_break() -> None:
    doc = make_doc(Page(1, para(250)), Page(4, para(250, "Tyre")))
    chunks = chunk_pdf(doc, paragraph(800, join_pages=True))
    assert [(c.page, c.page_end) for c in chunks] == [(1, 1), (4, 4)]


def test_without_join_pages_a_sentence_is_cut_at_the_page() -> None:
    doc = make_doc(Page(1, "The mechanics check every wheel and"), Page(2, "every brake."))
    chunks = chunk_pdf(doc, paragraph(800, min_chunk_chars=0))
    assert [(c.text, c.page, c.page_end) for c in chunks] == [
        ("The mechanics check every wheel and", 1, 1),
        ("every brake.", 2, 2),
    ]


def test_join_pages_ids_are_deterministic() -> None:
    doc = snapshots["snapshot_docs"]()["smoke.pdf"]
    for chunker in (paragraph(400, join_pages=True), recursive(400, 40, True)):
        first, second = chunk_pdf(doc, chunker), chunk_pdf(doc, chunker)
        assert first == second
        assert [c.id for c in first] == [f"{doc.file_hash}:{i}" for i in range(len(first))]


# --- settings and the size guarantee ---------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        {"chunk_size": 0},
        {"chunk_size": -5},
        {"chunk_size": 1.5},
        {"chunk_size": True},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"join_pages": 1},
        {"min_chunk_chars": -1},
        {"chunk_size": 100, "chunk_overlap": 10, "min_chunk_chars": 101},
        {"group_size": 0},
        {"group_size": 2, "overlap_paragraphs": 2},
        {"overlap_paragraphs": -1},
        {"overlap_sentences": -1},
    ],
)
def test_invalid_chunk_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        ChunkSettings(**settings)


def _messy_page() -> str:
    giant = " ".join(["longword"] * 60) + "."
    return "\n\n".join(
        ["Heading", para(500), giant, "x" * 300, para(90, "Tiny"), wrapped(*WRAPPED)]
    )


@pytest.mark.parametrize("join_pages", [False, True])
@pytest.mark.parametrize("name", ["recursive", "paragraph", "paragraph_group", "page"])
@pytest.mark.parametrize("size", [40, 120, 300, 800])
def test_chunk_size_is_never_exceeded(name: str, join_pages: bool, size: int) -> None:
    settings = ChunkSettings(
        chunk_size=size,
        chunk_overlap=size // 10,
        join_pages=join_pages,
        min_chunk_chars=min(200, size),
        overlap_sentences=2,
    )
    chunker = make_chunker(name, settings)
    docs = [
        *snapshots["snapshot_docs"]().values(),
        make_doc(Page(1, _messy_page()), Page(2, "continues here"), Page(3, _messy_page())),
    ]
    for doc in docs:
        chunks = chunk_pdf(doc, chunker)
        assert chunks
        assert all(0 < len(c.text) <= size for c in chunks)
        assert all(c.text == c.text.strip() for c in chunks)
