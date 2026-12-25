"""The page method: one chunk per page, and whole pages as parents."""

import json
import runpy
import warnings
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import ChatboxRAG, RAGConfig
from chatboxrag.chunking import (
    ChunkSettings,
    PageChunker,
    ParentChildChunker,
    chunk_pdf,
    make_chunker,
)
from chatboxrag.config import resolve
from chatboxrag.loaders import LoadedPDF, Page
from chatboxrag.recommend import METHOD_DEFAULTS, PAGE_PARENTS, recommend_settings
from conftest import FakeOllama

DATA = Path(__file__).parent / "data"
HASH = "ab" * 32
snapshots = runpy.run_path(str(DATA / "make_chunk_snapshots.py"), run_name="tests")


def numbered(count: int) -> str:
    """Sentences that all differ, so a piece can be found in the page."""
    return " ".join(f"Sentence number {index} is here." for index in range(count))


def doc_of(*texts: str, file: str = "a.pdf") -> LoadedPDF:
    """A document; an empty text is a page that the loader skipped."""
    pages = [Page(number, text) for number, text in enumerate(texts, 1) if text]
    return LoadedPDF(file, HASH, len(texts), pages)


def page_chunker(size: int = 3600, overlap: int = 0, **settings: Any) -> PageChunker:
    return PageChunker(ChunkSettings(chunk_size=size, chunk_overlap=overlap, **settings))


def add(chat: ChatboxRAG, monkeypatch: pytest.MonkeyPatch, *docs: LoadedPDF) -> None:
    by_name = {doc.file: doc for doc in docs}
    monkeypatch.setattr("chatboxrag.chat.load_pdf", lambda path: by_name[Path(path).name])
    chat.add([doc.file for doc in docs])


def test_snapshot() -> None:
    expected = json.loads(snapshots["PAGE"].read_text(encoding="utf-8"))
    assert snapshots["page_snapshot"]() == expected


def test_one_chunk_per_page_and_empty_pages_are_skipped() -> None:
    doc = doc_of("First page.\n\nTwo paragraphs.", "", "Third page without an end")
    chunks = chunk_pdf(doc, page_chunker())
    assert [(c.text, c.page, c.page_end) for c in chunks] == [
        ("First page.\n\nTwo paragraphs.", 1, 1),
        ("Third page without an end", 3, 3),
    ]
    assert [c.id for c in chunks] == [f"{HASH}:0", f"{HASH}:1"]


def test_a_long_page_is_split_inside_the_page_only() -> None:
    long = numbered(30)
    chunks = chunk_pdf(doc_of("Short one.", long, "Short two."), page_chunker(200, 40))
    assert (chunks[0].text, chunks[-1].text) == ("Short one.", "Short two.")
    inside = chunks[1:-1]
    assert len(inside) > 3 and {(c.page, c.page_end) for c in inside} == {(2, 2)}
    assert all(len(c.text) <= 200 and c.text in long for c in inside)
    starts = [long.index(c.text) for c in inside]
    ends = [start + len(c.text) for start, c in zip(starts, inside, strict=True)]
    assert all(nxt < end for nxt, end in zip(starts[1:], ends, strict=False))  # they overlap


def test_a_page_of_exactly_chunk_size_stays_whole() -> None:
    text = numbered(10)
    assert len(chunk_pdf(doc_of(text), page_chunker(len(text)))) == 1
    assert len(chunk_pdf(doc_of(text), page_chunker(len(text) - 1))) == 2


def test_pages_are_never_joined() -> None:
    doc = doc_of("This sentence goes on", "over the page border.")
    joined = page_chunker(join_pages=True)
    assert [c.page for c in chunk_pdf(doc, joined)] == [1, 2]
    assert joined.settings == {"chunk_size": 3600, "chunk_overlap": 0}
    parents = make_chunker(
        "parent_child", ChunkSettings(3600, 0, join_pages=True, parent_chunking="page")
    )
    assert [c.page for c in chunk_pdf(doc, parents)] == [1, 2]
    assert "join_pages" not in parents.settings and "chunk_overlap" in parents.settings


@pytest.mark.parametrize("extra", [{}, {"chunking": "parent_child", "parent_chunking": "page"}])
def test_join_pages_warns(extra: dict[str, str]) -> None:
    config = {"chunking": "page", **extra}
    with pytest.warns(UserWarning, match="join_pages is ignored by chunking="):
        ChatboxRAG(config=RAGConfig(join_pages=True, **config))  # type: ignore[arg-type]


def test_page_parents() -> None:
    long = numbered(30)
    doc = doc_of("A short page.", long)
    settings = ChunkSettings(chunk_size=3600, chunk_overlap=80, parent_chunking="page")
    chunks = chunk_pdf(doc, ParentChildChunker(settings))
    parents = {c.parent.id: c.parent for c in chunks if c.parent}
    assert [(p.text, p.page, p.page_end) for p in parents.values()] == [
        ("A short page.", 1, 1),
        (long, 2, 2),
    ]
    assert all(len(c.embed_text) <= 300 and c.text == c.parent.text for c in chunks if c.parent)
    small = ChunkSettings(chunk_size=400, chunk_overlap=0, parent_chunking="page")
    split = chunk_pdf(doc, ParentChildChunker(small))
    assert {c.parent.page for c in split if c.parent} == {1, 2}
    assert all(len(c.text) <= 400 for c in split)


def test_defaults() -> None:
    page = resolve(RAGConfig(chunking="page"))
    assert (page.chunk_size, page.chunk_overlap, page.top_k) == (3600, 80, 3)
    parents = resolve(RAGConfig(chunking="parent_child", parent_chunking="page"))
    assert (parents.chunk_size, parents.top_k, parents.chunk.child_size) == (3600, 3, 300)
    assert METHOD_DEFAULTS["page"] == METHOD_DEFAULTS[PAGE_PARENTS]
    # The setting alone changes nothing for another method, and other parents stay as they were.
    assert resolve(RAGConfig(parent_chunking="page")).chunk_size == 800
    other = resolve(RAGConfig(chunking="parent_child", parent_chunking="paragraph"))
    assert (other.chunk_size, other.top_k) == (800, 4)
    mine = resolve(RAGConfig(chunking="page", chunk_size=2000, top_k=5))
    assert (mine.chunk_size, mine.top_k) == (2000, 5)
    assert PageChunker().settings["chunk_size"] == 3600


@pytest.mark.parametrize(
    ("settings", "warns"),
    [
        ({}, False),
        ({"history": True}, False),  # 3600 + 3 x 423 of 5738 tokens
        ({"top_k": 5}, True),
        ({"chunk_size": 5800}, True),
        ({"history": True, "top_k": 4}, True),
    ],
)
def test_context_budget(settings: dict[str, Any], warns: bool) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ChatboxRAG(config=RAGConfig(chunking="page", **settings))
    assert any("x chunk_size" in str(w.message) for w in caught) is warns


def test_switching_makes_the_index_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = ChatboxRAG()
    add(chat, monkeypatch, doc_of(numbered(60), numbered(40)))
    assert chat.document_info()[0].n_chunks > 2
    change = chat.configure(chunking="page")
    assert change.needs_reindex and change.changed["chunk_size"] == (800, 3600)
    chat.reindex()
    assert chat.document_info()[0].n_chunks == 2 and not chat.needs_reindex


@pytest.mark.parametrize(
    "settings", [{"chunking": "page"}, {"chunking": "parent_child", "parent_chunking": "page"}]
)
def test_save_and_export_round_trip(
    settings: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = ChatboxRAG(config=RAGConfig(**settings))  # type: ignore[arg-type]
    add(chat, monkeypatch, doc_of(numbered(60), "", numbered(40)))
    found = [(s.text, s.page) for s in chat.search("Sentence number 3", k=2)]
    chat.save(tmp_path / "index")
    chat.export(tmp_path / "index.rag")
    loaded = ChatboxRAG.load(tmp_path / "index")
    imported = ChatboxRAG(config=RAGConfig(**settings))  # type: ignore[arg-type]
    imported.import_file(tmp_path / "index.rag")
    for other in (loaded, imported):
        assert [(s.text, s.page) for s in other.search("Sentence number 3", k=2)] == found
        assert not other.needs_reindex
        assert other.get_config()["chunker"] == chat.get_config()["chunker"]


# --- recommend() ----------------------------------------------------------------------------


def advised(**changes: Any) -> dict[str, int]:
    values: dict[str, Any] = {
        "query_style": "factual",
        "size_class": "medium",
        "num_ctx": 4096,
        "max_tokens": 256,
        "embedding_max_tokens": 2048,
        "method": "page",
    }
    return recommend_settings(**{**values, **changes}).settings


def test_recommended_sizes_keep_pages_whole() -> None:
    whole = {"chunk_size": 3600, "top_k": 3, "chunk_overlap": 80}
    assert advised() == advised(query_style="analytical") == whole
    assert advised(language="other") == {**whole, "top_k": 2}  # more tokens per page
    assert advised(size_class="tiny")["chunk_size"] == 2400  # two chunks in 1,200 tokens
    assert advised(embedding_max_tokens=512)["chunk_size"] == 1636
    parents = advised(method="parent_child", page_parents=True, embedding_max_tokens=512)
    assert (parents["chunk_size"], parents["child_size"]) == (3600, 300)  # only children embedded


def test_applied_sizes_do_not_outlive_the_method(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = ChatboxRAG()
    add(chat, monkeypatch, doc_of(numbered(60), numbered(40)))
    chat.recommend("analytical", apply=True)
    assert chat.get_config()["chunk_size"] == 3200
    chat.configure(chunking="recursive")  # the same method
    assert chat.get_config()["chunk_size"] == 3200
    questions = [{"question": "What is number 3?", "answer": "x", "page": 1, "file": "a.pdf"}]
    report = chat.compare(questions, [RAGConfig(), RAGConfig(chunking="page")])
    assert [r.settings["chunk_size"] for r in report.reports] == [3200, 3600]
    chat.configure(chunking="page")
    assert (chat.get_config()["chunk_size"], chat.get_config()["top_k"]) == (3600, 3)
    mine = ChatboxRAG(config=RAGConfig(chunk_size=500))
    mine.recommend(apply=True)
    mine.configure(chunking="page")
    assert mine.get_config()["chunk_size"] == 500  # the user's own value stays
