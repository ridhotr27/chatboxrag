"""parent_child chunking: children are searched, parents go to the model (fakes only)."""

import math
import runpy
import warnings
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import ChatboxRAG, ConfigError, Page, RAGConfig, TextChunk
from chatboxrag.chunking import (
    Chunk,
    ParagraphChunker,
    ParentChildChunker,
    chunk_pdf,
    make_chunker,
)
from chatboxrag.config import chunk_settings, resolve
from chatboxrag.graph import retrieve_sources, select_sources
from chatboxrag.loaders import LoadedPDF
from chatboxrag.store import ChromaStore
from conftest import FakeChatModel, FakeEmbeddings, _embed

DATA = Path(__file__).parent / "data"
make_pdf = runpy.run_path(str(DATA / "make_sample_pdf.py"))["make_pdf"]

BANANAS = " ".join(f"Bananas are yellow and sweet, fruit number {i}." for i in range(10))
ROCKETS = " ".join(f"Rockets fly to the moon on mission {i}." for i in range(10))
TRAINS = " ".join(f"Trains run on rails past station {i}." for i in range(10))
TOPICS = f"{BANANAS}\n\n{ROCKETS}\n\n{TRAINS}"


def make_doc(*pages: Page) -> LoadedPDF:
    return LoadedPDF(file="doc.pdf", file_hash="abc", page_count=9, pages=list(pages))


def chunker(**settings: Any) -> ParentChildChunker:
    """A parent_child chunker built the way ChatboxRAG builds it."""
    config = RAGConfig(chunking="parent_child", **settings)
    built = make_chunker("parent_child", chunk_settings(config))
    assert isinstance(built, ParentChildChunker)
    return built


def long_doc() -> LoadedPDF:
    sentences = [f"Sentence {i} says the workshop fixes wheel number {i}." for i in range(150)]
    pages = [Page(n + 1, " ".join(sentences[n * 50 : (n + 1) * 50])) for n in range(3)]
    return make_doc(*pages)


def parents_of(chunks: list[Chunk]) -> list[Any]:
    seen: dict[str, Any] = {}
    for c in chunks:
        assert c.parent is not None
        seen.setdefault(c.parent.id, c.parent)
    return list(seen.values())


# --- chunking ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"chunk_size": 2000, "child_size": 400, "child_overlap": 40},
        {"chunk_size": 800, "child_size": 300},
        {"chunk_size": 500, "child_size": 120, "child_overlap": 0},
        {"parent_chunking": "paragraph"},
        {"join_pages": True},
    ],
)
def test_children_stay_inside_their_parent_and_sizes_hold(settings: dict[str, Any]) -> None:
    pc = chunker(**settings)
    chunk_size, child_size = pc.settings["chunk_size"], pc.settings["child_size"]
    chunks = chunk_pdf(long_doc(), pc)
    parents = parents_of(chunks)

    assert len(parents) > 1 and len(chunks) > len(parents)
    for c in chunks:
        assert c.parent is not None
        assert c.text == c.parent.text  # the model gets the parent
        assert c.embed_text in c.parent.text  # a child never crosses the parent border
        assert len(c.embed_text) <= child_size
        assert c.parent.page <= c.page <= c.page_end <= c.parent.page_end
    assert all(len(p.text) <= chunk_size for p in parents)


def test_children_cover_their_parent_in_order() -> None:
    chunks = chunk_pdf(long_doc(), chunker(chunk_size=1000, child_size=200, child_overlap=0))
    for parent in parents_of(chunks):
        children = [c.embed_text for c in chunks if c.parent == parent]
        position = 0
        for child in children:
            found = parent.text.find(child, position)
            assert found >= position
            position = found + len(child)
        assert " ".join(children) == " ".join(parent.text.split(" "))


def test_short_parent_has_one_child_equal_to_it() -> None:
    chunks = chunk_pdf(make_doc(Page(3, "A short page about brakes.")), chunker())
    assert len(chunks) == 1
    child = chunks[0]
    assert child.parent is not None
    assert child.embed_text == child.text == child.parent.text == "A short page about brakes."
    assert (child.id, child.parent.id, child.child_index) == ("abc:0.0", "abc:0", 0)
    assert (child.page, child.page_end, child.parent.page, child.parent.page_end) == (3, 3, 3, 3)


def test_ids_are_deterministic_and_linked() -> None:
    pc = chunker(chunk_size=1000, child_size=200)
    first, second = chunk_pdf(long_doc(), pc), chunk_pdf(long_doc(), pc)
    assert first == second

    parents = parents_of(first)
    assert [p.id for p in parents] == [f"abc:{i}" for i in range(len(parents))]
    for parent in parents:
        children = [c for c in first if c.parent == parent]
        assert [c.id for c in children] == [f"{parent.id}.{j}" for j in range(len(children))]
        assert [c.child_index for c in children] == list(range(len(children)))


def test_join_pages_gives_page_ranges() -> None:
    doc = make_doc(
        Page(1, "The mechanics check every wheel and"),
        Page(2, "every brake before a bicycle goes home. " + "Spokes are tensioned. " * 30),
    )
    chunks = chunk_pdf(doc, chunker(chunk_size=1000, child_size=100, join_pages=True))
    parent = chunks[0].parent
    assert parent is not None and (parent.page, parent.page_end) == (1, 2)
    assert (chunks[0].page, chunks[0].page_end) == (1, 2)  # "wheel and every brake"
    assert {(c.page, c.page_end) for c in chunks[1:]} == {(2, 2)}

    without = chunk_pdf(doc, chunker(chunk_size=1000, child_size=100))
    assert all(c.page == c.page_end for c in without)


def test_paragraph_parents() -> None:
    settings = chunk_settings(RAGConfig(chunking="parent_child", parent_chunking="paragraph"))
    doc = make_doc(Page(1, TOPICS))
    chunks = chunk_pdf(doc, make_chunker("parent_child", settings))
    expected = [c.text for c in chunk_pdf(doc, ParagraphChunker(settings))]
    assert [p.text for p in parents_of(chunks)] == expected == [BANANAS, ROCKETS, TRAINS]


def test_custom_children_are_checked() -> None:
    doc = make_doc(Page(1, "one two three"))
    parent = TextChunk("one two three", "one two three", 1, 1)

    class Bad:
        name = "bad"
        settings: dict[str, Any] = {}

        def __init__(self, pieces: list[TextChunk]) -> None:
            self.pieces = pieces

        def chunk(self, pages: Any) -> list[TextChunk]:
            return self.pieces

    for pieces in [
        [TextChunk("four", "one two three", 1, 1, parent)],  # not inside the parent
        [TextChunk("one", "something else", 1, 1, parent)],  # text is not the parent's
        [TextChunk("one", "one two three", 1, 1, parent), TextChunk("x", "x", 1, 1)],
    ]:
        with pytest.raises(ConfigError, match="bad"):
            chunk_pdf(doc, Bad(pieces))


# --- settings ---------------------------------------------------------------------


def test_defaults_when_only_the_method_is_chosen() -> None:
    settings = resolve(RAGConfig(chunking="parent_child"))
    chunk = settings.chunk
    assert (chunk.chunk_size, chunk.child_size, chunk.child_overlap, settings.top_k) == (
        800,
        300,
        30,
        4,
    )
    assert chunk.parent_chunking == "recursive"
    # The other methods keep theirs.
    other = resolve(RAGConfig(chunking="paragraph"))
    assert (other.chunk_size, other.top_k) == (800, 12)


def test_explicit_values_win() -> None:
    settings = resolve(
        RAGConfig(
            chunking="parent_child", chunk_size=1000, child_size=250, child_overlap=10, top_k=5
        )
    )
    assert (settings.chunk_size, settings.chunk.child_size, settings.top_k) == (1000, 250, 5)
    assert settings.chunk.child_overlap == 10
    # Unset children fit a small explicit chunk_size.
    small = resolve(RAGConfig(chunking="parent_child", chunk_size=300)).chunk
    assert (small.child_size, small.child_overlap) == (150, 15)


@pytest.mark.parametrize(
    "settings",
    [
        {"child_size": 2000},
        {"chunk_size": 800, "child_size": 900},
        {"child_size": 400, "child_overlap": 400},
        {"child_overlap": -1},
        {"child_size": 0},
        {"child_size": 1.5},
        {"child_size": True},
        {"parent_chunking": "paragraph_group"},
        {"parent_chunking": 3},
    ],
)
def test_invalid_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ConfigError):
        RAGConfig(chunking="parent_child", **settings)


def test_child_rules_only_apply_to_parent_child(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    RAGConfig(chunk_size=300)  # the child_size fallback does not get in the way
    with pytest.warns(UserWarning, match="child_size is ignored by chunking='recursive'"):
        ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunk_size=300, child_size=900))


@pytest.mark.parametrize(
    ("chunking", "settings", "ignored"),
    [
        ("recursive", {"group_size": 3}, ["group_size"]),
        (
            "recursive",
            {"min_chunk_chars": 10, "child_overlap": 5},
            ["min_chunk_chars", "child_overlap"],
        ),
        ("paragraph", {"chunk_overlap": 10}, ["chunk_overlap"]),
        ("paragraph_group", {"parent_chunking": "paragraph"}, ["parent_chunking"]),
        ("parent_child", {"group_size": 3}, ["group_size"]),
        ("parent_child", {"min_chunk_chars": 50}, ["min_chunk_chars"]),
        ("parent_child", {"parent_chunking": "paragraph", "chunk_overlap": 10}, ["chunk_overlap"]),
    ],
)
def test_irrelevant_settings_warn(
    chunking: str,
    settings: dict[str, Any],
    ignored: list[str],
    fake_llm: FakeChatModel,
    fake_embeddings: FakeEmbeddings,
) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking=chunking, **settings))
    messages = [str(w.message) for w in caught]
    assert messages == [f"{name} is ignored by chunking={chunking!r}" for name in ignored]
    assert all(w.filename == __file__ for w in caught)


def test_relevant_settings_do_not_warn(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunk_size=600, chunk_overlap=60))
        ChatboxRAG(
            fake_llm,
            fake_embeddings,
            RAGConfig(
                chunking="parent_child",
                chunk_size=1500,
                chunk_overlap=100,
                child_size=300,
                child_overlap=30,
                join_pages=True,
            ),
        )
        ChatboxRAG(
            fake_llm,
            fake_embeddings,
            RAGConfig(chunking="parent_child", parent_chunking="paragraph", min_chunk_chars=50),
        )


def test_settings_ignored_by_a_chunker_object(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    with pytest.warns(UserWarning, match="chunk_size is ignored by chunking=a Chunker object"):
        ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking=chunker(), chunk_size=900))


@pytest.mark.parametrize(("top_k", "warns"), [(2, False), (8, False), (9, True)])
def test_context_budget_warning_at_2000(
    top_k: int, warns: bool, fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    config = RAGConfig(chunking="parent_child", chunk_size=2000, top_k=top_k)
    # 6144 - 150 prompt - 256 answer = 5738 tokens; top_k x 2000 / 3 must fit.
    assert (math.ceil(top_k * 2000 / 3) > 5738) is warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ChatboxRAG(fake_llm, fake_embeddings, config)
    budget = [str(w.message) for w in caught if "x chunk_size" in str(w.message)]
    assert bool(budget) is warns
    if warns:
        assert "lower top_k or chunk_size" in budget[0]


# --- storage and retrieval -------------------------------------------------------------


@pytest.fixture
def store(fake_embeddings: FakeEmbeddings) -> ChromaStore:
    store = ChromaStore()
    chunks = chunk_pdf(make_doc(Page(1, TOPICS)), chunker(chunk_size=600, child_size=150))
    store.add(chunks, fake_embeddings.embed_documents([c.embed_text for c in chunks]))
    return store


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def test_only_children_are_embedded_and_parents_are_linked(store: ChromaStore) -> None:
    metadatas = store._collection.get(include=["metadatas"])["metadatas"] or []
    parent_ids = {p.id for p in store.parents()}
    assert parent_ids == {"abc:0", "abc:1", "abc:2"}
    assert len(metadatas) == store.count() > 3
    assert {str(m["parent_id"]) for m in metadatas} == parent_ids
    assert [p.text for p in store.parents()] == [BANANAS, ROCKETS, TRAINS]


def test_hits_are_grouped_by_parent_with_the_best_child_score(
    store: ChromaStore, fake_embeddings: FakeEmbeddings
) -> None:
    question = "bananas yellow sweet fruit"
    sources = retrieve_sources(store, fake_embeddings, question, k=3)

    assert [s.text for s in sources][0] == BANANAS
    assert len({s.text for s in sources}) == len(sources)  # one result per parent
    assert [s.score for s in sources] == sorted((s.score for s in sources), reverse=True)

    # Several children of the bananas parent match; its score is the best of them.
    children = [
        c for c in chunk_pdf(make_doc(Page(1, TOPICS)), chunker(chunk_size=600, child_size=150))
    ]
    banana_children = [c.embed_text for c in children if c.text == BANANAS]
    assert len(banana_children) > 1
    scores = {t: cosine(_embed(question), _embed(t)) for t in banana_children}
    assert sources[0].score == pytest.approx(max(scores.values()))
    assert sources[0].matched_text == max(scores, key=lambda t: scores[t])
    assert sources[0].matched_text in BANANAS
    assert (sources[0].page, sources[0].page_end) == (1, 1)


def test_top_k_counts_parents(store: ChromaStore, fake_embeddings: FakeEmbeddings) -> None:
    for k in (1, 2, 3, 10):
        sources = retrieve_sources(store, fake_embeddings, "rockets moon mission", k=k)
        assert len(sources) == min(k, 3)
        assert sources[0].text == ROCKETS


def test_min_score_uses_the_best_child_score(
    store: ChromaStore, fake_embeddings: FakeEmbeddings
) -> None:
    best = retrieve_sources(store, fake_embeddings, "trains rails station", k=2)[0].score

    def select(min_score: float) -> list[Any]:
        return select_sources(
            store, fake_embeddings, "trains rails station", k=2, min_score=min_score
        )

    assert [s.text for s in select(best)][0] == TRAINS
    assert select(best + 1e-6) == []


@pytest.fixture
def topics_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([[BANANAS], [ROCKETS], [TRAINS]]).write(path)
    return path


def test_chat_end_to_end(
    topics_pdf: Path, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    config = RAGConfig(chunking="parent_child", chunk_size=600, child_size=150, top_k=2)
    chat = ChatboxRAG(fake_llm, fake_embeddings, config)
    added = chat.add(topics_pdf)[0]
    assert added.n_chunks == chat._store.count() > 3  # n_chunks counts children

    answer = chat.ask("bananas yellow sweet")
    assert len(answer.sources) == 2  # top_k counts parents
    assert answer.sources[0].text == BANANAS
    assert answer.sources[0].matched_text in BANANAS
    prompt = fake_llm.prompts[0]
    assert prompt.count(BANANAS) == 1  # the parent is given once, not once per child

    assert chat._store.chunking_info() == {
        "name": "parent_child",
        "settings": {
            "chunk_size": 600,
            "child_size": 150,
            "child_overlap": 15,
            "parent_chunking": "recursive",
            "join_pages": False,
            "chunk_overlap": 60,
        },
    }


def test_defaults_are_recorded_with_the_index(
    fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking="parent_child"))
    info = chat._store.chunking_info()
    assert info is not None
    assert info["settings"] == {
        "chunk_size": 800,
        "child_size": 300,
        "child_overlap": 30,
        "parent_chunking": "recursive",
        "join_pages": False,
        "chunk_overlap": 80,
    }


def test_remove_and_replace_delete_parents_and_children(
    topics_pdf: Path, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel, tmp_path: Path
) -> None:
    config = RAGConfig(chunking="parent_child", chunk_size=600, child_size=150)
    chat = ChatboxRAG(fake_llm, fake_embeddings, config)
    chat.add(topics_pdf)
    old_hash = chat._store.documents()[0].file_hash

    # New content under the same name replaces the old parents too.
    make_pdf([[ROCKETS]]).write(topics_pdf)
    assert chat.add(topics_pdf)[0].status == "replaced"
    parents = chat._store.parents()
    assert parents and all(p.file_hash != old_hash for p in parents)
    assert [p.text for p in parents] == [ROCKETS]

    assert chat.remove("topics.pdf")
    assert chat._store.count() == 0
    assert chat._store.parents() == []
    assert not chat._store.has_parents()
