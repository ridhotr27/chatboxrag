import logging
import runpy
import threading
from pathlib import Path

import pytest
from langchain_ollama import ChatOllama

from chatboxrag import (
    AddResult,
    ChatboxRAG,
    ConfigError,
    InvalidPDFError,
    PDFNotFoundError,
    RAGConfig,
)
from chatboxrag.config import resolve
from chatboxrag.graph import NO_ANSWER_TEXT
from chatboxrag.models import OllamaEmbedder
from conftest import FakeChatModel, FakeEmbeddings, StreamingFakeChatModel

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]

FRUIT = "bananas are yellow and sweet"
SPACE = "rockets fly to the moon"


def write_pdf(path: Path, *pages: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    make_pdf([[page] for page in pages]).write(path)
    return path


@pytest.fixture
def chat(fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings) -> ChatboxRAG:
    return ChatboxRAG(llm=fake_llm, embeddings=fake_embeddings)


@pytest.fixture
def fruit(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "fruit.pdf", "apples and pears grow on trees", FRUIT)


@pytest.fixture
def space(tmp_path: Path) -> Path:
    return write_pdf(tmp_path / "space.pdf", SPACE)


def test_ready_embeddings_object_gets_the_text_unchanged(
    chat: ChatboxRAG, fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    assert chat.add(fruit) == [AddResult("fruit.pdf", "added", 2, "fruit.pdf")]

    assert fake_embeddings.documents == ["apples and pears grow on trees", FRUIT]
    sources = chat.search("bananas yellow")
    assert (sources[0].file, sources[0].page, sources[0].text) == ("fruit.pdf", 2, FRUIT)
    assert fake_embeddings.queries == ["bananas yellow"]


def test_duplicate_add_is_skipped_without_embedding(
    chat: ChatboxRAG, fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    chat.add(str(fruit))
    embedded = len(fake_embeddings.documents)

    assert chat.add(fruit) == [AddResult("fruit.pdf", "skipped", 2, "fruit.pdf")]
    assert len(fake_embeddings.documents) == embedded
    assert len(chat.search("anything", k=10)) == 2


def test_same_content_under_another_name(chat: ChatboxRAG, fruit: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy.pdf"
    copy.write_bytes(fruit.read_bytes())

    results = chat.add([fruit, copy])

    assert [r.status for r in results] == ["added", "skipped"]
    assert results[1].indexed_as == "fruit.pdf"
    assert chat.documents == ["fruit.pdf"]


def test_new_content_replaces_the_older_version(chat: ChatboxRAG, fruit: Path, space: Path) -> None:
    chat.add([fruit, space])
    write_pdf(fruit, "mangoes ripen in summer")

    assert chat.add(fruit) == [AddResult("fruit.pdf", "replaced", 1, "fruit.pdf")]
    assert chat.documents == ["fruit.pdf", "space.pdf"]
    assert [s.text for s in chat.search("x", k=10, files="fruit.pdf")] == [
        "mangoes ripen in summer"
    ]


def test_old_content_moving_to_a_new_name_is_not_lost(
    chat: ChatboxRAG, fruit: Path, tmp_path: Path
) -> None:
    chat.add(fruit)
    renamed = tmp_path / "old_fruit.pdf"
    renamed.write_bytes(fruit.read_bytes())
    write_pdf(fruit, "mangoes ripen in summer")

    results = chat.add([fruit, renamed])

    assert [r.status for r in results] == ["replaced", "added"]
    assert chat.documents == ["fruit.pdf", "old_fruit.pdf"]
    assert len(chat.search("x", k=10, files="old_fruit.pdf")) == 2


def test_two_different_files_with_one_name(chat: ChatboxRAG, tmp_path: Path) -> None:
    first = write_pdf(tmp_path / "a" / "report.pdf", FRUIT)
    second = write_pdf(tmp_path / "b" / "report.pdf", SPACE)

    with pytest.raises(ConfigError, match="report.pdf"):
        chat.add([first, second])
    assert chat.documents == []


def test_add_folder(chat: ChatboxRAG, tmp_path: Path) -> None:
    write_pdf(tmp_path / "b.pdf", SPACE)
    write_pdf(tmp_path / "a.PDF", FRUIT)
    write_pdf(tmp_path / "sub" / "c.pdf", "nested")
    (tmp_path / "notes.txt").write_text("not a pdf")

    assert [r.file for r in chat.add(tmp_path)] == ["a.PDF", "b.pdf"]


def test_add_empty_folder_warns(
    chat: ChatboxRAG, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        assert chat.add(tmp_path) == []
    assert "no PDF files" in caplog.text


@pytest.mark.parametrize("error", [InvalidPDFError, PDFNotFoundError])
def test_one_bad_file_means_nothing_is_added(
    chat: ChatboxRAG, fruit: Path, tmp_path: Path, error: type[Exception]
) -> None:
    bad = tmp_path / "bad.pdf"
    if error is InvalidPDFError:
        bad.write_bytes(b"not a pdf")

    with pytest.raises(error):
        chat.add([fruit, bad])
    assert chat.documents == []


def test_embedding_failure_keeps_the_old_version(
    chat: ChatboxRAG,
    fake_embeddings: FakeEmbeddings,
    fruit: Path,
    space: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat.add(fruit)
    write_pdf(fruit, "mangoes ripen in summer")
    calls: list[int] = []

    def fail_on_second(texts: list[str]) -> list[list[float]]:
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("model went away")
        return FakeEmbeddings().embed_documents(texts)

    monkeypatch.setattr(fake_embeddings, "embed_documents", fail_on_second)
    monkeypatch.setattr("chatboxrag.recommend.EMBED_BATCH_SIZE", 1)  # one chunk per request

    with pytest.raises(ConnectionError):
        chat.add([fruit, space])
    assert chat.documents == ["fruit.pdf"]
    assert len(chat.search("x", k=10)) == 2


def test_ask_with_and_without_sources(
    chat: ChatboxRAG, fake_llm: FakeChatModel, fruit: Path
) -> None:
    empty = chat.ask("are bananas yellow")
    assert (empty.text, empty.sources) == (NO_ANSWER_TEXT, [])
    assert fake_llm.prompts == []

    chat.add(fruit)
    answer = chat.ask("are bananas yellow")
    assert answer.text == "fake answer"
    assert (answer.sources[0].file, answer.sources[0].page) == ("fruit.pdf", 2)


def test_files_filter(
    chat: ChatboxRAG, fruit: Path, space: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat.add([fruit, space])

    assert {s.file for s in chat.ask("bananas", files=["space.pdf"]).sources} == {"space.pdf"}
    assert {s.file for s in chat.search("bananas", files="space.pdf")} == {"space.pdf"}
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        assert chat.ask("bananas", files=["nope.pdf"]).text == NO_ANSWER_TEXT
    assert "not indexed: nope.pdf" in caplog.text


def test_search_does_not_call_the_model_or_apply_min_score(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(min_score=1.0, top_k=1))
    chat.add(fruit)

    assert len(chat.search("zzz")) == 1
    assert len(chat.search("zzz", k=2)) == 2
    assert chat.ask("zzz").text == NO_ANSWER_TEXT
    assert fake_llm.prompts == []


def test_documents_and_remove(chat: ChatboxRAG, fruit: Path, space: Path) -> None:
    chat.add([space, fruit])
    assert chat.documents == ["fruit.pdf", "space.pdf"]

    assert chat.remove("fruit.pdf") is True
    assert chat.remove("fruit.pdf") is False
    assert chat.documents == ["space.pdf"]
    assert {s.file for s in chat.search("bananas", k=10)} == {"space.pdf"}


def test_instances_do_not_share_documents(
    chat: ChatboxRAG, fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    chat.add(fruit)
    assert ChatboxRAG(fake_llm, fake_embeddings).documents == []


def test_chunk_settings_are_used(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunk_size=12))
    assert chat.add(fruit)[0].n_chunks > 2
    assert all(len(source.text) <= 12 for source in chat.search("x", k=20))


@pytest.mark.parametrize(
    "settings",
    [
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"chunk_size": 100, "chunk_overlap": 100},
        {"top_k": 0},
        {"min_score": 1.5},
        {"temperature": -0.1},
        {"num_ctx": 0},
        {"max_tokens": 0},
        {"chunk_size": 1.5},
        {"chunking": "nope"},
        {"chunking": 3},
        {"join_pages": "yes"},
        {"min_chunk_chars": -1},
        {"chunk_size": 100, "min_chunk_chars": 101},
        {"group_size": 0},
        {"overlap_paragraphs": 2},
        {"group_size": 3, "overlap_paragraphs": 3},
        {"overlap_sentences": -1},
        {"overlap_sentences": 1.0},
    ],
)
def test_invalid_config(settings: dict[str, float]) -> None:
    with pytest.raises(ConfigError):
        RAGConfig(**settings)  # type: ignore[arg-type]


def test_model_settings_with_injected_model_warn(
    fake_llm: FakeChatModel,
    fake_embeddings: FakeEmbeddings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(temperature=0.5, seed=1))
    assert "temperature, seed ignored" in caplog.text


def test_default_models_follow_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    built: dict[str, object] = {}

    def record_graph(store: object, embeddings: object, llm: object, **kwargs: object) -> None:
        built.update(embeddings=embeddings, llm=llm, **kwargs)

    monkeypatch.setattr("chatboxrag.chat.build_graph", record_graph)
    ChatboxRAG()

    llm, embeddings = built["llm"], built["embeddings"]
    assert isinstance(llm, ChatOllama)
    assert (llm.model, llm.temperature, llm.num_ctx, llm.num_predict, llm.keep_alive) == (
        "qwen2.5:7b",
        0,
        6144,
        256,
        1800,
    )
    assert llm.base_url == "http://127.0.0.1:11434"
    assert llm.reasoning is False  # thinking models would spend max_tokens on thinking
    assert isinstance(embeddings, OllamaEmbedder)
    assert (embeddings.model, embeddings.keep_alive) == ("nomic-embed-text", 1800)
    assert (built["top_k"], built["min_score"]) == (12, None)


def test_default_chunking_follows_the_spec(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings)
    assert chat._store.chunking_info() == {
        "name": "recursive",
        "settings": {"chunk_size": 800, "chunk_overlap": 80, "join_pages": False},
    }


@pytest.mark.parametrize(
    ("settings", "overlap", "min_chars"),
    [
        ({}, 80, 200),
        ({"chunk_size": 1400}, 80, 200),
        ({"chunk_size": 300}, 30, 200),
        ({"chunk_size": 50}, 5, 50),
    ],
)
def test_chunk_fallbacks_fit_chunk_size(
    settings: dict[str, int], overlap: int, min_chars: int
) -> None:
    resolved = resolve(RAGConfig(**settings)).chunk  # type: ignore[arg-type]
    assert (resolved.chunk_overlap, resolved.min_chunk_chars) == (overlap, min_chars)


@pytest.mark.parametrize("name", ["qwen2:0.5b", "openai:gpt", "ollama:", "ollama", "", "ollama: x"])
def test_bad_model_names(name: str) -> None:
    with pytest.raises(ConfigError, match="ollama"):
        ChatboxRAG(llm=name)
    with pytest.raises(ConfigError, match="ollama"):
        ChatboxRAG(embeddings=name)


@pytest.mark.parametrize("model", [FakeChatModel, StreamingFakeChatModel])
def test_stream_matches_ask(
    model: type[FakeChatModel], fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    llm = model(reply="  Bananas are\nyellow.  \n")
    chat = ChatboxRAG(llm, fake_embeddings)
    chat.add(fruit)
    expected = chat.ask("are bananas yellow")

    stream = chat.stream("are bananas yellow")
    assert stream.sources == expected.sources  # known before any text is read
    pieces = list(stream)

    assert all(isinstance(piece, str) and piece for piece in pieces)
    assert "".join(pieces) == expected.text == "Bananas are\nyellow."
    if model is StreamingFakeChatModel:
        assert len(pieces) == 3


def test_stream_delivers_text_while_the_model_is_still_running(
    fake_embeddings: FakeEmbeddings, fruit: Path
) -> None:
    llm = StreamingFakeChatModel(reply="one two three", gate=threading.Event())
    chat = ChatboxRAG(llm, fake_embeddings)
    chat.add(fruit)

    pieces = iter(chat.stream("bananas"))
    first = next(pieces)
    assert llm.gate is not None
    llm.gate.set()

    assert first == "one"
    assert "".join([first, *pieces]) == "one two three"
    assert llm.released_in_time == [True]


def test_stream_without_hits(chat: ChatboxRAG, fake_llm: FakeChatModel) -> None:
    stream = chat.stream("anything")

    assert stream.sources == []
    assert list(stream) == [NO_ANSWER_TEXT]
    assert fake_llm.prompts == []


def test_stream_can_only_be_iterated_once(chat: ChatboxRAG, fruit: Path) -> None:
    chat.add(fruit)
    stream = chat.stream("bananas")
    list(stream)
    with pytest.raises(RuntimeError, match="once"):
        list(stream)

    closed = chat.stream("bananas")
    closed.close()
    with pytest.raises(RuntimeError, match="once"):
        list(closed)


def test_stream_retrieval_errors_are_raised_by_the_call(
    chat: ChatboxRAG, fake_embeddings: FakeEmbeddings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(text: str) -> list[float]:
        raise ConnectionError("model went away")

    monkeypatch.setattr(fake_embeddings, "embed_query", fail)
    with pytest.raises(ConnectionError):
        chat.stream("anything")


def test_join_pages_keeps_page_end_through_the_store(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, tmp_path: Path
) -> None:
    path = write_pdf(
        tmp_path / "wheels.pdf",
        "The mechanics check every wheel and",
        "every brake before a bicycle goes home.",
    )
    config = RAGConfig(chunking="paragraph", join_pages=True, min_chunk_chars=0)
    chat = ChatboxRAG(fake_llm, fake_embeddings, config)
    chat.add(path)

    [source] = chat.search("wheel and every brake", k=1)
    assert (
        source.text == "The mechanics check every wheel and every brake before a bicycle goes home."
    )
    assert (source.page, source.page_end) == (1, 2)
    assert chat._store.chunking_info() == {
        "name": "paragraph",
        "settings": {
            "chunk_size": 800,
            "join_pages": True,
            "min_chunk_chars": 0,
            "overlap_sentences": 1,
        },
    }
