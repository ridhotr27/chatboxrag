import logging
import runpy
from collections.abc import Iterator
from pathlib import Path

import httpx
import ollama
import pytest
from langchain_ollama import ChatOllama

import chatboxrag
from chatboxrag import (
    ChatboxRAG,
    ChatboxRAGError,
    ConfigError,
    ModelError,
    ModelNotInstalledError,
    OllamaUnreachableError,
    RAGConfig,
    installed_models,
)
from chatboxrag import models as m
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "doc.pdf"
    make_pdf([["bananas are yellow"]]).write(path)
    return path


class FakeServer:
    """Replaces the HTTP client inside a real ``ChatOllama``."""

    def __init__(self, *pieces: str, error: Exception | None = None) -> None:
        self.pieces = pieces
        self.error = error

    def chat(self, **kwargs: object) -> Iterator[dict[str, object]]:
        for piece in self.pieces:
            yield {"model": "m", "message": {"role": "assistant", "content": piece}, "done": False}
        if self.error:
            raise self.error
        yield {
            "model": "m",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
        }


def use_server(monkeypatch: pytest.MonkeyPatch, server: FakeServer) -> None:
    monkeypatch.setattr(
        ChatOllama,
        "_create_chat_stream",
        lambda self, messages, stop=None, **kwargs: server.chat(),
    )


# --- names -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("ollama:qwen2:0.5b", "qwen2:0.5b"),
        ("ollama:nomic-embed-text", "nomic-embed-text"),
        ("ollama:hf.co/user/repo:Q4", "hf.co/user/repo:Q4"),
        ("ollama:host:5000/model:7b", "host:5000/model:7b"),
    ],
)
def test_parse_model_name(name: str, model: str) -> None:
    assert m.parse_model_name(name) == model


def test_two_tags_are_rejected_with_a_hint() -> None:
    with pytest.raises(ConfigError, match=r"Did you mean 'ollama:qwen2:0\.5b'"):
        ChatboxRAG(llm="ollama:qwen2:0.5b:latest")


@pytest.mark.parametrize("name", ["ollama:gpt-oss:120b-cloud", "ollama:glm:cloud"])
def test_cloud_models_are_rejected(name: str) -> None:
    with pytest.raises(ConfigError, match="cloud"):
        ChatboxRAG(llm=name)
    with pytest.raises(ConfigError, match="cloud"):
        ChatboxRAG(embeddings=name)


@pytest.mark.parametrize("name", ["ollama:a:", "ollama::b", "ollama:a b"])
def test_malformed_names(name: str, fake_ollama: FakeOllama) -> None:
    with pytest.raises(ConfigError):
        ChatboxRAG(llm=name)
    assert fake_ollama.calls == []  # rejected before anything is contacted


def test_missing_tag_means_latest() -> None:
    assert m.normalize("nomic-embed-text") == m.normalize("Nomic-Embed-Text:latest")
    assert m.normalize("qwen2:0.5b") != m.normalize("qwen2")


@pytest.mark.parametrize(
    ("typo", "expected"),
    [
        ("lama1.1:99999b", "llama3.2:1b"),
        ("qwen2:7b", "qwen2:0.5b"),
        ("nomic-embed-txt", "nomic-embed-text:latest"),
        ("zzzzzz", None),
    ],
)
def test_suggestions(typo: str, expected: str | None) -> None:
    installed = ["llama3.2:1b", "qwen2:0.5b", "nomic-embed-text:latest"]
    assert m.suggest(typo, installed) == expected


# --- size ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("parameter_size", "expected"),
    [
        ("494.03M", "tiny"),
        ("1.9B", "tiny"),
        ("2B", "small"),
        ("4.9B", "small"),
        ("5B", "medium"),
        ("10B", "medium"),
        ("10.1B", "large"),
        ("70.6B", "large"),
    ],
)
def test_size_class_thresholds(parameter_size: str, expected: str) -> None:
    assert m.size_class("model", parameter_size) == expected


def test_size_class_sources_in_order() -> None:
    assert m.size_class("x:7b", "494M", "large") == "large"
    assert m.size_class("x:70b", "494M") == "tiny"
    assert m.size_class("x:7b-instruct", None) == "medium"
    assert m.size_class("x:latest", "not a size") == "small"


def test_installed_models(fake_ollama: FakeOllama) -> None:
    fake_ollama.models = {"big:latest": "70B", "a:1b": ""}
    listed = installed_models()

    assert [(i.name, i.size_class, i.size_bytes) for i in listed] == [
        ("a:1b", "tiny", 1000),
        ("big:latest", "large", 1000),
    ]


def test_installed_models_when_down(fake_ollama: FakeOllama) -> None:
    fake_ollama.down = True
    with pytest.raises(OllamaUnreachableError, match="127.0.0.1:11434"):
        installed_models()


# --- server address --------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "url"),
    [
        (None, "http://127.0.0.1:11434"),
        ("http://box:9999/", "http://box:9999"),
        ("box:1234", "http://box:1234"),
        ("box", "http://box:11434"),
        (":8080", "http://127.0.0.1:8080"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("https://example.org/ollama/", "https://example.org:443/ollama"),
        ("[::1]:11434", "http://[::1]:11434"),
    ],
)
def test_resolve_url(given: str | None, url: str) -> None:
    assert m.resolve_url(given) == url


def test_url_precedence(monkeypatch: pytest.MonkeyPatch, fake_ollama: FakeOllama) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "env-host:1")
    ChatboxRAG(base_url="http://localhost:2")
    assert set(fake_ollama.urls) == {"http://localhost:2"}

    fake_ollama.urls.clear()
    ChatboxRAG()
    assert set(fake_ollama.urls) == {"http://env-host:1"}


@pytest.mark.parametrize("bad", ["", "ftp://x", "http://x:notaport", "http://x?y=1"])
def test_invalid_url(bad: str) -> None:
    with pytest.raises(ConfigError, match="address"):
        ChatboxRAG(base_url=bad)


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:1", True),
        ("http://127.0.0.1:1", True),
        ("http://[::1]:1", True),
        ("http://192.168.1.5:1", False),
        ("http://127.0.0.1.example.org:1", False),
    ],
)
def test_is_local(url: str, local: bool) -> None:
    assert m.is_local(url) is local


def test_remote_server_warns_and_hides_credentials(
    caplog: pytest.LogCaptureFixture, fake_ollama: FakeOllama
) -> None:
    fake_ollama.down = True
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        chat = ChatboxRAG(base_url="http://user:hunter2@gpu-box:11434")

    assert "not on this machine" in caplog.text
    assert "hunter2" not in caplog.text + str(chat.check())


def test_local_server_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        ChatboxRAG()
    assert caplog.text == ""


def test_real_client_ignores_proxies_for_local_servers_only() -> None:
    real = runpy.run_path(m.__file__)["make_client"]
    assert real("http://127.0.0.1:1")._client.trust_env is False
    assert real("http://gpu-box:1")._client.trust_env is True


# --- startup, check() and calls -------------------------------------------


def test_missing_models_warn_but_do_not_fail(
    fake_ollama: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    fake_ollama.models = {"llama3.2:1b": "1B"}
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        chat = ChatboxRAG()

    assert "ollama pull qwen2.5:7b" in caplog.text
    assert "ollama pull nomic-embed-text" in caplog.text
    assert chat.documents == []
    assert chat.remove("x.pdf") is False


@pytest.mark.parametrize("method", ["add", "ask", "stream", "search"])
def test_calls_raise_when_the_embedding_model_is_missing(
    method: str, fake_ollama: FakeOllama, pdf: Path
) -> None:
    del fake_ollama.models["nomic-embed-text:latest"]
    chat = ChatboxRAG()
    with pytest.raises(ModelNotInstalledError, match="ollama pull nomic-embed-text"):
        getattr(chat, method)(pdf if method == "add" else "question")
    assert "embed" not in fake_ollama.calls


def test_missing_llm_blocks_only_answering(fake_ollama: FakeOllama, pdf: Path) -> None:
    del fake_ollama.models["qwen2.5:7b"]
    chat = ChatboxRAG()

    chat.add(pdf)
    assert chat.search("bananas")
    for method in (chat.ask, chat.stream):
        with pytest.raises(ModelNotInstalledError, match=r"ollama pull qwen2\.5:7b"):
            method("question")


@pytest.mark.parametrize("method", ["add", "ask", "stream", "search"])
def test_calls_raise_when_ollama_is_down(method: str, fake_ollama: FakeOllama, pdf: Path) -> None:
    fake_ollama.down = True
    chat = ChatboxRAG()

    with pytest.raises(OllamaUnreachableError, match="could not be checked") as caught:
        getattr(chat, method)(pdf if method == "add" else "question")
    assert "is not installed in Ollama" not in str(caught.value)
    assert "ollama pull" in str(caught.value)


def test_recovers_once_the_model_appears(fake_ollama: FakeOllama, pdf: Path) -> None:
    fake_ollama.down = True
    chat = ChatboxRAG()
    with pytest.raises(OllamaUnreachableError):
        chat.add(pdf)

    fake_ollama.down = False
    chat.add(pdf)
    fake_ollama.calls.clear()
    chat.search("bananas")
    assert fake_ollama.calls == ["embed"]  # healthy: no more checks


def test_server_going_down_later_gives_a_typed_error(fake_ollama: FakeOllama, pdf: Path) -> None:
    chat = ChatboxRAG()
    chat.add(pdf)
    fake_ollama.down = True
    for call in (chat.search, chat.ask, chat.stream):
        with pytest.raises(OllamaUnreachableError):
            call("bananas")


def test_check_all_good() -> None:
    result = ChatboxRAG().check()

    assert result.ok and result.server_reachable
    assert (result.llm.installed, result.llm.size_class) == (True, "medium")
    assert result.embeddings.installed and result.embeddings.size_class is None
    assert "LLM qwen2.5:7b: installed, 7.6B, medium" in str(result)


def test_check_with_problems(fake_ollama: FakeOllama) -> None:
    del fake_ollama.models["qwen2.5:7b"]
    chat = ChatboxRAG()
    result = chat.check()
    assert (result.ok, result.llm.installed, result.embeddings.installed) == (False, False, True)

    fake_ollama.down = True
    result = chat.check()
    assert (result.ok, result.server_reachable, result.llm.installed) == (False, False, None)


def test_size_override(fake_ollama: FakeOllama) -> None:
    chat = ChatboxRAG(config=RAGConfig(llm_size_class="large"))
    assert chat.check().llm.size_class == "large"


def test_bigger_model_needs_no_extra_settings(fake_ollama: FakeOllama) -> None:
    fake_ollama.models["llama3.3:70b"] = "70.6B"
    result = ChatboxRAG(llm="ollama:llama3.3:70b").check()
    assert result.ok and result.llm.size_class == "large"


@pytest.mark.parametrize("settings", [{"keep_alive": -2}, {"keep_alive": 1.5},
                                      {"llm_size_class": "huge"}])  # fmt: skip
def test_invalid_new_settings(settings: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        RAGConfig(**settings)  # type: ignore[arg-type]


def test_ready_objects_are_not_checked_and_errors_pass_through(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    embeddings = FakeEmbeddings()
    chat = ChatboxRAG(FakeChatModel(), embeddings)
    result = chat.check()
    assert result.ok and result.server_reachable is None
    assert fake_ollama.calls == []

    def fail(text: str) -> list[float]:
        raise ConnectionError("their own error")

    monkeypatch.setattr(embeddings, "embed_query", fail)
    with pytest.raises(ConnectionError, match="their own error") as caught:
        chat.search("q")
    assert not isinstance(caught.value, ChatboxRAGError)


# --- embedder --------------------------------------------------------------


def test_embedder_request(fake_ollama: FakeOllama, pdf: Path) -> None:
    chat = ChatboxRAG(config=RAGConfig(keep_alive=-1))
    chat.add(pdf)
    sources = chat.search("yellow")

    documents, query = fake_ollama.embedded
    assert documents["input"] == ["search_document: bananas are yellow"]
    assert query["input"] == ["search_query: yellow"]
    assert sources[0].text == "bananas are yellow"  # stored without the prefix
    for request in (documents, query):
        assert request["truncate"] is False
        assert request["options"] == {"num_ctx": 2048}
        assert request["keep_alive"] == -1
    assert fake_ollama.calls.count("show") == 1


def test_other_embedding_models_get_no_prefix(fake_ollama: FakeOllama, pdf: Path) -> None:
    fake_ollama.models["bge-m3:latest"] = "567M"
    fake_ollama.context_length = None
    chat = ChatboxRAG(embeddings="ollama:bge-m3")
    chat.add(pdf)
    chat.search("yellow")

    assert [r["input"] for r in fake_ollama.embedded] == [["bananas are yellow"], ["yellow"]]
    assert fake_ollama.embedded[0]["options"] is None


@pytest.mark.parametrize("name", ["qwen3-embedding", "qwen3-embedding:4b"])
def test_qwen3_embedding_gets_a_query_instruction(
    fake_ollama: FakeOllama, pdf: Path, name: str
) -> None:
    fake_ollama.models[name if ":" in name else name + ":latest"] = "4B"
    fake_ollama.context_length = None
    chat = ChatboxRAG(embeddings=f"ollama:{name}")
    chat.add(pdf)
    sources = chat.search("yellow")

    documents, query = (r["input"] for r in fake_ollama.embedded)
    assert documents == ["bananas are yellow"]  # chunks get no instruction
    assert query == [
        "Instruct: Given a question about a document, retrieve passages that answer the "
        "question\nQuery: yellow"
    ]
    assert sources[0].text == "bananas are yellow"


@pytest.mark.filterwarnings("ignore:top_k .* x chunk_size")  # budget warning: other tests
@pytest.mark.parametrize(("chunk_size", "warns"), [(6144, False), (6145, True)])
def test_chunk_size_warning(chunk_size: int, warns: bool, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        ChatboxRAG(config=RAGConfig(chunk_size=chunk_size))
    assert ("may not fit" in caplog.text) is warns


@pytest.mark.filterwarnings("ignore:top_k .* x chunk_size")  # budget warning: other tests
def test_chunk_size_warning_is_given_later_if_ollama_was_down(
    fake_ollama: FakeOllama, pdf: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake_ollama.down = True
    chat = ChatboxRAG(config=RAGConfig(chunk_size=9000))
    fake_ollama.down = False
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        chat.add(pdf)
        chat.add(pdf)
    assert caplog.text.count("may not fit") == 1


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionError("refused"), OllamaUnreachableError),
        (httpx.ReadTimeout("slow"), OllamaUnreachableError),
        (ollama.ResponseError("model 'nomic-embed-text' not found", 404), ModelNotInstalledError),
        (ollama.ResponseError("the input length exceeds the context length", 400), ConfigError),
        (ollama.ResponseError("out of memory", 500), ModelError),
        (ollama.ResponseError("404 page not found", 404), ModelError),
    ],
)
def test_embedding_errors_are_typed(
    error: Exception,
    expected: type[Exception],
    fake_ollama: FakeOllama,
    pdf: Path,
) -> None:
    chat = ChatboxRAG()
    fake_ollama.embed_error = error
    with pytest.raises(expected):
        chat.add(pdf)
    assert chat.documents == []


# --- chat model errors, through the real graph -----------------------------


def ready_chat(pdf: Path) -> ChatboxRAG:
    chat = ChatboxRAG()
    chat.add(pdf)
    return chat


def test_answer_through_the_real_chat_class(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    use_server(monkeypatch, FakeServer("Yellow", "."))
    chat = ready_chat(pdf)

    assert chat.ask("colour?").text == "Yellow."
    assert list(chat.stream("colour?")) == ["Yellow", "."]


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ConnectionError("refused"), OllamaUnreachableError),
        (httpx.ConnectError("refused"), OllamaUnreachableError),
        (httpx.RemoteProtocolError("cut off"), OllamaUnreachableError),
        (ollama.ResponseError("model 'qwen2:0.5b' not found", 404), ModelNotInstalledError),
        (ollama.ResponseError("out of memory"), ModelError),
    ],
)
def test_chat_errors_are_typed_for_ask_and_stream(
    error: Exception,
    expected: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    pdf: Path,
) -> None:
    use_server(monkeypatch, FakeServer(error=error))
    chat = ready_chat(pdf)

    with pytest.raises(expected):
        chat.ask("colour?")
    with pytest.raises(expected):
        list(chat.stream("colour?"))


def test_error_in_the_middle_of_a_stream(monkeypatch: pytest.MonkeyPatch, pdf: Path) -> None:
    use_server(monkeypatch, FakeServer("Yel", error=httpx.ReadError("broken")))
    chat = ready_chat(pdf)

    pieces = iter(chat.stream("colour?"))
    assert next(pieces) == "Yel"
    with pytest.raises(OllamaUnreachableError):
        list(pieces)


def test_public_exports() -> None:
    names = {"CheckResult", "ModelError", "ModelInfo", "ModelStatus", "installed_models"}
    assert names <= set(chatboxrag.__all__)
