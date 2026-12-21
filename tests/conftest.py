"""Shared pytest fixtures."""

import re
import threading
import zlib
from collections.abc import Callable, Iterator, Sequence

import ollama
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from chatboxrag.hardware import Hardware
from chatboxrag.history import HistoryStore

DIMENSION = 256


@pytest.fixture(autouse=True)
def close_histories(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Close every history a test opened: Python 3.13 warns about the ones left open.

    The warning comes whenever Python cleans up, so it could land in a later, unrelated test.
    """
    opened: list[HistoryStore] = []
    create = HistoryStore.__init__

    def remember(self: HistoryStore, *args: object, **kwargs: object) -> None:
        create(self, *args, **kwargs)  # type: ignore[arg-type]
        opened.append(self)

    monkeypatch.setattr(HistoryStore, "__init__", remember)
    yield
    for store in opened:
        store.close()


def _embed(text: str) -> list[float]:
    """Deterministic word-count vector: texts sharing words point the same way."""
    vector = [0.0] * DIMENSION
    for word in re.findall(r"\w+", text.casefold()):
        vector[zlib.crc32(word.encode()) % DIMENSION] += 1.0
    return vector


class FakeEmbeddings(Embeddings):
    """LangChain interface over ``_embed``; remembers what it was given."""

    def __init__(self) -> None:
        self.queries: list[str] = []
        self.documents: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [_embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return _embed(text)


class FakeChatModel(BaseChatModel):
    """Always gives the same reply and records every prompt."""

    reply: str = "fake answer"
    prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        self.prompts.append("\n".join(str(message.content) for message in messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


class StreamingFakeChatModel(FakeChatModel):
    """Sends its reply word by word.

    With ``gate`` set, it waits after the first piece until the test releases it,
    which only works if pieces really reach the caller while the model runs.
    """

    gate: threading.Event | None = None
    released_in_time: list[bool] = Field(default_factory=list)

    def _stream(
        self, messages: list[BaseMessage], *args: object, **kwargs: object
    ) -> Iterator[ChatGenerationChunk]:
        self.prompts.append("\n".join(str(message.content) for message in messages))
        for number, piece in enumerate(re.findall(r"\s+|\S+", self.reply)):
            if number == 1 and self.gate is not None:
                self.released_in_time.append(self.gate.wait(timeout=5))
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            run_manager = kwargs.get("run_manager") or (args[1] if len(args) > 1 else None)
            if isinstance(run_manager, CallbackManagerForLLMRun):
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


class FakeOllama:
    """Stands in for ``ollama.Client``: list, show, ps and embed.

    ``models`` maps a listed name to its parameter size; ``loaded`` maps a loaded one to
    its size and the part in GPU memory (``None``: not reported). Set ``down`` to make the
    server unreachable, or ``embed_error`` to make embedding fail.
    """

    def __init__(self) -> None:
        self.models: dict[str, str] = {
            "nomic-embed-text:latest": "137M",
            "qwen2.5:7b": "7.6B",
            "qwen2:0.5b": "494.03M",
        }
        self.loaded: dict[str, tuple[int, int | None]] = {}
        self.down = False
        self.context_length: int | None = 2048
        self.embed_error: Exception | None = None
        self.calls: list[str] = []
        self.embedded: list[dict[str, object]] = []
        self.urls: list[str] = []

    def _call(self, name: str) -> None:
        self.calls.append(name)
        if self.down:
            raise ConnectionError("Failed to connect to Ollama.")

    def close(self) -> None:
        self.calls.append("close")

    def _require(self, model: str) -> None:
        if model not in self.models and f"{model}:latest" not in self.models:
            raise ollama.ResponseError(f"model '{model}' not found", 404)

    def list(self) -> ollama.ListResponse:
        self._call("list")
        entries = [
            {"model": name, "size": 1000, "details": {"family": "f", "parameter_size": size}}
            for name, size in self.models.items()
        ]
        return ollama.ListResponse.model_validate({"models": entries})

    def show(self, model: str) -> ollama.ShowResponse:
        self._call("show")
        self._require(model)
        info = {} if self.context_length is None else {"x.context_length": self.context_length}
        return ollama.ShowResponse.model_validate({"model_info": info})

    def ps(self) -> ollama.ProcessResponse:
        self._call("ps")
        entries = [
            {"model": name, "size": size, "size_vram": vram}
            for name, (size, vram) in self.loaded.items()
        ]
        return ollama.ProcessResponse.model_validate({"models": entries})

    def embed(self, model: str, input: Sequence[str], **kwargs: object) -> ollama.EmbedResponse:
        self._call("embed")
        self._require(model)
        if self.embed_error:
            raise self.embed_error
        self.embedded.append({"model": model, "input": input, **kwargs})
        return ollama.EmbedResponse(embeddings=[_embed(text) for text in input])


@pytest.fixture(autouse=True)
def fake_ollama(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> FakeOllama:
    """No normal test can reach a real Ollama through the library."""
    fake = FakeOllama()
    if request.node.get_closest_marker("ollama") is None:

        def make_client(url: str, timeout: float | None = None) -> FakeOllama:
            fake.urls.append(url)
            return fake

        monkeypatch.setattr("chatboxrag.models.make_client", make_client)
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    return fake


@pytest.fixture(autouse=True)
def fake_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test depends on the computer it runs on."""
    computer = Hardware(16_000_000_000, 8, "test")
    monkeypatch.setattr("chatboxrag.chat.read_hardware", lambda: computer)


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def fake_llm() -> FakeChatModel:
    return FakeChatModel()


@pytest.fixture
def fake_embed() -> Callable[[str], list[float]]:
    return _embed
