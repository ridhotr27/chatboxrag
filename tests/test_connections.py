"""``close()`` closes the connections to Ollama. A small local server stands in for Ollama."""

import gc
import json
import threading
import warnings
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from langchain_ollama import ChatOllama

from chatboxrag import ChatboxRAG, ConfigError, RAGConfig
from chatboxrag.models import make_client
from conftest import FakeEmbeddings

REAL_MAKE_CLIENT = make_client  # conftest replaces the one in the module
SAMPLE = Path(__file__).parent / "data" / "sample.pdf"
NAMES = ("chat-a:7b", "chat-b:7b", "nomic-embed-text:latest", "bge-m3:latest")


class OllamaHandler(BaseHTTPRequestHandler):
    """Answers like Ollama and keeps connections open."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, *lines: dict[str, Any]) -> None:
        body = "\n".join(map(json.dumps, lines)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        details = {"parameter_size": "7B", "family": "f"}
        self._send({"models": [{"model": n, "size": 1, "details": details} for n in NAMES]})

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            self._send({"model_info": {"x.context_length": 8192}})
        elif self.path == "/api/embed":
            self._send({"embeddings": [[1.0, 0.5, 0.25]] * len(request["input"])})
        else:
            message = {"role": "assistant", "content": "YES fine"}
            self._send(
                {"model": request["model"], "message": message, "done": False},
                {"model": request["model"], "message": {**message, "content": ""}, "done": True},
            )


@pytest.fixture
def url(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.setattr("chatboxrag.models.make_client", REAL_MAKE_CLIENT)
    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    thread.join()
    server.server_close()


def left_open(url: str, caught: list[warnings.WarningMessage]) -> list[str]:
    """The warnings about connections to this server."""
    port = url.rpartition(":")[2]
    texts = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]
    return [text for text in texts if f"raddr=('127.0.0.1', {port})" in text]


def test_close_leaves_no_connection_open(url: str) -> None:
    gc.collect()  # so that nothing of an earlier test is counted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chat = ChatboxRAG("ollama:chat-a:7b", "ollama:nomic-embed-text", base_url=url)
        chat.add(SAMPLE)
        assert chat.ask("q").text == "YES fine"
        chat.configure(llm="ollama:chat-b:7b")
        assert "".join(chat.stream("q")) == "YES fine"
        chat.configure(embeddings="ollama:bge-m3")
        chat.reindex()
        question = {"question": "q", "answer": "something else"}
        chat.evaluate([question], answers=True, judge_llm="ollama:chat-a:7b")
        chat.compare([question], [RAGConfig(embeddings="ollama:nomic-embed-text"), RAGConfig()])
        chat.close()
        chat.close()  # twice is fine
        with pytest.raises(ConfigError, match="closed"):
            chat.ask("q")
        del chat
        gc.collect()
    assert left_open(url, caught) == []


def test_the_warning_is_noticed_without_close(url: str) -> None:
    """Control: the test above can fail."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chat = ChatboxRAG("ollama:chat-a:7b", FakeEmbeddings(), base_url=url)
        chat.add(SAMPLE)
        chat.ask("q")
        del chat
        gc.collect()
    assert left_open(url, caught)


def test_a_model_object_of_the_caller_stays_open(url: str) -> None:
    model = ChatOllama(model="chat-a:7b", base_url=url)
    with ChatboxRAG(model, FakeEmbeddings()) as chat:
        chat.add(SAMPLE)
        chat.ask("q")
    assert model.invoke("still works").text == "YES fine"
    model._client.close()
