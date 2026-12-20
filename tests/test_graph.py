import os
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langsmith import run_trees, tracing_context
from langsmith import utils as langsmith_utils
from langsmith.run_helpers import get_tracing_context

from chatboxrag import Answer, ConfigError, RAGConfig, Source
from chatboxrag.chunking import Chunk
from chatboxrag.graph import NO_ANSWER_TEXT, answer_question, build_graph, stream_answer
from chatboxrag.prompts import BASE_RULE, check_template
from chatboxrag.store import ChromaStore
from conftest import FakeChatModel, FakeEmbeddings, StreamingFakeChatModel

CHUNKS = [
    Chunk(
        "fruit:0",
        "apples and pears grow on trees",
        "fruit.pdf",
        "fruit",
        1,
        1,
        "apples and pears grow on trees",
    ),
    Chunk(
        "fruit:1",
        "bananas are yellow {and} sweet",
        "fruit.pdf",
        "fruit",
        4,
        4,
        "bananas are yellow {and} sweet",
    ),
    Chunk(
        "space:0", "rockets fly to the moon", "space.pdf", "space", 2, 2, "rockets fly to the moon"
    ),
]
QUESTION = "are bananas yellow"


@pytest.fixture
def store(fake_embeddings: FakeEmbeddings) -> ChromaStore:
    store = ChromaStore()
    store.add(CHUNKS, fake_embeddings.embed_documents([c.text for c in CHUNKS]))
    return store


def test_answer_path_returns_reply_and_sources(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    answer = answer_question(build_graph(store, fake_embeddings, fake_llm, top_k=2), QUESTION)

    assert answer.text == "fake answer"
    assert len(answer.sources) == 2
    best = answer.sources[0]
    assert (best.file, best.page, best.text) == ("fruit.pdf", 4, CHUNKS[1].text)
    assert best.score >= answer.sources[1].score
    assert len(fake_llm.prompts) == 1


def test_prompt_holds_question_and_chunks_best_first(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    answer = answer_question(build_graph(store, fake_embeddings, fake_llm), QUESTION)

    prompt = fake_llm.prompts[0]
    context = "\n\n".join(source.text for source in answer.sources)
    assert f"<context>\n{context}\n</context>\n\nQuestion: {QUESTION}\nAnswer:" in prompt
    assert "{and}" in prompt


def test_question_is_embedded_unchanged(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    answer_question(build_graph(store, fake_embeddings, fake_llm), "q one")
    assert fake_embeddings.queries == ["q one"]


def test_no_hits_does_not_call_the_model(
    fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    answer = answer_question(build_graph(ChromaStore(), fake_embeddings, fake_llm), QUESTION)

    assert answer == Answer(text=NO_ANSWER_TEXT, sources=[])
    assert fake_llm.prompts == []


def test_min_score_boundary(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    def ask(min_score: float | None) -> Answer:
        graph = build_graph(store, fake_embeddings, fake_llm, min_score=min_score)
        return answer_question(graph, QUESTION)

    best = ask(None).sources[0].score
    fake_llm.prompts.clear()

    assert ask(best + 1e-3) == Answer(text=NO_ANSWER_TEXT, sources=[])
    assert fake_llm.prompts == []

    # Equal passes, and weaker chunks are still given to the model.
    sources: list[Source] = ask(best).sources
    assert len(sources) == 3
    assert sources[-1].score < best
    assert len(ask(best - 1e-3).sources) == 3
    assert len(fake_llm.prompts) == 2


def test_without_min_score_even_unrelated_questions_are_answered(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    answer = answer_question(build_graph(store, fake_embeddings, fake_llm), "zzz qqq")

    assert answer.text == "fake answer"
    assert len(fake_llm.prompts) == 1


def test_model_saying_it_does_not_know_keeps_sources(
    store: ChromaStore, fake_embeddings: FakeEmbeddings
) -> None:
    llm = FakeChatModel(reply=NO_ANSWER_TEXT)
    assert answer_question(build_graph(store, fake_embeddings, llm), QUESTION).sources


def test_files_filter(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    graph = build_graph(store, fake_embeddings, fake_llm)

    answer = answer_question(graph, QUESTION, files=["space.pdf"])
    assert [(s.file, s.page) for s in answer.sources] == [("space.pdf", 2)]

    fake_llm.prompts.clear()
    assert answer_question(graph, QUESTION, files=["missing.pdf"]).text == NO_ANSWER_TEXT
    assert answer_question(graph, QUESTION, files=[]).sources == []
    assert fake_llm.prompts == []


@pytest.mark.parametrize(
    "template",
    [
        "no fields",
        "{context}",
        "{context} {question} {other}",
        "{context} {question} {}",
        "{context.__class__} {question}",
        "{context!r} {question}",
        "{context} {question} {",
    ],
)
def test_bad_prompt_template(template: str) -> None:
    with pytest.raises(ConfigError, match="prompt_template"):
        check_template(template)
    with pytest.raises(ConfigError, match="prompt_template"):
        RAGConfig(prompt_template=template)


def test_custom_template_with_literal_braces(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    graph = build_graph(store, fake_embeddings, fake_llm, top_k=1)
    answer_question(graph, QUESTION, template="{{x}} {question}|{context}")
    context = f"<context>\n{CHUNKS[1].text}\n</context>"
    assert fake_llm.prompts == [f"{{x}} {QUESTION}|{context}"]


def test_rules_reach_ask_and_stream(store: ChromaStore, fake_embeddings: FakeEmbeddings) -> None:
    llm = StreamingFakeChatModel(reply="ok")
    graph = build_graph(store, fake_embeddings, llm, top_k=1)
    answer_question(graph, QUESTION, rules=["Rule A."])
    list(stream_answer(graph, QUESTION, rules=["Rule B."]))
    assert "1. Rule A." in llm.prompts[0]
    assert "1. Rule B." in llm.prompts[1]
    assert all(prompt.startswith(BASE_RULE) for prompt in llm.prompts)


@pytest.fixture
def trace_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Turn LangSmith tracing on, pointed at a local server that records requests."""
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("content-length") or 0))
            requests.append(f"{self.command} {self.path}")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_PATCH = do_POST

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in list(os.environ):
        if name.startswith(("LANGSMITH_", "LANGCHAIN_")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
    # LangSmith caches both its environment lookups and its client.
    langsmith_utils.get_env_var.cache_clear()
    monkeypatch.setattr(run_trees, "_CLIENT", None)
    yield requests
    server.shutdown()
    server.server_close()
    monkeypatch.undo()
    langsmith_utils.get_env_var.cache_clear()


def sent_runs(requests: list[str], wait: float) -> list[str]:
    """Run uploads received within ``wait`` seconds."""
    client = run_trees.get_cached_client()
    deadline = time.monotonic() + wait
    while True:
        client.flush()
        runs = [r for r in requests if r.startswith(("POST", "PATCH")) and "/runs" in r]
        if runs or time.monotonic() > deadline:
            return runs
        time.sleep(0.05)


def test_tracing_is_off_even_when_the_environment_enables_it(
    trace_server: list[str],
    store: ChromaStore,
    fake_embeddings: FakeEmbeddings,
    fake_llm: FakeChatModel,
) -> None:
    graph = build_graph(store, fake_embeddings, fake_llm)
    environment = dict(os.environ)

    answer_question(graph, QUESTION)
    with tracing_context(enabled=True):
        answer_question(graph, QUESTION)
        assert get_tracing_context()["enabled"] is True  # the caller's setting is restored

    assert sent_runs(trace_server, wait=1.5) == []
    assert dict(os.environ) == environment

    # Control: the same graph without the wrapper does send, so the check above can fail.
    graph.invoke(
        {
            "question": QUESTION,
            "files": None,
            "rules": [],
            "template": None,
            "history": [],
            "search_question": None,
            "rewrite": None,
            "sources": [],
            "route": None,
            "choose_route": None,
            "ask_tables": None,
            "table_reply": None,
            "answer": Answer("", []),
        }
    )
    assert sent_runs(trace_server, wait=15)


def test_tracing_is_off_for_streams(
    trace_server: list[str], store: ChromaStore, fake_embeddings: FakeEmbeddings
) -> None:
    graph = build_graph(store, fake_embeddings, StreamingFakeChatModel(reply="one two three"))

    with tracing_context(enabled=True):
        stream = stream_answer(graph, QUESTION)
        for _ in stream:
            # Between pieces the caller's own tracing setting must be intact.
            assert get_tracing_context()["enabled"] is True
        half_read = stream_answer(graph, QUESTION)
        next(iter(half_read))
        half_read.close()
        stream_answer(graph, QUESTION)  # never read
        assert get_tracing_context()["enabled"] is True
    list(stream_answer(graph, QUESTION))

    assert sent_runs(trace_server, wait=1.5) == []


@pytest.mark.parametrize("reply", ["", "  \n "])
def test_empty_answer_warns(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, reply: str
) -> None:
    graph = build_graph(store, fake_embeddings, FakeChatModel(reply=reply))
    with pytest.warns(UserWarning, match="empty answer.*max_tokens"):
        answer = answer_question(graph, QUESTION)
    assert answer.text == ""


def test_empty_streamed_answer_warns(store: ChromaStore, fake_embeddings: FakeEmbeddings) -> None:
    # A fake that streams no piece at all is refused by LangChain; Ollama always sends one.
    graph = build_graph(store, fake_embeddings, StreamingFakeChatModel(reply="\n"))
    with pytest.warns(UserWarning, match="empty answer"):
        assert "".join(stream_answer(graph, QUESTION)) == ""


@pytest.mark.filterwarnings("error")
def test_no_warning_for_a_real_answer_or_no_answer(
    store: ChromaStore, fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel
) -> None:
    assert answer_question(build_graph(store, fake_embeddings, fake_llm), QUESTION).text
    refused = build_graph(store, fake_embeddings, fake_llm, min_score=2.0)
    assert answer_question(refused, QUESTION).text == NO_ANSWER_TEXT
