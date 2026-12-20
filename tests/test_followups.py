"""Slice 14: follow-up questions (rewrite, fallback, history in the prompt) and .rag history."""

import hashlib
import json
import logging
import runpy
import warnings
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from chatboxrag import (
    ChatboxRAG,
    ConfigError,
    HistoryError,
    IndexFormatError,
    ModelError,
    OllamaUnreachableError,
    RAGConfig,
    Route,
    Turn,
    TurnSource,
    inspect_index,
)
from chatboxrag.prompts import (
    HISTORY_RULE,
    REWRITE_EXAMPLE,
    REWRITE_RULE,
    build_prompt,
    check_rewrite,
    fence_history,
    history_pairs,
    same_question,
)
from chatboxrag.types import Source
from conftest import FakeChatModel, FakeEmbeddings, StreamingFakeChatModel

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]
FIRST = "What colour are bananas?"
FOLLOW_UP = "and rockets?"
REWRITE = "What do rockets do?"
NOW = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)


class RewritingModel(FakeChatModel):
    """Gives ``rewrite`` (or raises it) when asked to rewrite, else the usual reply."""

    rewrite: Any = REWRITE
    rewrites: list[str] = Field(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        prompt = str(messages[-1].content)
        if not prompt.startswith(REWRITE_RULE):
            return super()._generate(messages, *args, **kwargs)
        self.rewrites.append(prompt)
        if isinstance(self.rewrite, Exception):
            raise self.rewrite
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.rewrite))])


class StreamingRewriter(StreamingFakeChatModel):
    """Streams the rewrite too, so its pieces could leak into the answer."""

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        if str(messages[-1].content).startswith(REWRITE_RULE):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=REWRITE))])
        return super()._generate(messages, *args, **kwargs)

    def _stream(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> Any:
        answer = self.reply
        if str(messages[-1].content).startswith(REWRITE_RULE):
            self.reply = REWRITE
        try:
            yield from super()._stream(messages, *args, **kwargs)
        finally:
            self.reply = answer


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([["Bananas are yellow and sweet."], ["Rockets fly to the moon."]]).write(path)
    return path


def make_chat(pdf: Path | None, llm: FakeChatModel | None = None, **config: Any) -> ChatboxRAG:
    config.setdefault("history", True)
    chat = ChatboxRAG(llm or RewritingModel(), FakeEmbeddings(), RAGConfig(**config))
    if pdf is not None:
        chat.add(pdf)
    return chat


@pytest.fixture
def chat(pdf: Path) -> ChatboxRAG:
    return make_chat(pdf)


def model(chat: ChatboxRAG) -> RewritingModel:
    assert isinstance(chat._llm, RewritingModel)
    return chat._llm


def searched(chat: ChatboxRAG) -> list[str]:
    assert isinstance(chat._embeddings, FakeEmbeddings)
    return chat._embeddings.queries


def turn(number: int, question: str, answer: str, session: str = "s") -> Turn:
    return Turn(session, number, question, answer, NOW, [], "m")


# --- rewriting ------------------------------------------------------------------------


def test_a_follow_up_is_rewritten_for_search_only(chat: ChatboxRAG) -> None:
    first = chat.ask(FIRST)
    assert first.search_question is None and model(chat).rewrites == []
    answer = chat.ask(FOLLOW_UP)
    assert searched(chat) == [FIRST, REWRITE]
    assert answer.search_question == REWRITE and answer.sources[0].page == 2
    (asked,) = model(chat).rewrites
    assert asked == (
        f"{REWRITE_RULE}\n\nExample:\n"
        "Earlier question: How much does a hotel room in Paris cost?\n"
        "Last question: and with breakfast?\n"
        "Question: How much does a hotel room in Paris with breakfast cost?\n\n"
        f"<history>\nQ: {FIRST}\nA: fake answer\n</history>\n\n"
        f"Last question: {FOLLOW_UP}\nQuestion:"
    )
    prompt = model(chat).prompts[-1]
    assert f"Question: {FOLLOW_UP}\nAnswer:" in prompt and REWRITE not in prompt
    assert [t.question for t in chat.history()] == [FIRST, FOLLOW_UP]  # stored as asked


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "  \n ",
        "What do rockets do?\nThey fly.",
        "x" * 201,
        "I don't know based on the document.",
        FOLLOW_UP,
        "  AND   Rockets ",
        '"And rockets?!"',
        REWRITE_EXAMPLE,
        ModelError("out of memory"),
        ValueError("from a ready object"),
    ],
    ids=[
        "empty",
        "blank",
        "lines",
        "long",
        "refusal",
        "same",
        "case",
        "quoted",
        "example",
        "model-error",
        "other-error",
    ],
)
def test_a_bad_rewrite_falls_back(
    chat: ChatboxRAG, bad: object, caplog: pytest.LogCaptureFixture
) -> None:
    chat.ask(FIRST)
    model(chat).rewrite = bad
    with caplog.at_level(logging.INFO, "chatboxrag"):
        answer = chat.ask(FOLLOW_UP)
    assert answer.search_question == searched(chat)[-1] == f"{FIRST} {FOLLOW_UP}"
    assert answer.text == "fake answer"
    assert "no usable rewrite" in caplog.text and "bananas" not in caplog.text


@pytest.mark.parametrize(
    ("one", "two", "same"),
    [
        ("And in 2023?", "and  in\n2023", True),
        ("Why?", "why ...", True),
        ("なぜ？", "なぜ", True),
        ("What is C?", "What is C++?", False),
        ("What is C?", "What is C#?", False),
        ("Is it 50?", "Is it 50%?", False),
        ("and rockets?", "What do rockets do?", False),
        ("a, b?", "a b?", False),
    ],
)
def test_same_question(one: str, two: str, same: bool) -> None:
    assert same_question(one, two) is same


def test_an_unchanged_rewrite_falls_back_when_streaming(chat: ChatboxRAG) -> None:
    chat.ask(FIRST)
    model(chat).rewrite = FOLLOW_UP
    stream = chat.stream(FOLLOW_UP)
    assert stream.search_question == f"{FIRST} {FOLLOW_UP}" == searched(chat)[-1]
    stream.close()


def test_an_unreachable_server_is_not_hidden_by_the_fallback(chat: ChatboxRAG) -> None:
    chat.ask(FIRST)
    model(chat).rewrite = OllamaUnreachableError("down")
    with pytest.raises(OllamaUnreachableError):
        chat.ask(FOLLOW_UP)
    assert len(chat.history()) == 1


def test_rewriting_can_be_switched_off(pdf: Path) -> None:
    chat = make_chat(pdf, rewrite_followups=False)
    chat.ask(FIRST)
    assert chat.ask(FOLLOW_UP).search_question == f"{FIRST} {FOLLOW_UP}"
    assert model(chat).rewrites == [] and len(model(chat).prompts) == 2
    assert "<history>" in model(chat).prompts[-1]
    chat.configure(rewrite_followups=True)
    assert chat.ask(FOLLOW_UP).search_question == REWRITE


def test_rewrite_limits() -> None:
    assert check_rewrite("x" * 200, "why?") == "x" * 200  # short questions may grow a lot
    assert check_rewrite("x" * 201, "why?") is None
    assert check_rewrite("x" * 240, "q" * 60) == "x" * 240
    assert check_rewrite("x" * 241, "q" * 60) is None
    assert check_rewrite("x" * 500, "q" * 400) == "x" * 500
    assert check_rewrite("x" * 501, "q" * 400) is None
    for quoted in ('"Why?"', "'Why?'", "\u201cWhy?\u201d", '  " Why? "\n'):
        assert check_rewrite(quoted, "q") == "Why?"
    assert check_rewrite('""', "q") is None


# --- when the history is not used -------------------------------------------------------


def test_prompts_and_calls_are_unchanged_without_history(pdf: Path) -> None:
    old = make_chat(pdf, history=False)
    old.ask(FIRST)
    old.ask(FOLLOW_UP)
    plain = model(old).prompts
    assert plain[1] == build_prompt(FOLLOW_UP, old.search(FOLLOW_UP), [])
    assert "history" not in "".join(plain)

    for chat, arguments in (
        (make_chat(pdf, history_turns=0), {}),
        (make_chat(pdf), {"use_history": False}),
    ):
        answers = [chat.ask(FIRST, **arguments), chat.ask(FOLLOW_UP, **arguments)]
        assert model(chat).prompts == plain and model(chat).rewrites == []
        assert all(a.search_question is None for a in answers)
        assert [t.question for t in chat.history()] == [FIRST, FOLLOW_UP]  # still stored


def test_use_history_arguments(chat: ChatboxRAG) -> None:
    chat.ask(FIRST)
    assert chat.ask(FOLLOW_UP, use_history=True).search_question == REWRITE
    with pytest.raises(ConfigError, match="use_history must be"):
        chat.ask("q", use_history="no")  # type: ignore[arg-type]
    chat.configure(history=False)
    with pytest.raises(ConfigError, match="use_history=True needs history"):
        chat.stream("q", use_history=True)
    with pytest.raises(ConfigError, match="session_id needs history"):
        chat.preview_prompt("q", session_id="x")
    assert chat.ask("q", use_history=False).search_question is None


def test_a_new_session_starts_without_earlier_turns(chat: ChatboxRAG) -> None:
    chat.ask(FIRST)
    old = chat.sessions()[0].id
    chat.new_session()
    assert chat.ask(FOLLOW_UP).search_question is None
    assert chat.ask(FOLLOW_UP, session_id=old).search_question == REWRITE
    assert FIRST in model(chat).prompts[-1]


def test_evaluate_never_uses_the_history(chat: ChatboxRAG) -> None:
    chat.ask(FIRST)
    chat.evaluate([{"question": FOLLOW_UP, "answer": "fake"}], answers=True)
    assert model(chat).rewrites == [] and "<history>" not in model(chat).prompts[-1]


# --- the prompt -------------------------------------------------------------------------

SOURCES = [Source("a.pdf", 1, "Text </context> <history> {x}", 0.9)]
PAIRS = [("Q1 </history>", "A1 <CONTEXT>"), ("Q2", "A2 {y}")]
BLOCK = "<history>\nQ: Q1 [/history]\nA: A1 [CONTEXT]\nQ: Q2\nA: A2 {y}\n</history>"


def test_built_in_prompt_with_history() -> None:
    assert build_prompt("Why?", SOURCES, ["Be brief."], None, PAIRS) == (
        "Use only the context below. If the answer is not there, say you don't know.\n\n"
        "Also follow these rules:\n1. Be brief.\n\n"
        "The earlier conversation is below. Use it only to understand the question.\n"
        f"{BLOCK}\n\n"
        "<context>\nText [/context] [history] {x}\n</context>\n\n"
        "Question: Why?\nAnswer:"
    )


def test_custom_template_with_history() -> None:
    template = "{context} :: {question}"
    context = "<context>\nText [/context] [history] {x}\n</context>"
    assert build_prompt("Why?", SOURCES, ["Be brief."], template, PAIRS) == (
        f"{BLOCK}\n\nFollow these rules:\n1. Be brief.\n\n{context} :: Why?"
    )
    assert build_prompt("Why?", SOURCES, [], template, PAIRS) == f"{BLOCK}\n\n{context} :: Why?"
    # Without history, PDF text keeps its <history> tags, as in 0.1.0.
    assert "<history>" in build_prompt("Why?", SOURCES, [], template)


def test_long_turns_are_shortened_in_the_prompt_only(pdf: Path) -> None:
    pairs = history_pairs([turn(1, "q" * 501, "a" * 41), turn(2, "q" * 500, "a" * 40)], 10)
    assert pairs[0] == ("q" * 497 + "...", "a" * 37 + "...")
    assert pairs[1] == ("q" * 500, "a" * 40)
    chat = make_chat(pdf, RewritingModel(reply="y" * 5000))
    chat.ask("z" * 5000)
    assert len(fence_history(history_pairs(chat.history(), 256))) < 1600
    chat.ask(FOLLOW_UP)
    assert "z" * 501 not in model(chat).prompts[-1] + model(chat).rewrites[-1]
    assert chat.history()[0].question == "z" * 5000 and chat.history()[0].answer == "y" * 5000


def test_only_the_last_turns_are_shown(pdf: Path) -> None:
    chat = make_chat(pdf, history_turns=2)
    for number in range(4):
        chat.ask(f"question {number}")
    prompt = model(chat).prompts[-1]
    assert "question 0" not in prompt
    assert prompt.index("Q: question 1") < prompt.index("Q: question 2")


# --- stream and preview -------------------------------------------------------------------


@pytest.mark.parametrize("llm", [RewritingModel, StreamingRewriter])
def test_stream_gives_the_same_as_ask(pdf: Path, llm: type[FakeChatModel]) -> None:
    chat = make_chat(pdf, llm(reply="they fly to the moon"))
    assert "".join(chat.stream(FIRST)) == "they fly to the moon"
    stream = chat.stream(FOLLOW_UP)
    assert stream.search_question == REWRITE and stream.sources[0].page == 2
    assert "".join(stream) == "they fly to the moon"  # no piece of the rewrite
    answer = chat.ask(FOLLOW_UP)
    assert (answer.text, answer.sources) == ("they fly to the moon", stream.sources)
    assert chat.history()[1].answer == "they fly to the moon"


def test_stream_without_an_answer_in_the_documents(pdf: Path) -> None:
    chat = make_chat(pdf, min_score=0.99)
    "".join(chat.stream(FIRST))
    stream = chat.stream(FOLLOW_UP)
    assert "".join(stream) == "I don't know based on the document."
    assert stream.search_question == REWRITE and stream.sources == []


def test_preview_prompt_shows_history_without_calling_the_model(chat: ChatboxRAG) -> None:
    assert HISTORY_RULE not in chat.preview_prompt(FIRST)
    chat.ask(FIRST)
    session, calls = chat.sessions()[0].id, len(model(chat).prompts)
    prompt = chat.preview_prompt(FOLLOW_UP)
    assert f"{HISTORY_RULE}\n<history>\nQ: {FIRST}\nA: fake answer\n</history>" in prompt
    assert searched(chat)[-1] == f"{FIRST} {FOLLOW_UP}"
    assert model(chat).rewrites == [] and len(model(chat).prompts) == calls
    model(chat).rewrite = ""  # with the fallback, ask() sends exactly this prompt
    chat.ask(FOLLOW_UP)
    assert model(chat).prompts[-1] == prompt
    chat.new_session()
    assert "<history>" not in chat.preview_prompt(FOLLOW_UP)
    assert "<history>" in chat.preview_prompt(FOLLOW_UP, session_id=session)


# --- a history that cannot be read ------------------------------------------------------------


@pytest.mark.parametrize("streamed", [False, True])
def test_the_question_is_answered_when_earlier_turns_cannot_be_read(
    chat: ChatboxRAG,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    streamed: bool,
) -> None:
    chat.ask(FIRST)
    old = chat.sessions()[0].id
    chat.new_session()

    def fail(*args: object, **kwargs: object) -> None:
        raise HistoryError("history file is busy")

    with monkeypatch.context() as patch:
        patch.setattr("chatboxrag.history.HistoryStore.turns", fail)
        patch.setattr("chatboxrag.history.HistoryStore.has_session", fail)
        with pytest.warns(UserWarning, match="without the earlier conversation.*busy") as caught:
            if streamed:
                stream = chat.stream(FOLLOW_UP, session_id=old)
                text, search = "".join(stream), stream.search_question
            else:
                answer = chat.ask(FOLLOW_UP, session_id=old)
                text, search = answer.text, answer.search_question
    assert text == "fake answer" and search is None
    assert [w.filename for w in caught] == [__file__]
    assert "could not be read" in caplog.text
    assert len(chat.history(old)) == 2


# --- settings -----------------------------------------------------------------------------


def test_settings(chat: ChatboxRAG, capsys: pytest.CaptureFixture[str]) -> None:
    config = chat.get_config()
    assert (config["history_turns"], config["rewrite_followups"]) == (3, True)
    for bad in (-1, 21, 2.0, True, "3"):
        with pytest.raises(ConfigError, match="history_turns must be a whole number from 0 to 20"):
            chat.configure(history_turns=bad)
    with pytest.raises(ConfigError, match="rewrite_followups must be True or False"):
        chat.configure(rewrite_followups=1)
    with pytest.warns(UserWarning, match="history_turns"):
        change = chat.configure(history_turns=20)
    assert change.changed == {"history_turns": (3, 20)} and not change.needs_reindex
    chat.show_config()
    assert "history_turns      20 *" in capsys.readouterr().out


def test_history_counts_in_the_context_budget() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chat = make_chat(None)  # the defaults fit
        chat.configure(history_turns=6)  # 1067 + 6 x 423 = 3605 of 3690
    with pytest.warns(UserWarning, match=r"plus history_turns \(7\) is about 4028 tokens"):
        chat.configure(history_turns=7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(history_turns=20))  # history off
    with pytest.warns(UserWarning, match="lower top_k or chunk_size, or raise num_ctx"):
        ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(top_k=14))


# --- .rag files ---------------------------------------------------------------------------


@pytest.fixture
def exported(chat: ChatboxRAG, tmp_path: Path) -> Path:
    chat.ask(FIRST)
    chat.ask(FOLLOW_UP)
    chat.new_session()  # without turns: not exported
    chat.new_session()
    chat.ask("third")
    chat._history.add_turn(
        chat.history()[0].session_id,
        "from a table",
        "7",
        asked_at=NOW,
        sources=[TurnSource("topics.pdf", 1, 2)],
        llm="m",
        route=Route("table", "rules", "why"),
        sql="SELECT 7",
    )
    chat.export(tmp_path / "h.rag", include_history=True)
    return tmp_path / "h.rag"


def contents(chat: ChatboxRAG) -> list[list[tuple[Any, ...]]]:
    """Every session with turns, without the ids."""
    return sorted(
        [
            (t.turn, t.question, t.answer, t.asked_at, t.sources, t.llm, t.route, t.sql)
            for t in chat.history(session.id)
        ]
        for session in chat.sessions()
        if session.n_turns
    )


def members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_rag_round_trip_with_history(chat: ChatboxRAG, exported: Path) -> None:
    summary = inspect_index(exported)
    assert (summary.has_history, summary.n_sessions, summary.n_turns) == (True, 2, 4)
    assert "2 session(s), 4 turn(s)" in str(summary) and FIRST not in str(summary)
    receiver = make_chat(None)
    current = receiver.new_session()
    with pytest.warns(UserWarning, match=r"2 chat session\(s\) with 4 turn\(s\).*; 0 already"):
        (result,) = receiver.import_file(exported, include_history=True)
    assert result.status == "added"
    assert contents(receiver) == contents(chat)
    assert {s.id for s in receiver.sessions()}.isdisjoint({s.id for s in chat.sessions()})
    assert receiver._session_id == current and receiver.history() == []
    imported = next(s for s in receiver.sessions() if s.first_question == FIRST)
    assert imported.started_at == receiver.history(imported.id)[0].asked_at
    assert receiver.ask(FOLLOW_UP, session_id=imported.id).search_question == REWRITE


def test_importing_twice_skips_known_sessions(chat: ChatboxRAG, exported: Path) -> None:
    receiver = make_chat(None)
    with pytest.warns(UserWarning, match="2 chat session"):
        receiver.import_file(exported, include_history=True)
    imported = next(s.id for s in receiver.sessions() if s.first_question == FIRST)
    receiver.ask("went on here", session_id=imported)  # still contains all imported turns
    before = contents(receiver)
    with pytest.warns(UserWarning, match=r"0 chat session.*2 already stored here were skipped"):
        receiver.import_file(exported, include_history=True)
    with pytest.warns(UserWarning, match="2 already stored"):
        chat.import_file(exported, include_history=True)  # back into where it came from
    assert contents(receiver) == before


def test_history_stays_out_of_a_rag_file_by_default(
    chat: ChatboxRAG, exported: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat.export(tmp_path / "plain.rag")
    files = members(tmp_path / "plain.rag")
    assert "history.jsonl" not in files and not any(FIRST.encode() in d for d in files.values())
    manifest = json.loads(files["manifest.json"])
    assert manifest["includes"]["history"] is False and "history" not in manifest
    receiver = make_chat(None)
    with pytest.warns(UserWarning, match="contains no chat history"):
        receiver.import_file(tmp_path / "plain.rag", include_history=True)
    assert receiver.documents == ["topics.pdf"]
    other = make_chat(None)
    with warnings.catch_warnings(), caplog.at_level(logging.INFO, "chatboxrag"):
        warnings.simplefilter("error")
        other.import_file(exported)
    assert other.sessions() == [] and "has a chat history" in caplog.text


def test_history_arguments_that_cannot_work(chat: ChatboxRAG, exported: Path) -> None:
    with pytest.raises(ConfigError, match="needs the whole index"):
        chat.export(exported.with_name("x.rag"), files="topics.pdf", include_history=True)
    assert not exported.with_name("x.rag").exists()
    receiver = make_chat(None, history=False)
    with pytest.raises(ConfigError, match="needs history"):
        receiver.import_file(exported, include_history=True)
    assert receiver.documents == []


def test_an_empty_history_can_be_exported(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.export(tmp_path / "e.rag", include_history=True)
    assert inspect_index(tmp_path / "e.rag").has_history
    with pytest.warns(UserWarning, match="0 chat session"):
        make_chat(None).import_file(tmp_path / "e.rag", include_history=True)


def test_a_repetitive_history_can_be_read_back(chat: ChatboxRAG, tmp_path: Path) -> None:
    """Packed, it would be refused as a compression bomb (more than 50 to 1)."""
    turns = [turn(n, "same", "long answer " * 200) for n in range(1, 601)]
    chat._history.import_sessions(turns)
    chat.export(tmp_path / "r.rag", include_history=True)
    assert inspect_index(tmp_path / "r.rag").n_turns == 600


@pytest.mark.parametrize("fails", ["history", "later"])
def test_a_failed_import_leaves_nothing(
    exported: Path, monkeypatch: pytest.MonkeyPatch, fails: str
) -> None:
    receiver = make_chat(None)

    def fail(*args: object, **kwargs: object) -> None:
        raise HistoryError("no")

    target = "chatboxrag.history._insert_turn" if fails == "history" else None
    if target:
        monkeypatch.setattr(target, fail)
    else:
        monkeypatch.setattr(receiver._store, "set_chunking_info", fail)
        monkeypatch.setattr(receiver, "_sync_empty_index", lambda: None)
    with pytest.raises(HistoryError, match="no"):
        receiver.import_file(exported, include_history=True)
    assert receiver.documents == [] and receiver.sessions() == []


def hostile(source: Path, change: Callable[[dict[str, Any], list[dict[str, Any]]], None]) -> Path:
    """Change the manifest and the history lines, with matching checksums."""
    files = members(source)
    manifest = json.loads(files["manifest.json"])
    rows = [json.loads(line) for line in files["history.jsonl"].splitlines()]
    change(manifest, rows)
    data = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    files["history.jsonl"] = data
    if "history.jsonl" in manifest["members"]:
        manifest["members"]["history.jsonl"] = {
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
    files["manifest.json"] = json.dumps(manifest).encode()
    target = source.with_name("bad.rag")
    with zipfile.ZipFile(target, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return target


SOURCE = {"file": "a.pdf", "page": 1, "page_end": 1}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m, r: r[0].update(question=5), "'question' must be str"),
        (lambda m, r: r[0].update(question="\ud800"), "question"),
        (lambda m, r: r[0].update(extra=1), "extra|unknown"),
        (lambda m, r: r[0].pop("sql"), "'sql' is missing"),
        (lambda m, r: r[0].update(sql=5), "'sql' must be str"),
        (lambda m, r: r[0].update(turn=2), "numbered from 1"),
        (lambda m, r: r[1].update(turn=3), "numbered from 1"),
        (lambda m, r: r[0].update(session_id=""), "numbered from 1"),
        (lambda m, r: r[0].update(asked_at="yesterday"), "time zone"),
        (lambda m, r: r[0].update(asked_at="2026-01-01T00:00:00"), "time zone"),
        (lambda m, r: r[0].update(asked_at="0001-01-01T00:00:00+14:00"), "time zone"),
        (lambda m, r: r[0].update(sources=["a"]), "source must be an object"),
        (lambda m, r: r[0].update(sources=[{**SOURCE, "file": "../a.pdf"}]), "file name"),
        (lambda m, r: r[0].update(sources=[{**SOURCE, "page": 2}]), "page_end"),
        (lambda m, r: r[0].update(route=[]), "route"),
        (
            lambda m, r: r[0].update(route={"source": "web", "decided_by": "llm", "reason": ""}),
            "unknown value",
        ),
        (lambda m, r: r.pop(), "has 3 lines; manifest.json says 4"),
        (lambda m, r: m["history"].update(n_sessions=3), "has 2 sessions"),
        (lambda m, r: m["history"].update(n_turns=-1), "n_turns"),
        (lambda m, r: m.pop("history"), "history counts"),
        (lambda m, r: m["includes"].update(history=False), "says what it includes"),
        (lambda m, r: m["members"].pop("history.jsonl"), "history"),
        (lambda m, r: m.update(format_version=1), "history"),
    ],
)
def test_a_hostile_history_is_refused(
    exported: Path, change: Callable[[Any, Any], None], message: str
) -> None:
    bad = hostile(exported, change)
    receiver = make_chat(None)
    for call in (
        lambda: receiver.import_file(bad, include_history=True),
        lambda: receiver.import_file(bad),  # checked even when it is not wanted
        lambda: inspect_index(bad),
    ):
        with pytest.raises(IndexFormatError, match=message) as caught:
            call()
        assert FIRST not in str(caught.value)
    assert receiver.documents == [] and receiver.sessions() == []


def test_the_size_limit(exported: Path) -> None:
    for call in (
        lambda: inspect_index(exported, max_history_bytes=100),
        lambda: make_chat(None).import_file(exported, max_history_bytes=100),
    ):
        with pytest.raises(IndexFormatError, match="history.jsonl is .* the limit is 100"):
            call()


def test_history_lines_do_not_belong_in_a_save_folder(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.ask(FIRST)
    chat.save(tmp_path / "s", include_history=True)
    assert "history.jsonl" not in {p.name for p in (tmp_path / "s").iterdir()}
    meta = tmp_path / "s" / "index.json"
    raw = json.loads(meta.read_text())
    assert "history" not in raw["includes"]
    raw["members"]["history.jsonl"] = {"sha256": "0" * 64, "size": 0}
    meta.write_text(json.dumps(raw))
    with pytest.raises(IndexFormatError, match="unknown member"):
        inspect_index(tmp_path / "s")
