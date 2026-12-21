"""Slice 13: chat history storage, sessions, and history in save folders."""

import contextlib
import json
import logging
import multiprocessing
import os
import runpy
import shutil
import sqlite3
import threading
import time
import uuid
import warnings
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import ChatboxRAG, ConfigError, HistoryError, RAGConfig, Route, inspect_index
from chatboxrag import history as history_module
from chatboxrag.history import HISTORY_FILE, HistoryStore
from conftest import FakeChatModel, FakeEmbeddings, StreamingFakeChatModel

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]
START = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
SECRET = "a very private question"


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "fruit.pdf"
    make_pdf([["Bananas are yellow and sweet."], ["Rockets fly to the moon."]]).write(path)
    return path


@pytest.fixture
def chat(pdf: Path) -> ChatboxRAG:
    chat = ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(history=True))
    chat.add(pdf)
    return chat


def load(path: Path, **overrides: Any) -> ChatboxRAG:
    return ChatboxRAG.load(path, llm=FakeChatModel(), embeddings=FakeEmbeddings(), **overrides)


def put(store: HistoryStore, session: str, question: str, minute: int = 0) -> int:
    return store.add_turn(
        session,
        question,
        f"answer to {question}",
        asked_at=START + timedelta(minutes=minute),
        sources=[],
        llm="fake",
    )


def questions(source: ChatboxRAG | HistoryStore, session: str) -> list[str]:
    """The questions of a session; also checks that turns are numbered 1..n."""
    turns = source.history(session) if isinstance(source, ChatboxRAG) else source.turns(session)
    assert [t.turn for t in turns] == list(range(1, len(turns) + 1))
    return [t.question for t in turns]


# --- turns and sessions ---------------------------------------------------------------


def test_a_turn_is_stored_with_everything(chat: ChatboxRAG) -> None:
    before = datetime.now(UTC)
    answer = chat.ask("What colour are bananas?")
    (turn,) = chat.history()
    assert (turn.turn, turn.question, turn.answer) == (1, "What colour are bananas?", answer.text)
    assert turn.session_id == answer.session_id == chat.sessions()[0].id
    assert before <= turn.asked_at <= datetime.now(UTC) and turn.asked_at.tzinfo is not None
    assert [(s.file, s.page) for s in turn.sources] == [(s.file, s.page) for s in answer.sources]
    assert turn.llm == chat.get_config()["llm"]
    assert turn.route == answer.route and turn.sql is None
    assert turn.route and turn.route.decided_by == "no_tables"


def test_nothing_is_stored_when_history_is_off(pdf: Path, tmp_path: Path) -> None:
    chat = ChatboxRAG(FakeChatModel(), FakeEmbeddings())
    chat.add(pdf)
    assert chat.ask("Bananas?").session_id is None
    "".join(chat.stream("Bananas?"))
    assert chat.sessions() == [] and chat.history() == []
    assert chat.get_config()["history"] is False
    with pytest.raises(ConfigError, match="history is off"):
        chat.new_session()
    with pytest.raises(ConfigError, match="needs history"):
        chat.ask("Bananas?", session_id="x")
    chat.save(tmp_path / "s")
    assert not (tmp_path / "s" / HISTORY_FILE).exists()


def test_history_can_be_switched_on_and_off(chat: ChatboxRAG) -> None:
    chat.ask("one")
    assert chat.configure(history=False).changed == {"history": (True, False)}
    chat.ask("two")
    chat.configure(history=True)
    chat.ask("three")
    assert [t.question for t in chat.history()] == ["one", "three"]
    with pytest.raises(ConfigError, match="history must be True or False"):
        chat.configure(history="yes")


def test_sessions_are_kept_apart(chat: ChatboxRAG) -> None:
    chat.ask("first  question\n" + "x" * 100)
    first = chat.sessions()[0].id
    second = chat.new_session()
    assert chat.history() == []
    chat.ask("in the second")
    time.sleep(0.03)  # the Windows clock can stand still for two instant fake answers
    chat.ask("back in the first", session_id=first)
    assert [t.question for t in chat.history()] == ["in the second"]  # still the current one
    newest, other = chat.sessions()
    assert (newest.id, newest.n_turns) == (first, 2)  # used last
    assert (other.id, other.n_turns, other.first_question) == (second, 1, "in the second")
    assert newest.first_question.startswith("first question x") and len(newest.first_question) == 80
    assert newest.started_at < newest.last_at


def test_an_unknown_session_is_refused_before_the_model_runs(chat: ChatboxRAG) -> None:
    for call in (
        lambda: chat.ask("q", session_id="nope"),
        lambda: chat.stream("q", session_id="nope"),
        lambda: chat.history("nope"),
        lambda: chat.clear_history("nope"),
    ):
        with pytest.raises(ConfigError, match="no session 'nope'"):
            call()
    assert chat._llm.prompts == []  # type: ignore[attr-defined]


def test_clear_history(chat: ChatboxRAG) -> None:
    chat.ask("a")
    chat.ask("b")
    first = chat.sessions()[0].id
    chat.new_session()
    chat.ask("c")
    assert chat.clear_history() == 1
    assert [s.id for s in chat.sessions()] == [first]
    assert chat.clear_history(first) == 2
    chat.ask("d")
    with pytest.raises(ConfigError, match="not both"):
        chat.clear_history(first, all_sessions=True)
    assert chat.clear_history(all_sessions=True) == 1
    assert chat.sessions() == [] and chat.clear_history() == 0


def test_a_failed_question_is_not_stored(chat: ChatboxRAG, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("model broke")

    monkeypatch.setattr(FakeChatModel, "_generate", fail)
    with pytest.raises(RuntimeError):
        chat.ask("q")
    assert chat.sessions() == []


def test_a_stream_is_stored_only_when_read_to_the_end(pdf: Path) -> None:
    llm = StreamingFakeChatModel(reply="yellow and very sweet")
    chat = ChatboxRAG(llm, FakeEmbeddings(), RAGConfig(history=True))
    chat.add(pdf)
    stream = chat.stream("Bananas?")
    next(iter(stream))
    stream.close()
    assert chat.sessions() == []
    stream = chat.stream("Bananas?")
    assert stream.sources and chat.sessions() == []
    assert "".join(stream) == "yellow and very sweet"
    (turn,) = chat.history()
    assert turn.answer == "yellow and very sweet" and turn.sources


def test_evaluate_stores_nothing(chat: ChatboxRAG) -> None:
    chat.evaluate([{"question": "What are bananas?", "answer": "fake"}], answers=True)
    assert chat.sessions() == []


@pytest.mark.parametrize("streamed", [False, True])
def test_the_answer_survives_when_storing_fails(
    chat: ChatboxRAG,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    streamed: bool,
) -> None:
    def full(*args: object) -> None:
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("PRAGMA max_page_count=1")
            db.execute("CREATE TABLE t (x)")  # a real "database or disk is full" error

    monkeypatch.setattr(history_module, "_insert_turn", full)
    with (
        caplog.at_level(logging.WARNING, "chatboxrag"),
        pytest.warns(UserWarning, match="not stored in the chat history.*full") as caught,
    ):
        if streamed:
            text = "".join(piece for piece in chat.stream(SECRET))
        else:
            answer = chat.ask(SECRET)
            text = answer.text
            assert answer.sources and answer.session_id is None
    assert text == "fake answer"
    assert caught[0].filename == __file__  # points at the user's line
    assert "was not stored" in caplog.text and SECRET not in caplog.text
    assert chat.sessions() == []  # the session was rolled back with the turn


# --- close() --------------------------------------------------------------------------


def test_close_and_with(chat: ChatboxRAG, pdf: Path) -> None:
    with chat as same:
        assert same is chat
        chat.ask("q")
        stream = chat.stream("read later")
        history = chat._history
    chat.close()  # twice is fine
    for call in (
        lambda: chat.ask("q"),
        lambda: chat.search("q"),
        lambda: chat.add(pdf),
        lambda: chat.documents,
        lambda: chat.sessions(),
        lambda: chat.new_session(),
    ):
        with pytest.raises(ConfigError, match="closed with close"):
            call()
    with pytest.raises(HistoryError, match="closed"):
        history.sessions()
    with pytest.warns(UserWarning, match="not stored"):
        assert "".join(stream) == "fake answer"


# --- save and load --------------------------------------------------------------------


def test_save_leaves_history_out_by_default(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.ask(SECRET)
    chat.save(tmp_path / "s")
    assert not any(p.name.startswith("history") for p in (tmp_path / "s").iterdir())
    assert all(SECRET.encode() not in p.read_bytes() for p in (tmp_path / "s").iterdir())
    chat.ask("still in memory")
    assert not (tmp_path / "s" / HISTORY_FILE).exists()
    assert inspect_index(tmp_path / "s").has_history is False


def test_history_is_saved_and_then_written_at_once(
    chat: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    chat.ask("one")
    chat.save("s", include_history=True)
    monkeypatch.chdir(tmp_path.parent)  # the folder must not depend on the working directory
    chat.ask("two")
    session = chat.sessions()[0].id
    assert questions(HistoryStore(tmp_path / "s" / HISTORY_FILE), session) == ["one", "two"]
    if os.name == "posix":
        assert (tmp_path / "s" / HISTORY_FILE).stat().st_mode & 0o077 == 0
    summary = inspect_index(tmp_path / "s")
    assert (summary.has_history, summary.n_sessions, summary.n_turns) == (True, 1, 2)
    assert "chat history: 1 session(s), 2 turn(s)" in str(summary) and "two" not in str(summary)


def test_loading_starts_a_new_session(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.ask("old")
    chat.save(tmp_path / "s", include_history=True)
    old = chat.sessions()[0].id
    again = load(tmp_path / "s")
    assert again.get_config()["history"] is True
    assert again.history() == [] and [s.id for s in again.sessions()] == [old]
    again.ask("new")
    assert len(again.sessions()) == 2 and questions(again, old) == ["old"]
    again.ask("continued", session_id=old)
    assert questions(again, old) == ["old", "continued"]
    assert [t.question for t in again.history()] == ["new"]


def test_load_can_turn_history_on_in_a_folder_without_one(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.configure(history=None)
    chat.save(tmp_path / "s")
    again = load(tmp_path / "s", history=True)
    assert again.sessions() == [] and not (tmp_path / "s" / HISTORY_FILE).exists()
    again.ask("q")
    assert load(tmp_path / "s").sessions()[0].n_turns == 1


def test_saving_back_to_the_home_folder_never_duplicates_turns(
    chat: ChatboxRAG, tmp_path: Path
) -> None:
    home = tmp_path / "s"
    chat.ask("same question")
    chat.ask("same question")  # really asked twice: both must stay
    chat.save(home, include_history=True)
    chat.ask("three")
    session = chat.sessions()[0].id
    expected = ["same question", "same question", "three"]
    for include in (True, False, True):
        chat.save(home, overwrite=True, include_history=include)
        assert questions(chat, session) == expected
        assert len(chat.sessions()) == 1
    again = load(home)
    again.save(home, overwrite=True, include_history=True)
    assert questions(again, session) == expected
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fruit.pdf", "s"]  # nothing left over


def test_saving_without_the_option_keeps_the_history(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.ask("one")
    chat.save(tmp_path / "s", include_history=True)
    session = chat.sessions()[0].id
    chat.save(tmp_path / "s", overwrite=True)
    chat.ask("two")
    assert questions(load(tmp_path / "s"), session) == ["one", "two"]
    chat.save(tmp_path / "other")  # a new folder gets none
    assert not (tmp_path / "other" / HISTORY_FILE).exists()


def test_saving_over_another_history_keeps_both(
    chat: ChatboxRAG, pdf: Path, tmp_path: Path
) -> None:
    chat.ask("from the first")
    chat.save(tmp_path / "s", include_history=True)
    other = ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(history=True))
    other.add(pdf)
    other.ask("from the second")
    other.save(tmp_path / "s", overwrite=True, include_history=True)
    assert {s.first_question for s in other.sessions()} == {"from the first", "from the second"}
    assert [t.question for t in other.history()] == ["from the second"]


def test_clearing_is_permanent_in_the_file(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.ask(SECRET)
    chat.save(tmp_path / "s", include_history=True)
    assert SECRET.encode() in (tmp_path / "s" / HISTORY_FILE).read_bytes()
    chat.clear_history()
    assert SECRET.encode() not in (tmp_path / "s" / HISTORY_FILE).read_bytes()
    chat.save(tmp_path / "s", overwrite=True, include_history=True)
    assert load(tmp_path / "s").sessions() == []


def test_leftover_wal_files_are_folded_in(chat: ChatboxRAG, tmp_path: Path) -> None:
    """After a crash the last turns are only in history.sqlite-wal."""
    chat.ask("one")
    chat.save(tmp_path / "s", include_history=True)
    session = chat.sessions()[0].id
    crashed = tmp_path / "crashed"
    with closing(sqlite3.connect(tmp_path / "s" / HISTORY_FILE)) as db:  # open: the WAL stays
        db.execute("SELECT count(*) FROM turns").fetchone()
        chat.ask("two")
        chat.ask("three")
        crashed.mkdir()
        for member in (tmp_path / "s").iterdir():
            if not member.name.endswith("-shm"):  # locked on Windows; SQLite makes a new one
                (crashed / member.name).write_bytes(member.read_bytes())
    (crashed / f"{HISTORY_FILE}-shm").write_bytes(b"")
    assert (crashed / f"{HISTORY_FILE}-wal").stat().st_size > 0
    chat.save(crashed, overwrite=True)
    assert questions(load(crashed), session) == ["one", "two", "three"]
    assert [p.name for p in crashed.iterdir() if "history" in p.name] == [HISTORY_FILE]


def test_other_files_still_block_a_save(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.save(tmp_path / "s", include_history=True)
    (tmp_path / "s" / "history.txt").write_text("mine")
    with pytest.raises(ConfigError, match="other file"):
        chat.save(tmp_path / "s", overwrite=True)


def test_a_failed_save_changes_nothing(
    chat: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.ask("one")
    chat.save(tmp_path / "s", include_history=True)
    real = os.rename

    def fail(source: Any, target: Any) -> None:
        if ".chatboxrag-save-" in str(source):
            raise OSError("no")
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr("chatboxrag.persist.os.rename", fail)
        with pytest.raises(OSError, match="no"):
            chat.save(tmp_path / "s", overwrite=True, include_history=True)
    chat.ask("two")
    assert questions(load(tmp_path / "s"), chat.sessions()[0].id) == ["one", "two"]


def test_version_1_saves_still_load(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.configure(history=None)
    chat.save(tmp_path / "s")
    meta = tmp_path / "s" / "index.json"
    text = meta.read_text()
    raw = json.loads(text)
    assert raw.pop("format_version") == 2 and raw["includes"].pop("tables") is False
    del raw["members"]["documents.json"]  # new in version 2
    (tmp_path / "s" / "documents.json").unlink()
    meta.write_text(json.dumps({**raw, "format_version": 1}))
    assert inspect_index(tmp_path / "s").format_version == 1
    loaded = load(tmp_path / "s")
    assert loaded.documents == ["fruit.pdf"]
    assert loaded.document_info() == chat.document_info()  # the description is made again


# --- merging --------------------------------------------------------------------------


def test_merge_joins_a_session_that_went_on_in_two_places(tmp_path: Path) -> None:
    a, b = HistoryStore(tmp_path / "a.sqlite"), HistoryStore()
    put(a, "s", "one", 1)
    b.merge_from(a)
    put(a, "s", "two", 2)
    put(a, "s", "four", 4)
    put(b, "s", "three", 3)
    put(b, "t", "other", 9)
    for _ in range(2):
        a.merge_from(b)
        assert questions(a, "s") == ["one", "two", "three", "four"]
        assert questions(a, "t") == ["other"]
    b.merge_from(a)
    assert b.turns("s") == a.turns("s") and b.counts() == a.counts() == (2, 5)


def test_route_and_sql_round_trip(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "h.sqlite")
    route = Route(source="table", decided_by="guess", reason="why")
    store.add_turn("s", "q", "a", asked_at=START, sources=[], llm="m", route=route, sql="SELECT 1")
    (turn,) = store.turns("s")
    assert turn.route == route and turn.sql == "SELECT 1" and route.guessed


# --- files that cannot be used ----------------------------------------------------------


def _sql(*statements: str) -> Callable[[Path], None]:
    def change(path: Path) -> None:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            for statement in statements:
                db.execute(statement)

    return change


def _foreign(path: Path) -> None:
    path.unlink()
    _sql("CREATE TABLE notes (x)")(path)


def _corrupt(path: Path) -> None:
    data = bytearray(path.read_bytes())
    for start in range(4096, len(data), 4096):  # every page but the first
        data[start : start + 200] = b"\xff" * 200
    path.write_bytes(bytes(data))


def _garbage(path: Path) -> None:
    path.write_bytes(b"not a database" * 100)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_garbage, "damaged"),
        (_corrupt, "damaged"),
        (_foreign, "not a chatboxrag history"),
        (_sql("PRAGMA user_version=2"), "newer chatboxrag"),
        (
            _sql("CREATE TRIGGER t AFTER INSERT ON turns BEGIN DELETE FROM turns; END"),
            "expected tables",
        ),
        (_sql("CREATE VIEW v AS SELECT * FROM turns"), "expected tables"),
        (_sql("ALTER TABLE turns ADD COLUMN extra"), "expected tables"),
    ],
    ids=["garbage", "corrupt", "foreign", "newer", "trigger", "view", "column"],
)
def test_unusable_files_are_refused_and_left_alone(
    chat: ChatboxRAG, tmp_path: Path, change: Callable[[Path], None], message: str
) -> None:
    chat.ask(SECRET)
    chat.save(tmp_path / "s", include_history=True)
    path = tmp_path / "s" / HISTORY_FILE
    change(path)
    before = path.read_bytes()
    for call in (
        lambda: load(tmp_path / "s"),
        lambda: inspect_index(tmp_path / "s"),
        lambda: load(tmp_path / "s", history=False).sessions(),
        lambda: load(tmp_path / "s", history=False).save(tmp_path / "s", overwrite=True),
    ):
        with pytest.raises(HistoryError, match=message) as caught:
            call()
        assert HISTORY_FILE in str(caught.value) and SECRET not in str(caught.value)
    assert path.read_bytes() == before
    assert load(tmp_path / "s", history=False).ask("q").text == "fake answer"


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE turns SET question = x'ff00'",
        "UPDATE turns SET question = question || CAST(x'ff41' AS TEXT)",
        "UPDATE turns SET asked_at = 'yesterday'",
        "UPDATE turns SET asked_at = '2026-01-01T00:00:00'",
        'UPDATE turns SET sources = \'[{"file": 1, "page": 1, "page_end": 1}]\'',
        "UPDATE turns SET sources = '7'",
        "UPDATE turns SET route = '{}'",
        "UPDATE turns SET sql = x'00'",
        "UPDATE turns SET turn = 'x'",
    ],
)
def test_hostile_values_are_refused(tmp_path: Path, statement: str) -> None:
    store = HistoryStore(tmp_path / "h.sqlite")
    put(store, "s", SECRET)
    _sql(statement)(tmp_path / "h.sqlite")
    for call in (lambda: store.turns("s"), store.sessions):
        with pytest.raises(HistoryError, match="damaged") as caught:
            call()
        assert SECRET not in str(caught.value)


def test_a_link_is_refused(tmp_path: Path) -> None:
    HistoryStore(tmp_path / "real.sqlite").add_session("s")
    folder = tmp_path / "s"
    folder.mkdir()
    store = HistoryStore(folder / HISTORY_FILE)
    try:
        (folder / HISTORY_FILE).symlink_to(tmp_path / "real.sqlite")
    except OSError:
        pytest.skip("this system does not allow links")
    with pytest.raises(HistoryError, match="link"):
        store.sessions()


def test_text_that_cannot_be_stored(tmp_path: Path) -> None:
    with pytest.raises(HistoryError, match="invalid characters"):
        put(HistoryStore(tmp_path / "h.sqlite"), "s", "\ud800")


def test_a_busy_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(history_module, "BUSY_SECONDS", 0.3)
    store = HistoryStore(tmp_path / "h.sqlite")
    put(store, "s", "one")
    with closing(sqlite3.connect(tmp_path / "h.sqlite", isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(HistoryError, match="busy: another program is writing"):
            put(store, "s", "two")
        assert questions(store, "s") == ["one"]  # reading still works
        other.execute("ROLLBACK")
    put(store, "s", "two")
    assert questions(store, "s") == ["one", "two"]


def test_a_folder_that_is_gone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(history_module, "BUSY_SECONDS", 0.2)
    with pytest.raises(HistoryError, match="folder does not exist"):
        put(HistoryStore(tmp_path / "gone" / HISTORY_FILE), "s", "q")
    assert not (tmp_path / "gone").exists()


# --- two programs -----------------------------------------------------------------------


def test_the_file_is_created_by_another_program_during_the_check(tmp_path: Path) -> None:
    path = tmp_path / HISTORY_FILE
    store = HistoryStore(path)
    path.touch()

    class Interrupted:
        """After the list of tables is read, the other program creates them."""

        def __init__(self, db: sqlite3.Connection) -> None:
            self.db = db

        def __getattr__(self, name: str) -> Any:
            return getattr(self.db, name)

        def execute(self, sql: str) -> Any:
            rows = self.db.execute(sql)
            if "sqlite_master" not in sql:
                return rows
            found = rows.fetchall()
            # With the check in one transaction, the other program has to wait.
            with (
                closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as other,
                contextlib.suppress(sqlite3.OperationalError),
            ):
                history_module._create(other)
            return found

    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        assert store._check(Interrupted(db)) is False  # type: ignore[arg-type]
    put(store, "s", "q")
    assert questions(store, "s") == ["q"]


def _write_many(path: str, name: str, count: int, ready: Any) -> None:
    store = HistoryStore(Path(path))
    ready.wait(60)
    for i in range(count):
        put(store, "shared", f"{name}{i}", i)


def test_two_processes_write_at_once(tmp_path: Path) -> None:
    path, count = tmp_path / HISTORY_FILE, 40
    context = multiprocessing.get_context("spawn")
    ready = context.Barrier(2)  # both also race to create the file
    workers = [
        context.Process(target=_write_many, args=(str(path), name, count, ready)) for name in "ab"
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(90)
    assert [worker.exitcode for worker in workers] == [0, 0]
    stored = questions(HistoryStore(path), "shared")
    assert len(stored) == 2 * count  # none lost, none twice, numbered 1..n
    for name in "ab":
        assert [q for q in stored if q[0] == name] == [f"{name}{i}" for i in range(count)]


def test_a_folder_replaced_while_the_file_is_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, away = tmp_path / "s", tmp_path / "away"
    home.mkdir()
    store = HistoryStore(home / HISTORY_FILE)
    put(store, "s", "first")
    connect = sqlite3.connect
    tries: list[object] = []

    def slow_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        tries.append(args[0])
        if len(tries) > 1:
            return connect(*args, **kwargs)
        home.rename(away)
        try:
            return connect(*args, **kwargs)  # fails: there is no folder at this moment
        finally:
            shutil.copytree(away, home)

    monkeypatch.setattr(sqlite3, "connect", slow_connect)
    put(store, "s", "second")
    assert len(tries) == 2
    assert questions(store, "s") == ["first", "second"]


def io_error() -> sqlite3.OperationalError:
    error = sqlite3.OperationalError("disk I/O error")
    error.sqlite_errorcode = sqlite3.SQLITE_IOERR_READ
    error.sqlite_errorname = "SQLITE_IOERR_READ"
    return error


@pytest.mark.parametrize("replaced", [True, False])
def test_an_io_error_is_tried_again_only_if_the_folder_was_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replaced: bool
) -> None:
    home, away = tmp_path / "s", tmp_path / "away"
    home.mkdir()
    store = HistoryStore(home / HISTORY_FILE)
    put(store, "s", "first")
    connect = sqlite3.connect
    tries: list[object] = []

    def failing_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        tries.append(args[0])
        if len(tries) > 1:
            return connect(*args, **kwargs)
        if replaced:
            home.rename(away)
            shutil.copytree(away, home)
        raise io_error()

    monkeypatch.setattr(sqlite3, "connect", failing_connect)
    if replaced:
        put(store, "s", "second")
        assert len(tries) == 2 and questions(store, "s") == ["first", "second"]
    else:
        with pytest.raises(HistoryError, match=r"disk I/O error \(SQLITE_IOERR_READ\)"):
            put(store, "s", "second")
        assert len(tries) == 1 and questions(store, "s") == ["first"]


def test_an_error_while_committing_is_never_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HistoryStore(tmp_path / HISTORY_FILE)
    put(store, "s", "first")
    connect, identity = sqlite3.connect, history_module._identity
    commits: list[str] = []

    class Failing(sqlite3.Connection):
        wrote = False

        def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
            cursor = super().execute(sql, *args)
            self.wrote = self.wrote or sql.startswith("INSERT INTO turns")
            if sql == "COMMIT" and self.wrote:  # stored, but SQLite reports an error
                commits.append(sql)
                monkeypatch.setattr(history_module, "_identity", lambda path: (0, 0))
                raise io_error()
            return cursor

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **k, factory=Failing))
        with pytest.raises(HistoryError, match="disk I/O error"):
            put(store, "s", "second")
    monkeypatch.setattr(history_module, "_identity", identity)
    assert commits == ["COMMIT"]
    assert questions(store, "s") == ["first", "second"]  # not twice


def test_no_database_is_opened_before_the_first_turn(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.configure(history=False)
    chat.ask("What colour are bananas?")
    chat.save(tmp_path / "s", include_history=True)
    store = HistoryStore()
    assert (store.sessions(), store.all_turns(), store.counts()) == ([], [], (0, 0))
    assert store._memory is None and chat._history._memory is None
    put(store, "s", "first")
    assert questions(store, "s") == ["first"]
    store.close()


def test_turns_stored_while_the_folder_is_replaced(chat: ChatboxRAG, tmp_path: Path) -> None:
    home = tmp_path / "s"
    chat.save(home, include_history=True)
    session = uuid.uuid4().hex
    failures: list[Exception] = []

    def write() -> None:
        store = HistoryStore(home / HISTORY_FILE)
        try:
            for i in range(60):
                put(store, session, str(i), i)
        except Exception as error:
            failures.append(error)

    writer = threading.Thread(target=write)
    writer.start()
    saves = 0
    while writer.is_alive() or saves < 3:
        try:
            chat.save(home, overwrite=True, include_history=True)
            saves += 1
        except PermissionError:  # Windows: the other one kept the file open for too long
            assert os.name == "nt"
    writer.join()
    assert failures == []
    assert questions(HistoryStore(home / HISTORY_FILE), session) == [str(i) for i in range(60)]


def test_no_warnings_in_normal_use(chat: ChatboxRAG, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chat.ask("q")
        chat.save(tmp_path / "s", include_history=True)
        with load(tmp_path / "s") as again:
            again.ask("q")
