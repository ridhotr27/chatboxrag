"""Chat history in SQLite: storage, the checks on a history file, and merging.

A history lives in memory, or in ``history.sqlite`` inside a save folder. A file can come from
someone else, so it is checked before it is used and never repaired or deleted.

A file is opened for one operation at a time and closed again. So no handle stays open between
calls (Windows cannot replace a folder that holds an open file), and a program notices when
another one has replaced the save folder.
"""

import json
import os
import sqlite3
import stat
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar, get_args

from chatboxrag.errors import HistoryError
from chatboxrag.types import (
    AnswerStream,
    Route,
    RouteDecision,
    RouteSource,
    SessionInfo,
    Turn,
    TurnSource,
)

HISTORY_FILE = "history.sqlite"
# SQLite keeps these next to the file while it is open, or after a crash.
HISTORY_FILES = frozenset(
    (HISTORY_FILE, f"{HISTORY_FILE}-wal", f"{HISTORY_FILE}-shm", f"{HISTORY_FILE}-journal")
)
APPLICATION_ID = 0x43425248  # "CBRH": marks a SQLite file as a ChatboxRAG history
SCHEMA_VERSION = 1
BUSY_SECONDS = 5.0
_RETRY_SECONDS = 0.05
_MOVED_CODES = (sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_IOERR)  # when a file is replaced
_TITLE_CHARS = 80

_TABLES = {
    "sessions": "CREATE TABLE sessions (id TEXT PRIMARY KEY, started_at TEXT)",
    "turns": (
        "CREATE TABLE turns (session_id TEXT, turn INTEGER, question TEXT, answer TEXT, "
        "asked_at TEXT, llm TEXT, sources TEXT, route TEXT, sql TEXT, "
        "PRIMARY KEY (session_id, turn))"
    ),
}
# What sqlite_master must hold: our tables and the indexes SQLite makes for their keys.
_SCHEMA = {
    *(("table", name, name, sql) for name, sql in _TABLES.items()),
    *(("index", f"sqlite_autoindex_{name}_1", name, None) for name in _TABLES),
}
_COLUMNS = "question, answer, asked_at, llm, sources, route, sql"

_Content = tuple[Any, ...]  # the _COLUMNS of one turn
# Start time per session id, and the numbered turns per session id.
_Rows = tuple[dict[str, str], dict[str, list[tuple[int, _Content]]]]
_T = TypeVar("_T")


class _MovedError(Exception):
    """The save folder is gone or was just replaced: open the file again."""


@dataclass(frozen=True)
class ImportedHistory:
    """What ``HistoryStore.import_sessions`` did."""

    session_ids: list[str]
    n_turns: int
    n_skipped: int


class HistoryStore:
    """The sessions and turns of one index.

    Every method raises ``HistoryError`` when the history cannot be used. Messages name the
    file and the problem, never a question or an answer.
    """

    def __init__(self, path: Path | None = None) -> None:
        """Use the file at ``path``, or memory. The first write creates either one."""
        self.path = None if path is None else path.resolve()
        self._lock = threading.RLock()
        self._memory: sqlite3.Connection | None = None
        self._closed = False
        self._checked: tuple[int, int] | None = None  # the file that passed the full check

    def close(self) -> None:
        """Release the history; one kept in memory is lost. Safe to call twice."""
        with self._lock:
            self._closed = True
            if self._memory is not None:
                self._memory.close()

    def check(self) -> None:
        """Check the file, if there is one."""
        self._run(lambda db: None, None)

    # --- reading ---------------------------------------------------------------------

    def has_session(self, session_id: str) -> bool:
        """Whether a session with this id is stored."""

        def work(db: sqlite3.Connection) -> bool:
            row = db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return row is not None

        return self._run(work, False)

    def sessions(self) -> list[SessionInfo]:
        """All sessions, the one used last first."""

        def work(db: sqlite3.Connection) -> list[SessionInfo]:
            started, turns = self._read_all(db)
            found = []
            for session_id, started_at in started.items():
                mine = [self._turn(session_id, n, row) for n, row in turns.get(session_id, [])]
                begun = self._time(started_at)
                found.append(
                    SessionInfo(
                        id=session_id,
                        started_at=begun,
                        last_at=max([begun, *(t.asked_at for t in mine)]),
                        n_turns=len(mine),
                        first_question=_title(mine[0].question) if mine else "",
                    )
                )
            return sorted(found, key=lambda s: s.last_at, reverse=True)

        return self._run(work, [])

    def turns(self, session_id: str, last: int | None = None) -> list[Turn]:
        """The turns of one session (or only its ``last`` ones), oldest first."""

        def work(db: sqlite3.Connection) -> list[Turn]:
            rows = db.execute(
                f"SELECT turn, {_COLUMNS} FROM turns WHERE session_id = ? "
                "ORDER BY turn DESC LIMIT ?",
                (session_id, -1 if last is None else last),  # -1 is no limit
            )
            return [self._turn(session_id, row[0], tuple(row[1:])) for row in rows][::-1]

        return self._run(work, [])

    def all_turns(self) -> list[Turn]:
        """Every turn, session by session (first started first), numbered from 1 in each."""

        def work(db: sqlite3.Connection) -> list[Turn]:
            started, turns = self._read_all(db)
            return [
                self._turn(session_id, number, row)
                for session_id in sorted(turns, key=lambda key: (started[key], key))
                for number, (_, row) in enumerate(turns[session_id], start=1)
            ]

        return self._run(work, [])

    def counts(self) -> tuple[int, int]:
        """Number of sessions and turns."""

        def work(db: sqlite3.Connection) -> tuple[int, int]:
            sessions = db.execute("SELECT count(*) FROM sessions").fetchone()[0]
            return sessions, db.execute("SELECT count(*) FROM turns").fetchone()[0]

        return self._run(work, (0, 0))

    # --- writing ---------------------------------------------------------------------

    def add_session(self, session_id: str) -> None:
        """Store a new session without turns."""
        self._run(lambda db: _insert_session(db, session_id, _now()), None, write=True)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        asked_at: datetime,
        sources: Iterable[TurnSource],
        llm: str,
        route: Route | None = None,
        sql: str | None = None,
    ) -> int:
        """Store one turn (and its session, if new) and return its number in the session."""
        turn = Turn(session_id, 0, question, answer, asked_at, list(sources), llm, route, sql)
        content = _content(turn)

        def work(db: sqlite3.Connection) -> int:
            _insert_session(db, session_id, _iso(asked_at))
            last = db.execute(
                "SELECT coalesce(max(turn), 0) FROM turns WHERE session_id = ?", (session_id,)
            ).fetchone()[0]
            _insert_turn(db, session_id, last + 1, content)
            return int(last) + 1

        return self._run(work, 0, write=True)

    def import_sessions(self, turns: Iterable[Turn]) -> ImportedHistory:
        """Store turns from a file as new sessions with new ids, all or nothing.

        A session whose turns are all stored here already, in the same order, is skipped.
        """
        incoming: dict[str, list[_Content]] = {}
        for turn in turns:
            incoming.setdefault(turn.session_id, []).append(_content(turn))

        def work(db: sqlite3.Connection) -> ImportedHistory:
            stored = [[row for _, row in rows] for rows in self._read_all(db)[1].values()]
            added, n_turns = [], 0
            for contents in incoming.values():
                if any(_contains(session, contents) for session in stored):
                    continue
                session_id = uuid.uuid4().hex
                _insert_session(db, session_id, contents[0][2])  # when it was first asked
                for number, content in enumerate(contents, start=1):
                    _insert_turn(db, session_id, number, content)
                added.append(session_id)
                n_turns += len(contents)
            return ImportedHistory(added, n_turns, len(incoming) - len(added))

        if not incoming:
            return ImportedHistory([], 0, 0)
        return self._run(work, ImportedHistory([], 0, 0), write=True)

    def clear(self, session_id: str | None = None) -> int:
        """Delete one session, or all of them with ``None``. Returns the turns deleted."""

        def work(db: sqlite3.Connection) -> int:
            if session_id is None:
                deleted = db.execute("DELETE FROM turns").rowcount
                db.execute("DELETE FROM sessions")
            else:
                deleted = db.execute(
                    "DELETE FROM turns WHERE session_id = ?", (session_id,)
                ).rowcount
                db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return deleted

        if self.path is not None and not os.path.lexists(self.path):
            return 0  # nothing to delete, so do not create a file
        return self._run(work, 0, write=True)

    def merge_from(self, other: "HistoryStore", *, lock_other: bool = False) -> None:
        """Add the sessions and turns of another history that are not here yet.

        Sessions are matched by id. Inside a session, turns with the same content are the same
        turn, so merging twice changes nothing. A session that gains turns is put in the order
        the questions were asked and numbered from 1 again. ``lock_other`` first waits for a
        program that is storing a turn in the other history.
        """
        nothing: _Rows = ({}, {})
        started, theirs = other._run(other._read_all, nothing, write=lock_other)

        def work(db: sqlite3.Connection) -> None:
            here, ours = self._read_all(db)
            for session_id, started_at in started.items():
                if session_id not in here:
                    _insert_session(db, session_id, started_at)
                elif started_at < here[session_id]:
                    db.execute(
                        "UPDATE sessions SET started_at = ? WHERE id = ?", (started_at, session_id)
                    )
                mine = [row for _, row in ours.get(session_id, [])]
                # Counted, so that a question really asked twice in one history stays twice.
                known = Counter(mine)
                new = []
                for _, row in theirs.get(session_id, []):
                    if known[row]:
                        known[row] -= 1
                    else:
                        new.append(row)
                if not new:
                    continue
                db.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
                merged = sorted([*mine, *new], key=lambda row: row[2])  # by asked_at; stable
                for number, row in enumerate(merged, start=1):
                    _insert_turn(db, session_id, number, row)

        self._run(work, None, write=True)

    # --- running an operation ----------------------------------------------------------

    def _run(self, work: Callable[[sqlite3.Connection], _T], empty: _T, write: bool = False) -> _T:
        """Run ``work`` in one transaction, trying for up to ``BUSY_SECONDS``.

        Returns ``empty`` without creating anything when reading a file that does not exist.
        A try that fails is rolled back completely, so trying again cannot store a turn twice.
        """
        deadline = time.monotonic() + BUSY_SECONDS
        with self._lock:
            while True:
                if self._closed:
                    raise HistoryError("the history was closed with close().")
                try:
                    if self.path is None:
                        if self._memory is None:
                            if not write:
                                return empty
                            self._memory = sqlite3.connect(
                                ":memory:", isolation_level=None, check_same_thread=False
                            )
                            _create(self._memory)
                        return _transaction(self._memory, work, write)
                    return self._run_file(work, empty, write, deadline)
                except (_MovedError, FileNotFoundError):
                    problem = "its folder does not exist"
                except sqlite3.Error as error:
                    if _is_busy(error):
                        problem = "another program is writing to it"
                    else:
                        raise self._translate(error) from None
                except UnicodeError:
                    raise HistoryError(
                        f"{self._name()} cannot store this text: it holds invalid characters."
                    ) from None
                except OSError as error:
                    raise HistoryError(
                        f"{self._name()} cannot be used: {error.strerror or type(error).__name__}."
                    ) from error
                if time.monotonic() >= deadline:
                    state = "is busy" if "another" in problem else "cannot be used"
                    raise HistoryError(f"{self._name()} {state}: {problem}.")
                time.sleep(_RETRY_SECONDS)

    def _run_file(
        self, work: Callable[[sqlite3.Connection], _T], empty: _T, write: bool, deadline: float
    ) -> _T:
        assert self.path is not None
        path = self.path
        if not self.path.parent.is_dir():
            raise _MovedError
        for name in HISTORY_FILES:
            member = self.path.with_name(name)
            if os.path.lexists(member) and not stat.S_ISREG(member.lstat().st_mode):
                raise HistoryError(f"{member} is a link or not a regular file.")
        if not self.path.exists():
            if not write:
                return empty
            # Only the owner may read it, like the other files of a save.
            os.close(os.open(self.path, os.O_WRONLY | os.O_CREAT, 0o600))
        opened = _identity(path)
        committing = False

        def still_here(db: sqlite3.Connection) -> _T:
            # Another program may have replaced the folder since the file was opened. This runs
            # inside the transaction, and save() reads the old file once more under its lock,
            # so a turn is never written to a file that is about to be deleted.
            if _identity(path) != opened:
                raise _MovedError
            result = work(db)
            nonlocal committing
            committing = write
            return result

        wait = max(0.0, deadline - time.monotonic())
        try:
            with closing(sqlite3.connect(path, timeout=wait, isolation_level=None)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                # Cleared conversations are overwritten in the file, not only unlinked.
                db.execute("PRAGMA secure_delete=ON")
                if not self._check(db):
                    if not write:
                        return empty
                    _create(db)
                    self._check(db)
                return _transaction(db, still_here, write)
        except sqlite3.Error as error:
            # save() may have moved the folder away just then, and the new one can be back
            # already. SQLite then finds no file or no place for its side files, or reports an
            # I/O error (seen on macOS). Before the commit nothing was stored, so trying again
            # is safe. After it the turn may be stored, and a second try could store it twice.
            if committing or _is_busy(error):
                raise
            if not path.exists() or (_code(error) in _MOVED_CODES and _identity(path) != opened):
                raise _MovedError from None
            raise

    def _check(self, db: sqlite3.Connection) -> bool:
        """Check that the open file is a history we can use; ``False`` if it is still empty.

        The whole-file check runs once per file, the cheap ones every time.
        """
        assert self.path is not None
        # Read together: another program may be creating the tables at this moment.
        objects, application, version = _transaction(db, _read_marks, write=False)
        if not objects and application == 0 and version == 0:
            return False
        if application != APPLICATION_ID:
            raise HistoryError(f"{self._name()} is not a chatboxrag history file.")
        if version > SCHEMA_VERSION:
            raise HistoryError(
                f"{self._name()} was made by a newer chatboxrag (history version {version}; "
                f"this one reads {SCHEMA_VERSION}). Upgrade to read it."
            )
        if version != SCHEMA_VERSION:
            raise self._damaged("unknown history version")
        identity = _identity(self.path)
        if self._checked != identity:
            if db.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
                raise self._damaged("quick_check failed")
            self._checked = identity
        if objects != _SCHEMA:
            raise self._damaged("it does not hold exactly the expected tables")
        return True

    # --- checking rows -----------------------------------------------------------------

    def _read_all(self, db: sqlite3.Connection) -> _Rows:
        """Every session (id to start time) and its numbered turns, all checked."""
        started: dict[str, str] = {}
        for session_id, started_at in db.execute("SELECT id, started_at FROM sessions"):
            if not isinstance(session_id, str) or not session_id:
                raise self._damaged("a session has no valid id")
            self._time(started_at)
            started[session_id] = started_at
        turns: dict[str, list[tuple[int, _Content]]] = {}
        for row in db.execute(
            f"SELECT session_id, turn, {_COLUMNS} FROM turns ORDER BY session_id, turn"
        ):
            if row[0] not in started:
                raise self._damaged("a turn belongs to no session")
            self._turn(row[0], row[1], tuple(row[2:]))
            turns.setdefault(row[0], []).append((row[1], tuple(row[2:])))
        return started, turns

    def _turn(self, session_id: str, number: object, content: _Content) -> Turn:
        """One stored turn as an object; SQLite does not enforce types, so check them."""
        question, answer, asked_at, llm, sources, route, sql = content
        texts = (question, answer, llm, sources)
        if (
            not isinstance(number, int)
            or any(not isinstance(text, str) for text in texts)
            or any(text is not None and not isinstance(text, str) for text in (route, sql))
        ):
            raise self._damaged("a turn has a value of the wrong type")
        try:
            return Turn(
                session_id=session_id,
                turn=number,
                question=question,
                answer=answer,
                asked_at=self._time(asked_at),
                sources=_parse_sources(sources),
                llm=llm,
                route=None if route is None else _parse_route(route),
                sql=sql,
            )
        except (ValueError, TypeError, KeyError, RecursionError):
            raise self._damaged("the sources or route of a turn cannot be read") from None

    def _time(self, value: object) -> datetime:
        try:
            moment = datetime.fromisoformat(value)  # type: ignore[arg-type]
        except (ValueError, TypeError):
            raise self._damaged("a time cannot be read") from None
        if moment.tzinfo is None:
            raise self._damaged("a time has no time zone")
        return moment

    # --- messages ------------------------------------------------------------------------

    def _name(self) -> str:
        return "the history in memory" if self.path is None else f"history file '{self.path}'"

    def _damaged(self, what: str) -> HistoryError:
        return HistoryError(
            f"{self._name()} is damaged ({what}); it was not changed. "
            "Move it away to start a new history."
        )

    def _translate(self, error: sqlite3.Error) -> HistoryError:
        """SQLite's error as ours. Its text is used only when it cannot quote a stored value."""
        name = getattr(error, "sqlite_errorname", None) or ""
        if name.startswith(("SQLITE_NOTADB", "SQLITE_CORRUPT")):
            return self._damaged(str(error))
        if name:
            return HistoryError(f"{self._name()} cannot be used: {error} ({name}).")
        return self._damaged("a value cannot be read")


def record_stream(answer: AnswerStream, store: Callable[[str], object]) -> Generator[str]:
    """Pass the pieces on; give the whole text to ``store`` only if it was read to the end."""
    parts = []
    try:
        for piece in answer:
            parts.append(piece)
            yield piece
    finally:
        answer.close()
    store("".join(parts))


def _read_marks(db: sqlite3.Connection) -> tuple[set[tuple[Any, ...]], int, int]:
    """What shows whose file this is: the objects in it, the application id and the version."""
    return (
        set(db.execute("SELECT type, name, tbl_name, sql FROM sqlite_master")),
        db.execute("PRAGMA application_id").fetchone()[0],
        db.execute("PRAGMA user_version").fetchone()[0],
    )


def _create(db: sqlite3.Connection) -> None:
    """Make the tables, unless another program did so first."""
    try:
        # Stays in the file. Where WAL is not possible (network drives) SQLite keeps DELETE.
        db.execute("PRAGMA journal_mode=WAL").fetchone()
    except sqlite3.OperationalError as error:
        if not _is_busy(error):
            db.execute("PRAGMA journal_mode=DELETE").fetchone()

    def work(inner: sqlite3.Connection) -> None:
        if inner.execute("SELECT 1 FROM sqlite_master").fetchone():
            return
        for sql in _TABLES.values():
            inner.execute(sql)
        inner.execute(f"PRAGMA application_id={APPLICATION_ID}")
        inner.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    _transaction(db, work, write=True)


def _transaction(
    db: sqlite3.Connection, work: Callable[[sqlite3.Connection], _T], write: bool
) -> _T:
    """All of ``work`` or nothing. A writer takes the lock first, so its reads stay true."""
    db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        result = work(db)
        db.execute("COMMIT")
        return result
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise


def _insert_session(db: sqlite3.Connection, session_id: str, started_at: str) -> None:
    db.execute("INSERT OR IGNORE INTO sessions VALUES (?, ?)", (session_id, started_at))


def _insert_turn(db: sqlite3.Connection, session_id: str, number: int, content: _Content) -> None:
    db.execute(
        f"INSERT INTO turns (session_id, turn, {_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, number, *content),
    )


def _content(turn: Turn) -> _Content:
    """The stored columns of a turn. Equal turns give equal values."""
    refs = [{"file": s.file, "page": s.page, "page_end": s.page_end} for s in turn.sources]
    route = turn.route and {
        "source": turn.route.source,
        "decided_by": turn.route.decided_by,
        "reason": turn.route.reason,
    }
    return (
        turn.question,
        turn.answer,
        _iso(turn.asked_at),
        turn.llm,
        json.dumps(refs),
        None if route is None else json.dumps(route),
        turn.sql,
    )


def _contains(session: list[_Content], contents: list[_Content]) -> bool:
    """Whether ``session`` has all of ``contents``, in this order."""
    rest = iter(session)
    return all(content in rest for content in contents)


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def _is_busy(error: sqlite3.Error) -> bool:
    return _code(error) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _code(error: sqlite3.Error) -> int | None:
    """SQLite's main error code, without the extra detail in the higher bits."""
    code = getattr(error, "sqlite_errorcode", None)
    return None if code is None else code & 0xFF


def _parse_sources(text: str) -> list[TurnSource]:
    found = []
    for item in json.loads(text):
        file, page, page_end = item["file"], item["page"], item["page_end"]
        if not isinstance(file, str) or type(page) is not int or type(page_end) is not int:
            raise ValueError("wrong type")
        found.append(TurnSource(file=file, page=page, page_end=page_end))
    return found


def _parse_route(text: str) -> Route:
    raw = json.loads(text)
    source, decided_by, reason = raw["source"], raw["decided_by"], raw["reason"]
    if (
        source not in get_args(RouteSource)
        or decided_by not in get_args(RouteDecision)
        or not isinstance(reason, str)
    ):
        raise ValueError("unknown route")
    return Route(source=source, decided_by=decided_by, reason=reason)


def _title(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= _TITLE_CHARS else text[: _TITLE_CHARS - 3] + "..."


def _iso(moment: datetime) -> str:
    # Always the same length, so the text sorts by time.
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _now() -> str:
    return _iso(datetime.now(UTC))
