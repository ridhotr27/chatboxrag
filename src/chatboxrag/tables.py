"""Table import and storage, in DuckDB.

Needs the ``[tables]`` extra. ``duckdb`` and ``openpyxl`` are imported only when a table method
runs, so the base install never loads them.

The tables of one index are in one DuckDB file. An index that was never saved has a private
working file; after ``load()`` the file in the save folder is read, and copied to a working file
before the first change. The file is opened for each operation and closed again: Windows cannot
replace a folder while a file in it is open.

Table files are untrusted, also those in a save folder. Every connection has external access,
extension installs and setting changes switched off, and may only touch the files it is given.
Error texts of DuckDB and openpyxl can quote cells, so they are never passed on.
"""

import codecs
import contextlib
import csv
import datetime as dt
import functools
import hashlib
import importlib
import itertools
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import weakref
import zipfile
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, ParamSpec, TypeVar

from chatboxrag.catalog import check_meanings, clean_text
from chatboxrag.errors import (
    ChatboxRAGError,
    ConfigError,
    ExtraNotInstalledError,
    TableError,
    did_you_mean,
)
from chatboxrag.recommend import (
    CODE_MAX_VALUES,
    CODE_SCAN_SECONDS,
    TABLE_WARN_BYTES,
    ColumnStats,
    TableStats,
)
from chatboxrag.types import TableInfo

TABLE_NAME = re.compile(r"[a-z_][a-z0-9_]{0,62}")
MAX_NAME = 63
MAX_SIDECAR_BYTES = 1 << 20
MAX_TABLES = 100
MAX_COLUMNS = 1000
MAX_COLUMN_NAME = 200
# In one .rag file. A tiny Parquet file can hold billions of repeated rows.
MAX_EXPORT_ROWS = 100_000_000
VALUES_PER_COLUMN = 200
VALUE_CHARS = 100
VALUES_BYTES = 500_000  # per table, as JSON

SUFFIXES = (".csv", ".tsv", ".parquet", ".xlsx", ".xlsm")
# The column types a stored table may have.
COLUMN_TYPE = re.compile(
    r"BOOLEAN|U?(TINYINT|SMALLINT|INTEGER|BIGINT)|FLOAT|DOUBLE|DECIMAL\(\d{1,2},\d{1,2}\)"
    r"|VARCHAR|DATE|TIME|TIMESTAMP"
)
# Files that DuckDB versions from 1.2 on can read; by default 2.0 writes files 1.x cannot open.
_STORAGE_VERSION = "v1.2.0"
_SAFE = {
    "autoinstall_known_extensions": "false",
    "autoload_known_extensions": "false",
    "allow_community_extensions": "false",
}
QUERY_MEMORY = "1 GB"
_QUERY = {
    "threads": "2",
    "memory_limit": QUERY_MEMORY,
    "temp_directory": "",  # nothing is written to disk
    "python_enable_replacements": "false",  # a table name never means a Python variable
}
_CSV_OPTIONS = (
    "delim={delim}, skip={skip}, header=true, quote='\"', escape='\"', comment='', "
    "null_padding=false, ignore_errors=false, strict_mode=true, sample_size=-1"
)
_DELIMITERS = ",;\t|"
_BLOCK = 1 << 20
_BATCH = 5_000  # workbook rows written at a time
# Workbook parts that unpack more than this are refused. Normal sheets reach about 15 to 1.
_MAX_RATIO = 100
_RATIO_FLOOR = 1 << 20
_MAX_PARTS = 10_000
_WATCH_SECONDS = 0.5
_EXCEL_ERRORS = frozenset(
    ("#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A", "#GETTING_DATA")
)

# Types whose values can be codes, next to VARCHAR.
_WHOLE_NUMBERS = frozenset(
    {
        *("TINYINT", "SMALLINT", "INTEGER", "BIGINT"),
        *("UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT"),
    }
)

_P = ParamSpec("_P")
_T = TypeVar("_T")


@dataclass(frozen=True)
class TableRecord:
    """What ``tables.json`` holds for one table. ``values`` is used by routing."""

    info: TableInfo
    values: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Loaded:
    """A table read into a staging table, not yet part of the index."""

    stage: str
    record: TableRecord
    sheet: str | None = None


# --- the optional packages ---------------------------------------------------------------------


def _extra(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ExtraNotInstalledError(
            "table support needs the [tables] extra: pip install 'chatboxrag[tables]'"
        ) from exc


def load_duckdb() -> Any:
    """The ``duckdb`` module, imported when it is first needed."""
    return _extra("duckdb")


def require_extra() -> None:
    """Raise ``ExtraNotInstalledError`` when DuckDB is missing."""
    _extra("duckdb")


def extra_installed() -> bool:
    """Whether tables can be stored here."""
    try:
        require_extra()
    except ExtraNotInstalledError:
        return False
    return True


def _openpyxl() -> Any:
    _extra("defusedxml")
    module = _extra("openpyxl")
    if not module.DEFUSEDXML:  # switched off with an environment variable of openpyxl
        raise TableError(
            "openpyxl does not use defusedxml here (OPENPYXL_DEFUSEDXML is off), so workbooks "
            "are not read: an XML attack in one would not be stopped."
        )
    return module


# --- connections -------------------------------------------------------------------------------


@contextlib.contextmanager
def _connect(
    path: Path, *, read_only: bool = False, files: Sequence[Path] = (), query: bool = False
) -> Generator[Any]:
    """A locked-down connection that can touch its own file and ``files``, nothing else.

    ``query``: for SQL written by a model. Read-only, with limits and without temporary files.
    """
    read_only = read_only or query
    duckdb = _extra("duckdb")
    config = dict(_SAFE)
    if not read_only:
        config["storage_compatibility_version"] = _STORAGE_VERSION
    elif query:
        config |= _QUERY
    elif not files:
        config["enable_external_access"] = "false"
    db = duckdb.connect(str(path), read_only=read_only, config=config)
    try:
        if files:
            # Works only with SET, and only before external access is switched off.
            db.execute(f"SET allowed_paths=[{', '.join(_text(str(f)) for f in files)}]")
            db.execute("SET enable_external_access=false")
        elif query or not read_only:  # not as an option: temp_directory would be refused
            db.execute("SET enable_external_access=false")
        db.execute("SET enable_progress_bar=false")  # it would print
        db.execute("SET lock_configuration=true")
        yield db
    finally:
        db.close()


@contextlib.contextmanager
def _transaction(db: Any) -> Generator[None]:
    db.execute("BEGIN")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        with contextlib.suppress(Exception):
            db.execute("ROLLBACK")
        raise


@contextlib.contextmanager
def _size_watch(db: Any, path: Path, limit: int) -> Generator[None]:
    """Stop the running statement when the database file grows beyond ``limit`` bytes."""
    done = threading.Event()
    too_big = False

    def watch() -> None:
        nonlocal too_big
        while not done.wait(_WATCH_SECONDS):
            size = 0
            for name in (path, Path(f"{path}.wal")):
                with contextlib.suppress(OSError):
                    size += name.stat().st_size
            if size > limit:
                too_big = True
                db.interrupt()

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    except Exception as exc:
        if too_big:
            raise TableError(
                f"the tables grow beyond {limit:,} bytes when unpacked; raise max_tables_bytes "
                "to allow it."
            ) from exc
        raise
    finally:
        done.set()
        thread.join()


def _guarded(method: Callable[_P, _T]) -> Callable[_P, _T]:
    """Turn DuckDB and file errors into a ``TableError`` that quotes no cell."""

    @functools.wraps(method)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return method(*args, **kwargs)
        except ChatboxRAGError:
            raise
        except OSError as exc:
            reason = exc.strerror or type(exc).__name__
            raise TableError(f"the tables cannot be used: {reason}.") from exc
        except Exception as exc:
            if not isinstance(exc, _extra("duckdb").Error):
                raise
            raise TableError(f"the tables cannot be used ({type(exc).__name__}).") from None

    return wrapper


def _text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def quote(name: str) -> str:
    """An SQL name in double quotes."""
    return '"' + name.replace('"', '""') + '"'


# --- storage -----------------------------------------------------------------------------------


class TableStore:
    """The tables of one index."""

    def __init__(self, saved: Path | None = None, records: Iterable[TableRecord] = ()) -> None:
        """Without arguments: no tables. ``open_saved`` checks a file in a save folder first."""
        self._records = {record.info.name: record for record in records}
        self._saved = saved
        self._stamp = None if saved is None else _stamp(saved)
        self._folder: Path | None = None
        self._cleanup: Callable[[], object] = lambda: None
        self._leftovers = False  # the working file may still hold data of dropped tables
        self._lock = threading.RLock()
        self._querying = threading.Lock()

    @classmethod
    @_guarded
    def open_saved(cls, path: Path, records: Sequence[TableRecord]) -> "TableStore":
        """Use the ``tables.duckdb`` of a save folder after checking it completely.

        Raises:
            TableError: It is damaged, or holds anything but the listed tables.
        """
        path = path.absolute()
        if os.path.lexists(f"{path}.wal"):
            # DuckDB would replay it, and no checksum covers it.
            raise TableError(f"{path.name}.wal is in the folder; save() never leaves one there.")
        store = cls(path, records)
        check_database(path, records)
        return store

    def close(self) -> None:
        """Delete the working file."""
        with self._lock:
            self._records = {}
            self._saved = None
            self._cleanup()

    def names(self) -> list[str]:
        """Table names, sorted."""
        return sorted(self._records)

    def records(self) -> list[TableRecord]:
        """Every table, sorted by name."""
        return [self._records[name] for name in self.names()]

    # --- questions ---------------------------------------------------------------------------

    @contextlib.contextmanager
    def query_connection(self, *, wait: float) -> Generator[Any]:
        """A read-only connection for SQL written by a model, which ``sql.py`` checks first.

        One at a time: DuckDB shares the settings of connections to the same file. A query that
        could not be stopped still holds it; after ``wait`` seconds that is an error.

        Raises:
            TableError: The file was moved or changed, or an earlier query is still running.
        """
        if not self._querying.acquire(timeout=wait):
            raise TableError("an earlier table query is still running; try again later.")
        try:
            with self._lock:
                if self._saved is not None:
                    self._check_unchanged()
                path = self._saved or self._working()
            with _connect(path, query=True) as db:
                yield db
        finally:
            self._querying.release()

    @_guarded
    def samples(self, count: int, *, wait: float) -> dict[str, list[tuple[Any, ...]]]:
        """The first ``count`` rows of every table."""
        with self.query_connection(wait=wait) as db:
            return {
                name: db.execute(f"SELECT * FROM {quote(name)} LIMIT {count:d}").fetchall()
                for name in self.names()
            }

    def describe(
        self, name: str, description: str | None, columns: Mapping[str, object] | None
    ) -> None:
        """Change what is said about a table; its data is not touched.

        Args:
            name: The table.
            description: The new description, already checked; ``None`` keeps the old one.
            columns: Meanings to add or replace; ``None`` as a meaning removes it.

        Raises:
            ConfigError: There is no such table or column, or a meaning is invalid.
        """
        with self._lock:
            record = self._records.get(name) if isinstance(name, str) else None
            if record is None:
                raise ConfigError(f"there is no table {name!r}.{did_you_mean(name, self.names())}")
            info = record.info
            meanings = _merge_meanings(info, {} if columns is None else columns)
            if description is None:
                description = info.description
            changed = replace(info, description=description, meanings=meanings)
            self._records[name] = replace(record, info=changed)

    @_guarded
    def column_stats(
        self, *, seconds: float = CODE_SCAN_SECONDS
    ) -> tuple[list[TableStats], int, int]:
        """Counts for every column without a description. No value leaves this method.

        Counting stops when the time is up.

        Returns:
            The counts per table; how many of the columns that can hold codes were looked at;
            and how many of those there are.
        """
        records = self.records()
        todo = [
            (record.info.name, name, kind)
            for record in records
            for name, kind in record.info.columns
            if name not in record.info.meanings and (kind == "VARCHAR" or kind in _WHOLE_NUMBERS)
        ]
        found: dict[tuple[str, str], tuple[int, int]] = {}
        if todo:
            with self.query_connection(wait=1.0) as db:
                found = _count_values(db, todo, seconds)
        tables = []
        for info in (record.info for record in records):
            columns = [
                ColumnStats(name, kind in _WHOLE_NUMBERS, *found.get((info.name, name), (None, 0)))
                for name, kind in info.columns
                if name not in info.meanings
            ]
            tables.append(TableStats(info.name, info.n_rows, columns))
        return tables, len(found), len(todo)

    # --- changing ----------------------------------------------------------------------------

    @_guarded
    def add(
        self,
        path: Path,
        name: str | None,
        sheet: str | None,
        max_bytes: int,
        description: str = "",
        meanings: Mapping[str, str] | None = None,
    ) -> tuple[list[TableInfo], list[str]]:
        """Read a file into one or more new tables: all of them or none.

        ``meanings`` explains columns; more of them are read from ``<file stem>.columns.json``.

        Returns the new tables and texts the user should be warned with.
        """
        path = Path(path).absolute()
        kind = path.suffix.lower()
        if name is not None:
            _check_name(name)
        if sheet is not None and kind not in (".xlsx", ".xlsm"):
            raise ConfigError("sheet= is only for Excel workbooks.")
        _check_kind(path)
        size = path.stat().st_size
        if size > max_bytes:
            raise TableError(
                f"{path.name} is {size:,} bytes; the limit is {max_bytes:,}. Raise "
                "max_table_bytes to allow it."
            )
        notes = []
        if size > TABLE_WARN_BYTES:
            notes.append(
                f"{path.name} is {size / 1e6:,.0f} MB: reading it and answering questions "
                "about it can be slow."
            )
        sidecar = _read_sidecar(path)
        info = TableInfo(
            name="", file=path.name, sheet=None, file_hash="", n_rows=0, columns=[], size_bytes=size
        )
        with self._lock:
            working = self._working()
            clean = not self._leftovers
            with _connect(working, files=[path]) as db:
                self._leftovers = True  # a failure leaves rows behind
                with _transaction(db):
                    info = replace(info, file_hash=_file_hash(path, text=kind in (".csv", ".tsv")))
                    if kind == ".parquet":
                        loaded = [_read_parquet(db, path, info, notes)]
                    elif kind in (".csv", ".tsv"):
                        loaded = [_read_csv(db, path, info, notes)]
                    else:
                        loaded = _read_workbook(db, path, sheet, info, notes)
                    records = self._name_tables(db, loaded, name, path.stem)
                    records = _explain(records, description, meanings or {}, sidecar, notes)
            self._records.update({record.info.name: record for record in records})
            # Sheets are read through a text table that was dropped again.
            self._leftovers = not clean or kind in (".xlsx", ".xlsm")
        return [record.info for record in records], notes

    def _name_tables(
        self, db: Any, loaded: list[_Loaded], name: str | None, stem: str
    ) -> list[TableRecord]:
        """Give staging tables their final names."""
        if len(self._records) + len(loaded) > MAX_TABLES:
            raise TableError(f"an index holds at most {MAX_TABLES} tables.")
        reserved = {
            row[0]
            for row in db.execute(
                "SELECT keyword_name FROM duckdb_keywords() WHERE keyword_category = 'reserved'"
            ).fetchall()
        }
        if name in reserved:
            raise ConfigError(f"name={name!r} is a reserved SQL word; choose another name.")
        records: list[TableRecord] = []
        used: set[str] = set()
        for item in loaded:
            if name is not None and (item.sheet is None or len(loaded) == 1):
                final = name
            else:
                base = stem if name is None else name
                final = identifier(base if item.sheet is None else f"{base}_{item.sheet}")
                if final in reserved:
                    final += "_"
            final = _unique(final, used, MAX_NAME)
            used.add(final)
            if final in self._records:
                raise ConfigError(
                    f"there is already a table named {final!r}. Call remove_table({final!r}) "
                    "first, or pass another name=."
                )
            db.execute(f"ALTER TABLE {quote(item.stage)} RENAME TO {quote(final)}")
            records.append(
                replace(item.record, info=replace(item.record.info, name=final, sheet=item.sheet))
            )
        return records

    @_guarded
    def remove(self, name: str) -> bool:
        """Delete a table. ``False`` if there is none with that name."""
        with self._lock:
            if name not in self._records:
                return False
            with _connect(self._working()) as db:
                db.execute(f"DROP TABLE {quote(name)}")
            del self._records[name]
            self._leftovers = True
            return True

    # --- save and export -----------------------------------------------------------------------

    @_guarded
    def database(self) -> Path:
        """The closed database file, ready to be copied. It holds nothing but the tables."""
        with self._lock:
            if self._saved is not None:
                self._check_unchanged()
                return self._saved
            working = self._working()
            if self._leftovers:
                # DuckDB only marks the space of a dropped table as free: its rows would travel
                # along in the save. A fresh copy has none of them.
                fresh = working.with_name("fresh.duckdb")
                fresh.unlink(missing_ok=True)
                # DuckDB also looks for a .wal file next to the one it attaches.
                with _connect(fresh, files=[working, Path(f"{working}.wal")]) as db:
                    db.execute(f"ATTACH {_text(str(working))} AS old (READ_ONLY)")
                    for name in self.names():
                        table = quote(name)
                        db.execute(f"CREATE TABLE {table} AS SELECT * FROM old.{table}")
                    db.execute("DETACH old")
                os.replace(fresh, working)
                self._leftovers = False
            return working

    def saved_to(self, path: Path) -> None:
        """``save()`` replaced the file at ``path``; keep using it if it was in use."""
        path = path.absolute()
        with self._lock:
            if self._saved == path:
                self._stamp = _stamp(path)

    @_guarded
    def export_parquet(self, folder: Path) -> dict[str, Path]:
        """Write every table to a Parquet file in ``folder``; paths by table name."""
        with self._lock:
            rows = sum(record.info.n_rows for record in self._records.values())
            if rows > MAX_EXPORT_ROWS:
                raise TableError(
                    f"the tables have {rows:,} rows; a .rag file can hold {MAX_EXPORT_ROWS:,}. "
                    "Use save() instead."
                )
            if not self._records:
                return {}
            files = {n: folder.absolute() / f"{i}.parquet" for i, n in enumerate(self.names())}
            source = self.database()
            with _connect(source, read_only=True, files=list(files.values())) as db:
                for name, file in files.items():
                    db.execute(
                        f"COPY {quote(name)} TO {_text(str(file))} "
                        "(FORMAT parquet, COMPRESSION zstd, USE_TMP_FILE false)"
                    )
            return files

    # --- import from a .rag file ------------------------------------------------------------------

    def plan_import(self, records: Sequence[TableRecord], replace_old: bool) -> list[TableRecord]:
        """The tables of a file that are not here yet.

        Raises:
            ConfigError: A different table has the same name and ``replace_old`` is false.
            TableError: There would be too many tables.
        """
        wanted = []
        for record in records:
            mine = self._records.get(record.info.name)
            if mine is not None and _same_table(mine.info, record.info) and not replace_old:
                continue
            if mine is not None and not replace_old:
                raise ConfigError(
                    f"a different table named {record.info.name!r} is already here. Pass "
                    "replace=True to replace it, or remove_table() it first."
                )
            wanted.append(record)
        if len({*self._records, *(r.info.name for r in wanted)}) > MAX_TABLES:
            raise TableError(f"an index holds at most {MAX_TABLES} tables.")
        return wanted

    @_guarded
    def stage_import(
        self, records: Sequence[TableRecord], files: Mapping[str, Path], max_bytes: int
    ) -> list[_Loaded]:
        """Read Parquet files from a ``.rag`` into staging tables and check them."""
        if not records:
            return []
        with self._lock:
            working = self._working()
            paths = [files[record.info.name].absolute() for record in records]
            staged = []
            with _connect(working, files=paths) as db:
                self._leftovers = True
                with _size_watch(db, working, max_bytes), _transaction(db):
                    for number, (record, path) in enumerate(zip(records, paths, strict=True)):
                        stage = f"import {number}"
                        info = record.info
                        # The limit holds even if the file lies about its number of rows.
                        db.execute(
                            f"CREATE TABLE {quote(stage)} AS SELECT * FROM "
                            f"read_parquet({_text(str(path))}, hive_partitioning=false) "
                            f"LIMIT {info.n_rows + 1}"
                        )
                        if _columns(db, stage) != info.columns:
                            raise TableError(
                                f"table {info.name!r} in the file does not have the listed columns."
                            )
                        if _count(db, stage) != info.n_rows:
                            raise TableError(
                                f"table {info.name!r} in the file does not have the listed "
                                f"{info.n_rows:,} rows."
                            )
                        # Computed here, so a file cannot bring false ones.
                        values = _distinct_values(db, stage, info.columns)
                        staged.append(_Loaded(stage, TableRecord(info, values)))
            return staged

    @_guarded
    def commit_import(self, staged: Sequence[_Loaded]) -> list[str]:
        """Make staged tables real, replacing those with the same name. Returns the new names."""
        if not staged:
            return []
        with self._lock:
            with _connect(self._working()) as db, _transaction(db):
                for item in staged:
                    name = quote(item.record.info.name)
                    db.execute(f"DROP TABLE IF EXISTS {name}")
                    db.execute(f"ALTER TABLE {quote(item.stage)} RENAME TO {name}")
            new = [i.record.info.name for i in staged if i.record.info.name not in self._records]
            self._records.update({item.record.info.name: item.record for item in staged})
            return new

    def discard_import(self, staged: Sequence[_Loaded]) -> None:
        """Forget staged tables after a failed import (best effort)."""
        if not staged:
            return
        with self._lock, contextlib.suppress(Exception), _connect(self._working()) as db:
            for item in staged:
                db.execute(f"DROP TABLE IF EXISTS {quote(item.stage)}")

    # --- files ------------------------------------------------------------------------------------

    def _working(self) -> Path:
        """The private file that may be changed; made from the saved one when needed."""
        if self._folder is None:
            folder = Path(tempfile.mkdtemp(prefix="chatboxrag-tables-"))
            # Also runs when the object is garbage collected and when Python exits.
            cleanup = weakref.finalize(self, shutil.rmtree, folder, ignore_errors=True)
            try:
                if self._saved is not None:
                    self._check_unchanged()
                    shutil.copyfile(self._saved, folder / "tables.duckdb")
                    self._check_unchanged()
            except BaseException:
                cleanup()
                raise
            self._folder, self._cleanup, self._saved = folder, cleanup, None
        return self._folder / "tables.duckdb"

    def _check_unchanged(self) -> None:
        assert self._saved is not None
        if not self._saved.exists() or _stamp(self._saved) != self._stamp:
            raise TableError(
                f"{self._saved} was moved or changed by another program after it was loaded. "
                "Load the index again."
            )


def _same_table(one: TableInfo, two: TableInfo) -> bool:
    return (one.file_hash, one.sheet, one.columns, one.n_rows) == (
        two.file_hash,
        two.sheet,
        two.columns,
        two.n_rows,
    )


def _stamp(path: Path) -> tuple[int, int, int]:
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ino


# --- checking a database file ------------------------------------------------------------------

# What must not exist in the file. Views and macros could run when a table is queried.
_FORBIDDEN = {
    "view": "SELECT count(*) FROM duckdb_views() WHERE NOT internal",
    "macro": "SELECT count(*) FROM duckdb_functions() WHERE NOT internal",
    "sequence": "SELECT count(*) FROM duckdb_sequences()",
    "schema": "SELECT count(*) FROM duckdb_schemas() WHERE NOT internal",
    "type": "SELECT count(*) FROM duckdb_types() WHERE NOT internal",
    "index": "SELECT count(*) FROM duckdb_indexes()",
    "constraint": "SELECT count(*) FROM duckdb_constraints()",
    "default or generated column": (
        "SELECT count(*) FROM duckdb_columns() WHERE NOT internal AND column_default IS NOT NULL"
    ),
}


def check_database(path: Path, records: Sequence[TableRecord]) -> None:
    """Require that a DuckDB file holds exactly the listed tables and nothing else."""
    with _connect(path, read_only=True) as db:
        for what, query in _FORBIDDEN.items():
            if db.execute(query).fetchone()[0]:
                raise TableError(f"{path.name} holds a {what}; only plain tables are allowed.")
        found = {row[0] for row in db.execute("SELECT table_name FROM duckdb_tables()").fetchall()}
        if found != {record.info.name for record in records}:
            raise TableError(f"{path.name} does not hold exactly the tables listed in tables.json.")
        for record in records:
            info = record.info
            if _columns(db, info.name) != info.columns or _count(db, info.name) != info.n_rows:
                raise TableError(
                    f"table {info.name!r} in {path.name} does not have the listed columns and rows."
                )


def _columns(db: Any, table: str) -> list[tuple[str, str]]:
    rows = db.execute(
        "SELECT column_name, data_type FROM duckdb_columns() WHERE table_name = ? "
        "AND NOT internal ORDER BY column_index",
        [table],
    ).fetchall()
    return [(name, kind) for name, kind in rows]


def _count(db: Any, table: str) -> int:
    return int(db.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0])


def _distinct_values(
    db: Any, table: str, columns: Sequence[tuple[str, str]]
) -> dict[str, list[str]]:
    """The most frequent short values of each text column, for routing."""
    out: dict[str, list[str]] = {}
    room = VALUES_BYTES
    for name, kind in columns:
        if kind != "VARCHAR":
            continue
        column = quote(name)
        rows = db.execute(
            f"SELECT {column} FROM {quote(table)} "
            f"WHERE length({column}) BETWEEN 1 AND {VALUE_CHARS} "
            f"GROUP BY {column} ORDER BY count(*) DESC, {column} LIMIT {VALUES_PER_COLUMN}"
        ).fetchall()
        values = []
        for (value,) in rows:
            room -= len(json.dumps(value)) + 2
            if room < 0:
                break
            values.append(value)
        if values:
            out[name] = values
    return out


def _count_values(
    db: Any, columns: Sequence[tuple[str, str, str]], seconds: float
) -> dict[tuple[str, str], tuple[int, int]]:
    """Per table and column: different values (counting stops early) and the longest text."""
    found: dict[tuple[str, str], tuple[int, int]] = {}
    end = time.monotonic() + seconds
    timer = threading.Timer(seconds, db.interrupt)
    timer.daemon = True
    timer.start()
    try:
        for table, name, kind in columns:
            if time.monotonic() >= end:
                break
            column = quote(name)
            length = "max(length(v))" if kind == "VARCHAR" else "0"
            # LIMIT lets DuckDB stop early in a column with many different values.
            count, longest = db.execute(
                f"SELECT count(*), {length} FROM (SELECT DISTINCT {column} AS v "
                f"FROM {quote(table)} WHERE {column} IS NOT NULL LIMIT {CODE_MAX_VALUES + 1})"
            ).fetchone()
            found[table, name] = (int(count), int(longest or 0))
    except _extra("duckdb").InterruptException:
        pass  # the time is up
    finally:
        timer.cancel()
        timer.join()  # a late interrupt must not reach a closed connection
    return found


# --- descriptions ------------------------------------------------------------------------------


def _read_sidecar(path: Path) -> dict[str, str]:
    """Column meanings from ``<file stem>.columns.json`` next to a table file, if there is one."""
    file = path.with_name(f"{path.stem}.columns.json")
    if not file.is_file():
        return {}
    if file.stat().st_size > MAX_SIDECAR_BYTES:
        raise TableError(f"{file.name} is larger than {MAX_SIDECAR_BYTES:,} bytes.")
    try:
        return check_meanings(json.loads(file.read_bytes().decode("utf-8-sig")), file.name)
    except (ValueError, RecursionError):
        raise TableError(f"{file.name} is not valid JSON in UTF-8.") from None
    except ConfigError as exc:
        raise TableError(str(exc)) from None


def _explain(
    records: Sequence[TableRecord],
    description: str,
    given: Mapping[str, str],
    sidecar: Mapping[str, str],
    notes: list[str],
) -> list[TableRecord]:
    """Add the description and the column meanings to every table that has the columns."""
    columns = list(dict.fromkeys(name for r in records for name, _ in r.info.columns))
    known = {name.casefold() for name in columns}
    if unknown := [name for name in given if name.casefold() not in known]:
        raise ConfigError(
            f"columns= explains {unknown[0]!r}, but there is no such column."
            f"{did_you_mean(unknown[0], columns)}"
        )
    if unknown := [name for name in sidecar if name.casefold() not in known]:
        notes.append(
            f"{records[0].info.file}: its .columns.json explains columns that do not exist: "
            f"{', '.join(unknown[:10])}{', ...' if len(unknown) > 10 else ''}."
        )
    meanings = {
        name.casefold(): text for source in (sidecar, given) for name, text in source.items()
    }
    out = []
    for record in records:
        mine = {
            n: meanings[n.casefold()] for n, _ in record.info.columns if n.casefold() in meanings
        }
        out.append(
            replace(record, info=replace(record.info, description=description, meanings=mine))
        )
    return out


def _merge_meanings(info: TableInfo, columns: Mapping[str, object]) -> dict[str, str]:
    """The meanings of a table after ``columns``, in the order of its columns."""
    if not isinstance(columns, Mapping):
        raise ConfigError("columns= must map column names to their meanings.")
    names = [name for name, _ in info.columns]
    known = {name.casefold(): name for name in names}
    given = check_meanings({k: v for k, v in columns.items() if v is not None}, "columns=")
    changes: dict[str, str | None] = {}
    for column, text in [*given.items(), *((k, None) for k, v in columns.items() if v is None)]:
        found = known.get(clean_text(column).casefold()) if isinstance(column, str) else None
        if found is None:
            raise ConfigError(
                f"table {info.name!r} has no column {column!r}.{did_you_mean(column, names)}"
            )
        changes[found] = text
    merged = {**info.meanings, **changes}
    return {name: text for name in names if (text := merged.get(name)) is not None}


# --- names -------------------------------------------------------------------------------------


def _check_name(name: object) -> None:
    if not isinstance(name, str) or not TABLE_NAME.fullmatch(name):
        raise ConfigError(
            f"name={name!r} is not a valid table name: use 1 to {MAX_NAME} lowercase letters, "
            "digits and _, not starting with a digit."
        )


def identifier(text: str) -> str:
    """A table name made from a file or sheet name."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"[^a-z0-9]+", "_", plain).strip("_") or "table"
    return (f"t_{name}" if name[0].isdigit() else name)[:MAX_NAME]


def _unique(name: str, used: Iterable[str], limit: int) -> str:
    """``name``, or ``name_2``, ``name_3``, ... if it is used."""
    taken = set(used)
    result, number = name, 1
    while result in taken:
        number += 1
        ending = f"_{number}"
        result = name[: limit - len(ending)] + ending
    return result


def column_names(names: Iterable[object]) -> list[str]:
    """Usable column names: none empty, none twice (DuckDB ignores case)."""
    out: list[str] = []
    taken: set[str] = set()
    for number, value in enumerate(names, start=1):
        raw = "" if value is None else str(value)
        name = " ".join("".join(c if c.isprintable() else " " for c in raw).split())
        name = name[:MAX_COLUMN_NAME] or f"column_{number}"
        base, again = name, 1
        while name.casefold() in taken:
            again += 1
            name = f"{base[: MAX_COLUMN_NAME - 10]}_{again}"
        taken.add(name.casefold())
        out.append(name)
    return out


# --- reading files -----------------------------------------------------------------------------


def _check_kind(path: Path) -> None:
    if not path.is_file():
        raise TableError(f"{path} does not exist or is not a file.")
    kind = path.suffix.lower()
    if kind == ".xls":
        raise TableError(f"{path.name} is an old Excel file (.xls); save it as .xlsx first.")
    if kind not in SUFFIXES:
        raise TableError(f"{path.name} is not a table file: use {', '.join(SUFFIXES)}.")


def _file_hash(path: Path, *, text: bool) -> str:
    """SHA-256 of a file; with ``text`` it must also be UTF-8."""
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")()
    lines = 1
    with open(path, "rb") as stream:
        while block := stream.read(_BLOCK):
            digest.update(block)
            if text:
                try:
                    decoder.decode(block)
                except UnicodeDecodeError as exc:
                    line = lines + exc.object[: exc.start].count(b"\n")
                    raise TableError(
                        f"{path.name} is not UTF-8 text (line {line}). Save it as "
                        "'CSV UTF-8' and try again."
                    ) from None
                lines += block.count(b"\n")
    if text:
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            raise TableError(f"{path.name} ends in the middle of a character.") from None
    return digest.hexdigest()


def _finish(
    db: Any,
    source: str,
    stage: str,
    names: Sequence[object] | None,
    info: TableInfo,
    notes: list[str],
) -> TableRecord:
    """Copy ``source`` (SQL that can be selected from) into ``stage`` with allowed types."""
    found = [(row[0], row[1]) for row in db.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    if names is not None and len(names) != len(found):
        raise TableError(f"the header of {info.file} does not match its rows.")
    if len(found) > MAX_COLUMNS:
        raise TableError(f"{info.file} has {len(found):,} columns; the limit is {MAX_COLUMNS:,}.")
    final = column_names([name for name, _ in found] if names is None else names)
    parts, as_text = [], []
    for number, (name, (_, kind)) in enumerate(zip(final, found, strict=True)):
        value = f"c{number}"
        if kind in ("HUGEINT", "UHUGEINT"):
            value += "::DOUBLE"
        elif kind == "TIMESTAMP WITH TIME ZONE":
            value = f"({value} AT TIME ZONE 'UTC')::TIMESTAMP"
        elif kind.startswith("TIMESTAMP_"):
            value += "::TIMESTAMP"
        elif not COLUMN_TYPE.fullmatch(kind):
            value += "::VARCHAR"
            as_text.append(name)
        parts.append(f"{value} AS {quote(name)}")
    aliases = ", ".join(f"c{number}" for number in range(len(found)))
    db.execute(
        f"CREATE TABLE {quote(stage)} AS SELECT {', '.join(parts)} FROM {source} AS s({aliases})"
    )
    if as_text:
        notes.append(
            f"{info.file}: stored as text, because their type is not supported: "
            f"{', '.join(as_text[:10])}{', ...' if len(as_text) > 10 else ''}."
        )
    columns = _columns(db, stage)
    info = replace(info, n_rows=_count(db, stage), columns=columns)
    return TableRecord(info, _distinct_values(db, stage, columns))


def _read_parquet(db: Any, path: Path, info: TableInfo, notes: list[str]) -> _Loaded:
    source = f"read_parquet({_text(str(path))}, hive_partitioning=false)"
    try:
        return _Loaded("new", _finish(db, source, "new", None, info, notes))
    except _extra("duckdb").Error:
        raise TableError(f"{path.name} is not a readable Parquet file.") from None


def _read_csv(db: Any, path: Path, info: TableInfo, notes: list[str]) -> _Loaded:
    header, delimiter, skip = _csv_header(path)
    # Nothing about the layout is left to DuckDB's detection: for lines of unequal length it
    # can pick another line as the header and silently drop the ones before it.
    options = _CSV_OPTIONS.format(delim=_text(delimiter), skip=skip)
    source = f"read_csv({_text(str(path))}, {options}, hive_partitioning=false)"
    duckdb = _extra("duckdb")
    try:
        record = _finish(db, source, "new", header, info, notes)
        dates = [name for name, kind in record.info.columns if kind in ("DATE", "TIMESTAMP")]
        if dates:
            found = db.execute(
                f"SELECT DateFormat, TimestampFormat FROM sniff_csv({_text(str(path))}, {options})"
            ).fetchone()
            odd = [fmt for fmt in found if fmt and not fmt.startswith("%Y")]
            if odd:
                notes.append(
                    f"{path.name}: dates in {', '.join(dates[:10])} were read as "
                    f"{' and '.join(map(_readable_format, odd))}. Check that this is right; dates "
                    "like 2024-12-31 are never misread."
                )
    except duckdb.Error as exc:
        line = _uneven_line(path, delimiter, skip, len(header))
        if line is not None:
            raise TableError(
                f"{path.name} line {line}: a different number of values than the header "
                f"({len(header)}). Fix the file; no row was skipped or guessed."
            ) from None
        match = re.search(r"CSV Error on Line: (\d+)", str(exc))
        where = f" (line {match[1]})" if match else ""
        raise TableError(
            f"{path.name} cannot be read as CSV{where}: check its quotes and line endings."
        ) from None
    return _Loaded("new", record)


def _readable_format(fmt: str) -> str:
    names = {"%d": "day", "%m": "month", "%Y": "year", "%y": "year", "%b": "month", "%B": "month"}
    return "".join(
        names.get(part, part) for part in re.split(r"(%-?[A-Za-z])", fmt.replace("%-", "%"))
    )


def _csv_header(path: Path) -> tuple[list[str], str, int]:
    """The header, the delimiter that splits it best, and the number of blank lines before it."""
    skip = 0
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for line in stream:
            if line.strip("\r\n"):
                break
            skip += 1
        else:
            raise TableError(f"{path.name} is empty.")
    best: list[str] = []
    chosen = ","
    for delimiter in "\t" if path.suffix.lower() == ".tsv" else _DELIMITERS:
        row = next(_csv_rows(path, delimiter, skip))[1]
        if len(row) > len(best):
            best, chosen = row, delimiter
    return best, chosen, skip


def _csv_rows(path: Path, delimiter: str, skip: int) -> Iterator[tuple[int, list[str]]]:
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for _ in range(skip):
            stream.readline()
        reader = csv.reader(stream, delimiter=delimiter)
        try:
            for row in reader:
                yield skip + reader.line_num, row
        except csv.Error:
            raise TableError(
                f"{path.name} line {skip + reader.line_num} cannot be read as CSV."
            ) from None


def _uneven_line(path: Path, delimiter: str, skip: int, width: int) -> int | None:
    for line, row in _csv_rows(path, delimiter, skip):
        if row and len(row) != width:
            return line
    return None


# --- Excel -------------------------------------------------------------------------------------


def _check_workbook(path: Path) -> bool:
    """Refuse zip bombs. Returns whether any sheet has formulas."""
    with open(path, "rb") as stream:
        if stream.read(8) == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            raise TableError(f"{path.name} is an old or password-protected Excel file.")
    formulas = False
    with zipfile.ZipFile(path) as archive:
        parts = archive.infolist()
        if len(parts) > _MAX_PARTS:
            raise TableError(f"{path.name} has too many parts for a workbook.")
        for part in parts:
            if part.file_size > max(_RATIO_FLOOR, part.compress_size * _MAX_RATIO):
                raise TableError(
                    f"{path.name} unpacks more than {_MAX_RATIO} to 1: this looks like a zip bomb."
                )
        for part in parts:
            if part.filename.startswith("xl/worksheets/") and not formulas:
                with archive.open(part) as sheet:
                    formulas = _has_formula(sheet)
    return formulas


def _has_formula(sheet: BinaryIO | Any) -> bool:
    tail = b""
    while block := sheet.read(_BLOCK):
        if re.search(rb"<(\w+:)?f[\s>/]", tail + block):
            return True
        tail = block[-20:]
    return False


def _read_workbook(
    db: Any, path: Path, sheet: str | None, info: TableInfo, notes: list[str]
) -> list[_Loaded]:
    openpyxl = _openpyxl()
    book = formulas = None
    duckdb = _extra("duckdb")
    try:
        has_formulas = _check_workbook(path)
        book = openpyxl.load_workbook(path, read_only=True, data_only=True, keep_links=False)
        titles = [ws.title for ws in book.worksheets]
        if sheet is not None and sheet not in titles:
            raise ConfigError(
                f"{path.name} has no sheet {sheet!r}.{did_you_mean(sheet, titles)} "
                f"Sheets: {', '.join(titles)}."
            )
        if has_formulas:
            formulas = openpyxl.load_workbook(path, read_only=True, keep_links=False)
        loaded = []
        for number, title in enumerate(titles):
            if sheet is not None and title != sheet:
                continue
            raw, stage = f"raw {number}", f"new {number}"
            made = _read_sheet(db, book[title], raw, path.name)
            if made is None:
                continue
            record = _finish(db, made[0], stage, made[1], info, notes)
            db.execute(f"DROP TABLE {quote(raw)}")
            loaded.append(_Loaded(stage, record, title))
            if formulas is not None:
                missing = _unsaved_formulas(formulas[title], book[title])
                if missing:
                    notes.append(
                        f"{path.name}, sheet {title!r}: {missing:,} formula cell(s) have no saved "
                        "value and are empty in the table. Open the file in Excel, save it, and "
                        "add it again."
                    )
        if not loaded:
            raise TableError(f"{path.name} has no data.")
        return loaded
    except (TableError, ConfigError, duckdb.Error):
        raise
    except Exception:  # openpyxl raises many types for a damaged file
        raise TableError(f"{path.name} is damaged or not a readable workbook.") from None
    finally:
        for opened in (book, formulas):
            if opened is not None:
                opened.close()


def _read_sheet(db: Any, sheet: Any, raw: str, file: str) -> tuple[str, list[object]] | None:
    """Copy the cells as text into table ``raw``. Returns typed SQL over it, and the header.

    The type of a column is known only at its end, so the text is converted afterwards.
    """
    sheet.reset_dimensions()  # the size in the file can be false
    header: list[object] | None = None
    kinds: list[set[str]] = []
    batch: list[list[str | None]] = []

    def grow(width: int) -> None:
        if width > MAX_COLUMNS:
            raise TableError(f"{file} has more than {MAX_COLUMNS:,} columns in a sheet.")
        while len(kinds) < width:
            db.execute(f"ALTER TABLE {quote(raw)} ADD COLUMN c{len(kinds)} VARCHAR")
            kinds.append(set())

    def flush() -> None:
        if batch:
            places = ", ".join("unnest(?::VARCHAR[])" for _ in kinds)
            columns = list(
                map(list, itertools.zip_longest(*batch, [None] * len(kinds), fillvalue=None))
            )
            db.execute(
                f"INSERT INTO {quote(raw)} SELECT {places}", [column[:-1] for column in columns]
            )
            batch.clear()

    for cells in sheet.iter_rows(values_only=True):
        row = [None if cell in _EXCEL_ERRORS else cell for cell in cells]
        while row and row[-1] is None:
            row.pop()
        if not row:
            continue
        if header is None:
            header = row
            db.execute(f"CREATE TABLE {quote(raw)} (c0 VARCHAR)")
            kinds.append(set())
            grow(len(row))
            continue
        if len(row) > len(kinds):
            flush()
            grow(len(row))
        texts = []
        for number, cell in enumerate(row):
            kind, text = _cell(cell)
            if kind:
                kinds[number].add(kind)
            texts.append(text)
        batch.append(texts)
        if len(batch) >= _BATCH:
            flush()
    if header is None:
        return None
    flush()
    parts = []
    for number, found in enumerate(kinds):
        parts.append(f"c{number}::{_column_type(found)} AS c{number}")
    names = header + [None] * (len(kinds) - len(header))
    return f"(SELECT {', '.join(parts)} FROM {quote(raw)})", names


def _cell(value: object) -> tuple[str, str | None]:
    """The kind of a cell and its text. No kind for an empty cell."""
    if value is None:
        return "", None
    if isinstance(value, bool):
        return "bool", "true" if value else "false"
    if isinstance(value, int):
        return ("int" if -(2**63) <= value < 2**63 else "float"), str(value)
    if isinstance(value, float):
        return "float", repr(value)
    if isinstance(value, dt.datetime):
        if value.time() == dt.time():
            return "date", value.date().isoformat()
        return "timestamp", value.isoformat(sep=" ")
    if isinstance(value, dt.date):
        return "date", value.isoformat()
    return "text", str(value)


def _column_type(kinds: set[str]) -> str:
    """The type that fits every cell; a mixed column is text."""
    if kinds == {"bool"}:
        return "BOOLEAN"
    if kinds == {"int"}:
        return "BIGINT"
    if kinds and kinds <= {"int", "float"}:
        return "DOUBLE"
    if kinds == {"date"}:
        return "DATE"
    if kinds and kinds <= {"date", "timestamp"}:
        return "TIMESTAMP"
    return "VARCHAR"


def _unsaved_formulas(formulas: Any, values: Any) -> int:
    """How many formula cells have no saved value (the file was never calculated)."""
    formulas.reset_dimensions()
    missing = 0
    for cells, saved in zip(formulas.iter_rows(), values.iter_rows(values_only=True), strict=False):
        for cell, value in zip(cells, saved, strict=False):
            if value is None and getattr(cell, "data_type", None) == "f":
                missing += 1
    return missing
