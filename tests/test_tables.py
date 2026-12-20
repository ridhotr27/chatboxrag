"""Slice 15: table import and storage. Needs the ``[tables]`` extra; all files are made here."""

import datetime as dt
import hashlib
import json
import os
import shutil
import traceback
import warnings
import zipfile
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

duckdb = pytest.importorskip("duckdb")
openpyxl = pytest.importorskip("openpyxl")
pytest.importorskip("defusedxml")

from chatboxrag import (  # noqa: E402
    ChatboxRAG,
    ConfigError,
    IndexFormatError,
    RAGConfig,
    TableError,
    inspect_index,
)
from chatboxrag import tables as tables_module  # noqa: E402
from chatboxrag.tables import column_names, identifier  # noqa: E402
from conftest import FakeChatModel, FakeEmbeddings  # noqa: E402

SECRET = "Verysecretcell"
SALES = f"id,city,price,day\n1,Rome,2.5,2024-12-31\n2,Oslo,3,2024-01-02\n3,{SECRET},,2024-01-03\n"


def make_chat(**config: Any) -> ChatboxRAG:
    return ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(**config))


def load(path: Path, **overrides: Any) -> ChatboxRAG:
    return ChatboxRAG.load(path, llm=FakeChatModel(), embeddings=FakeEmbeddings(), **overrides)


def rows(chat: ChatboxRAG, table: str) -> list[tuple[Any, ...]]:
    with closing(duckdb.connect(str(chat._tables.database()), read_only=True)) as db:
        return db.execute(f'SELECT * FROM "{table}"').fetchall()


@pytest.fixture
def chat() -> Any:
    with make_chat() as chat:
        yield chat


@pytest.fixture
def write(tmp_path: Path) -> Callable[..., Path]:
    def write(text: str, name: str = "t.csv", encoding: str = "utf-8") -> Path:
        path = tmp_path / name
        path.write_bytes(text.encode(encoding))
        return path

    return write


@pytest.fixture
def sales(write: Callable[..., Path]) -> Path:
    return write(SALES, "Sales 2024.csv")


def workbook(path: Path, sheets: dict[str, list[list[Any]]]) -> Path:
    book = openpyxl.Workbook()
    book.remove(book.active)
    for title, data in sheets.items():
        sheet = book.create_sheet(title)
        for row in data:
            sheet.append(row)
    book.save(path)
    return path


def rewrite(source: Path, target: Path, change: Callable[[str, bytes], bytes]) -> Path:
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            new.writestr(name, change(name, old.read(name)))
    return target


# --- CSV --------------------------------------------------------------------------------


def test_add_csv(chat: ChatboxRAG, sales: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (info,) = chat.add_table(sales)
    assert (info.name, info.file, info.sheet, info.n_rows) == ("sales_2024", sales.name, None, 3)
    assert info.columns == [
        ("id", "BIGINT"),
        ("city", "VARCHAR"),
        ("price", "DOUBLE"),
        ("day", "DATE"),
    ]
    assert info.file_hash == hashlib.sha256(sales.read_bytes()).hexdigest()
    assert info.size_bytes == sales.stat().st_size
    assert chat.tables == ["sales_2024"] and chat.table_info() == [info]
    sales.unlink()  # the data was copied
    assert rows(chat, "sales_2024")[0] == (1, "Rome", 2.5, dt.date(2024, 12, 31))
    assert chat.remove_table("sales_2024") and not chat.remove_table("sales_2024")
    assert chat.tables == []


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiters_and_quotes(
    chat: ChatboxRAG, write: Callable[..., Path], delimiter: str
) -> None:
    text = '"a, b;c","d"\n"x;1,2","say ""hi""\nthere"\ny,5" pipe\n'
    text = text.replace('","', f'"{delimiter}"').replace("y,", f"y{delimiter}")
    chat.add_table(write(text), "t")
    assert chat.table_info()[0].columns == [("a, b;c", "VARCHAR"), ("d", "VARCHAR")]
    assert rows(chat, "t") == [("x;1,2", 'say "hi"\nthere'), ("y", '5" pipe')]


@pytest.mark.parametrize(
    ("text", "line"),
    [
        ("a,b\n1,2\n3\n4,5,6\n", 3),
        ("a,b\n" + "1,2\n" * 30_000 + "7,8,9\n1,2\n", 30_002),
        ("Report\na,b\n1,2\n", 2),
        ("\n\na,b\n1\n", 4),
    ],
)
def test_uneven_rows_are_refused_not_skipped(
    chat: ChatboxRAG, write: Callable[..., Path], text: str, line: int
) -> None:
    with pytest.raises(TableError, match=f"line {line}: a different number"):
        chat.add_table(write(text))
    assert chat.tables == []


def test_the_first_line_is_the_header(chat: ChatboxRAG, write: Callable[..., Path]) -> None:
    chat.add_table(write("\r\n\r\n2023,2024\r\n1,2\r\n", "a.csv"))
    chat.add_table(write("\ufeffname\nann\nbob\n", "b.csv"))
    chat.add_table(write("a,b\n", "c.csv"))
    chat.add_table(write("#x,y\n#1,2\n", "d.csv"))
    chat.add_table(write("a,b\tc\n1,2\t3\n", "e.tsv"))
    assert rows(chat, "a") == [(1, 2)] and rows(chat, "d") == [("#1", 2)]
    assert rows(chat, "b") == [("ann",), ("bob",)] and rows(chat, "c") == []
    assert [[c for c, _ in info.columns] for info in chat.table_info()] == [
        ["2023", "2024"],
        ["name"],
        ["a", "b"],
        ["#x", "y"],
        ["a,b", "c"],
    ]


def test_types_in_csv(chat: ChatboxRAG, write: Callable[..., Path]) -> None:
    text = "zip|comma|ok|at|empty\n01234|1,5|true|2024-01-01 10:30:00|\n00456|2,5|false||\n"
    (info,) = chat.add_table(write(text))
    assert [kind for _, kind in info.columns] == [
        "VARCHAR",
        "VARCHAR",
        "BOOLEAN",
        "TIMESTAMP",
        "VARCHAR",
    ]
    assert rows(chat, "t")[0][:2] == ("01234", "1,5")


def test_dates_that_can_be_misread_give_a_warning(
    chat: ChatboxRAG, write: Callable[..., Path]
) -> None:
    with pytest.warns(UserWarning, match="dates in d were read as day/month/year"):
        chat.add_table(write("d\n03/04/2024\n05/06/2024\n"))


def test_unreadable_csv(chat: ChatboxRAG, write: Callable[..., Path]) -> None:
    for text, encoding, message in (
        ("", "utf-8", "is empty"),
        ("\n\n", "utf-8", "is empty"),
        ("name\nx\ncaf\u00e9\n", "cp1252", r"not UTF-8 text \(line 3\)"),
        ("a,b\n1,2\n", "utf-16", "not UTF-8"),
        (f'a,b\n"{SECRET}"x,2\n', "utf-8", "cannot be read as CSV"),
    ):
        with pytest.raises(TableError, match=message) as caught:
            chat.add_table(write(text, encoding=encoding))
        assert SECRET not in "".join(traceback.format_exception(caught.value))
    assert chat.tables == []


@pytest.mark.parametrize("name", ["a[1].csv", "it's.csv", "d e;f.csv", "c{x}.csv", "year=5.csv"])
def test_odd_file_names(chat: ChatboxRAG, write: Callable[..., Path], name: str) -> None:
    (info,) = chat.add_table(write("a,b\n1,2\n", name))
    assert info.file == name and [c for c, _ in info.columns] == ["a", "b"]


# --- Excel ------------------------------------------------------------------------------


def test_add_workbook(chat: ChatboxRAG, tmp_path: Path) -> None:
    day = dt.datetime(2024, 1, 1)
    path = workbook(
        tmp_path / "Book 1.xlsx",
        {
            "Sales": [
                [],
                ["id", "Price", "day", "id", None, "mixed", "ok", "at"],
                [1, 2, day, 9, "x", 1, True, day],
                [],
                [2, 2.5, day, None, None, "#N/A", False, dt.datetime(2024, 1, 1, 10, 30)],
                [3, None, None, None, None, "a", None, None, None, "far"],
            ],
            "Empty": [],
            "2nd sheet": [["a"], [1.5]],
        },
    )
    sales, second = chat.add_table(path)
    assert (sales.name, sales.sheet) == ("book_1_sales", "Sales")
    assert (second.name, second.sheet) == ("book_1_2nd_sheet", "2nd sheet")
    assert sales.columns == [
        ("id", "BIGINT"),
        ("Price", "DOUBLE"),
        ("day", "DATE"),
        ("id_2", "BIGINT"),
        ("column_5", "VARCHAR"),
        ("mixed", "VARCHAR"),
        ("ok", "BOOLEAN"),
        ("at", "TIMESTAMP"),
        ("column_9", "VARCHAR"),
        ("column_10", "VARCHAR"),
    ]
    found = rows(chat, sales.name)
    assert found[0][:8] == (1, 2.0, day.date(), 9, "x", "1", True, day)
    assert found[1][5] is None and found[2][9] == "far" and len(found) == 3


def test_many_workbook_rows_keep_their_order(
    chat: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tables_module, "_BATCH", 7)
    data = [["n", "t"], *([i, f"v{i}"] for i in range(50)), [50, "v50", "late"]]
    chat.add_table(workbook(tmp_path / "b.xlsx", {"S": data}), "t")
    assert rows(chat, "t") == [(i, f"v{i}", "late" if i == 50 else None) for i in range(51)]


def test_choosing_a_sheet_and_a_name(chat: ChatboxRAG, tmp_path: Path) -> None:
    path = workbook(tmp_path / "b.xlsx", {"One": [["a"], [1]], "Two": [["a"], [2]]})
    assert [i.name for i in chat.add_table(path, "x")] == ["x_one", "x_two"]
    assert [i.name for i in chat.add_table(path, "y", sheet="Two")] == ["y"]
    with pytest.raises(ConfigError, match="no sheet 'Twoo'.*'Two'.*Sheets: One, Two"):
        chat.add_table(path, sheet="Twoo")
    same = workbook(tmp_path / "c.xlsx", {"A b": [["a"], [1]], "A-b": [["a"], [2]]})
    assert [i.name for i in chat.add_table(same)] == ["c_a_b", "c_a_b_2"]


def test_formulas(chat: ChatboxRAG, tmp_path: Path) -> None:
    path = workbook(tmp_path / "f.xlsx", {"S": [["a", "b"], [1, "=A2*2"], [2, "=A3*2"]]})
    with pytest.warns(UserWarning, match=r"sheet 'S': 2 formula cell\(s\) have no saved value"):
        chat.add_table(path, "unsaved")
    assert rows(chat, "unsaved") == [(1, None), (2, None)]
    # With saved values, as Excel writes them; also as a file with macros in it.
    saved = rewrite(
        path, tmp_path / "g.xlsm", lambda name, data: data.replace(b"<v />", b"<v>7</v>")
    )
    assert b"<v>7</v>" in zipfile.ZipFile(saved).read("xl/worksheets/sheet1.xml")
    with zipfile.ZipFile(saved, "a") as archive:
        archive.writestr("xl/vbaProject.bin", b"macro")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chat.add_table(saved, "saved")
    assert rows(chat, "saved") == [(1, 7), (2, 7)]


def test_hostile_workbooks(chat: ChatboxRAG, tmp_path: Path, write: Callable[..., Path]) -> None:
    good = workbook(tmp_path / "ok.xlsx", {"S": [["a"], ["text"]]})
    sheet = "xl/worksheets/sheet1.xml"

    def entity(name: str, data: bytes) -> bytes:
        head = b'<!DOCTYPE x [<!ENTITY a "ha"><!ENTITY b "&a;&a;&a;">]>'
        return head + data if name == sheet else data

    def padded(name: str, data: bytes) -> bytes:
        return data + b" " * 5_000_000 if name == sheet else data

    for path, message in (
        (rewrite(good, tmp_path / "entity.xlsx", entity), "damaged or not a readable"),
        (rewrite(good, tmp_path / "bomb.xlsx", padded), "zip bomb"),
        (write("not a zip", "n.xlsx"), "damaged or not a readable"),
        (write("", "e.xlsx"), "damaged or not a readable"),
        (workbook(tmp_path / "none.xlsx", {"S": []}), "has no data"),
        (workbook(tmp_path / "wide.xlsx", {"S": [["a"] * 1001]}), "more than 1,000 columns"),
        (write("x", "old.xls"), r"old Excel file \(.xls\)"),
    ):
        with pytest.raises(TableError, match=message):
            chat.add_table(path)
    protected = tmp_path / "p.xlsx"
    protected.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"0" * 100)
    with pytest.raises(TableError, match="password-protected"):
        chat.add_table(protected)
    assert chat.tables == []


def test_a_false_sheet_size_is_ignored(chat: ChatboxRAG, tmp_path: Path) -> None:
    good = workbook(tmp_path / "ok.xlsx", {"S": [["a"], [1]]})
    false = rewrite(
        good,
        tmp_path / "t.xlsx",
        lambda name, data: data.replace(b'ref="A1:A2"', b'ref="A1:XFD1048576"'),
    )
    assert chat.add_table(false)[0].columns == [("a", "BIGINT")]


# --- Parquet --------------------------------------------------------------------------------


def parquet(path: Path, query: str) -> Path:
    with closing(duckdb.connect()) as db:
        db.execute(f"COPY ({query}) TO '{path.as_posix()}' (FORMAT parquet)")
    return path


def test_add_parquet(chat: ChatboxRAG, tmp_path: Path) -> None:
    path = parquet(
        tmp_path / "p[1].parquet",
        "SELECT 1::INTEGER i, 1.5::DECIMAL(10,2) d, [1,2] l, {'a': 1} s, 'b'::BLOB b, "
        "'x' t, TIMESTAMPTZ '2024-01-01 02:00:00+02:00' z, 5::HUGEINT h",
    )
    with pytest.warns(UserWarning, match="stored as text.*: l, s, b."):
        (info,) = chat.add_table(path)
    assert info.name == "p_1"
    assert info.columns == [
        ("i", "INTEGER"),
        ("d", "DECIMAL(10,2)"),
        ("l", "VARCHAR"),
        ("s", "VARCHAR"),
        ("b", "VARCHAR"),
        ("t", "VARCHAR"),
        ("z", "TIMESTAMP"),
        ("h", "DOUBLE"),
    ]
    assert rows(chat, "p_1")[0][6] == dt.datetime(2024, 1, 1)


def test_bad_parquet(chat: ChatboxRAG, write: Callable[..., Path]) -> None:
    with pytest.raises(TableError, match="not a readable Parquet file"):
        chat.add_table(write("PAR1 nothing", "p.parquet"))


# --- names, limits, all or nothing ---------------------------------------------------------------


def test_names(chat: ChatboxRAG, sales: Path, write: Callable[..., Path]) -> None:
    for bad in ("Sales", "1a", "a b", "", "a" * 64, 5):
        with pytest.raises(ConfigError, match="not a valid table name"):
            chat.add_table(sales, bad)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="reserved SQL word"):
        chat.add_table(sales, "select")
    assert chat.add_table(write("a\n1\n", "Order.csv"))[0].name == "order_"
    chat.add_table(sales)
    with pytest.raises(ConfigError, match=r"remove_table\('sales_2024'\)"):
        chat.add_table(sales)
    with pytest.raises(ConfigError, match="only for Excel"):
        chat.add_table(sales, sheet="S")
    assert [identifier(x) for x in ("2024 \u00dcber", "\u6f22", "a--b", "x" * 80)] == [
        "t_2024_uber",
        "table",
        "a_b",
        "x" * 63,
    ]
    assert column_names(["A", "a", "a_2", None, " x\ny ", "A"]) == [
        "A",
        "a_2",
        "a_2_2",
        "column_4",
        "x y",
        "A_3",
    ]


def test_unknown_files(chat: ChatboxRAG, write: Callable[..., Path], tmp_path: Path) -> None:
    for path, message in (
        (tmp_path / "no.csv", "does not exist"),
        (tmp_path, "not a file"),
        (write("a\n1\n", "t.csv.gz"), "is not a table file"),
        (write("a\n1\n", "t.txt"), "is not a table file"),
    ):
        with pytest.raises(TableError, match=message):
            chat.add_table(path)


def test_size_limit_and_warning(sales: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with make_chat(max_table_bytes=50) as chat:
        with pytest.raises(TableError, match="the limit is 50. Raise max_table_bytes"):
            chat.add_table(sales)
        chat.configure(max_table_bytes=None)
        assert chat.get_config()["max_table_bytes"] == 1 << 30
        monkeypatch.setattr(tables_module, "TABLE_WARN_BYTES", 50)
        with pytest.warns(UserWarning, match="can be slow") as caught:
            chat.add_table(sales)
        assert caught[0].filename == __file__
    with pytest.raises(ConfigError, match="max_table_bytes must be"):
        RAGConfig(max_table_bytes=0)


def test_table_and_column_limits(
    chat: ChatboxRAG, write: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(TableError, match="1,001 columns"):
        chat.add_table(write(",".join(f"c{i}" for i in range(1001)) + "\n"))
    monkeypatch.setattr(tables_module, "MAX_TABLES", 1)
    chat.add_table(write("a\n1\n"), "one")
    with pytest.raises(TableError, match="at most 1 tables"):
        chat.add_table(write("a\n1\n"), "two")


def test_a_failed_add_changes_nothing(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> None:
    chat.add_table(sales, "b_two")
    before = chat.table_info(), rows(chat, "b_two")
    path = workbook(tmp_path / "b.xlsx", {"One": [["a"], [1]], "Two": [["a"], [2]]})
    with pytest.raises(ConfigError, match="already a table named 'b_two'"):
        chat.add_table(path)  # the first sheet was fine
    assert (chat.table_info(), rows(chat, "b_two")) == before
    chat.save(tmp_path / "s")
    load(tmp_path / "s").close()  # the file holds no leftover either


def test_values_for_routing(
    chat: ChatboxRAG, write: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = ["n,t", "1,b", "2,b", "3,a", "4," + "x" * 101, *(f"5,v{i:03}" for i in range(300))]
    path = write("\n".join(lines) + "\n")
    chat.add_table(path, "t")
    values = chat._tables.records()[0].values
    assert list(values) == ["t"] and len(values["t"]) == 200
    assert values["t"][:3] == ["b", "a", "v000"]
    monkeypatch.setattr(tables_module, "VALUES_BYTES", 20)
    chat.add_table(path, "small")
    assert chat._tables.records()[0].values == {"t": ["b", "a", "v000"]}


def test_close_deletes_the_working_file(sales: Path) -> None:
    chat = make_chat()
    chat.add_table(sales)
    folder = chat._tables.database().parent
    assert folder.exists()
    chat.close()
    assert not folder.exists()


# --- save and load ------------------------------------------------------------------------------


def test_save_and_load(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> None:
    home = tmp_path / "s"
    chat.add_table(sales, "t")
    chat.save(home)  # no documents
    raw = json.loads((home / "index.json").read_text())
    assert raw["includes"]["tables"] is True and "tables.duckdb" in raw["members"]
    summary = inspect_index(home)
    assert [(t.name, t.n_rows) for t in summary.tables] == [("t", 3)]
    assert "table t: 3 rows, 4 columns (id, city, price, day)" in str(summary)
    assert SECRET not in str(summary)

    with load(home) as again:
        assert again.table_info() == chat.table_info() and rows(again, "t") == rows(chat, "t")
        assert again._tables.records() == chat._tables.records()
        before = (home / "tables.duckdb").read_bytes()
        again.save(home, overwrite=True)  # still reads the file of this folder
        assert rows(again, "t") == rows(chat, "t")
        again.add_table(sales, "u")
        again.remove_table("t")
        assert (home / "tables.duckdb").read_bytes() == before  # only save() changes the folder
        again.save(home, overwrite=True)
    with load(home) as third:
        assert third.tables == ["u"]
        third.remove_table("u")
        third.save(home, overwrite=True)
    assert not (home / "tables.duckdb").exists() and not (home / "tables.json").exists()


def test_removed_data_is_not_saved(
    chat: ChatboxRAG,
    write: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DuckDB 2.0 compresses the text in some runs; the search for its bytes would find nothing.
    monkeypatch.setitem(tables_module._SAFE, "force_compression", "uncompressed")
    secrets = [hashlib.sha256(bytes([i])).hexdigest() for i in range(200)]
    chat.add_table(write("a\n" + "\n".join(secrets) + "\n"), "t")
    chat.add_table(write("a\n" + "\n".join(map(str, range(50_000))) + "\n"), "keep")
    chat.remove_table("t")

    def found(path: Path) -> int:
        data = path.read_bytes()
        return sum(secret[:12].encode() in data for secret in secrets)

    assert found(chat._tables._working()) == 200  # DuckDB leaves dropped rows in the file
    chat.save(tmp_path / "s")
    assert [found(path) for path in (tmp_path / "s").iterdir() if found(path)] == []
    assert len(rows(chat, "keep")) == 50_000


def test_a_saved_file_changed_by_another_program(
    chat: ChatboxRAG, sales: Path, tmp_path: Path
) -> None:
    chat.add_table(sales, "t")
    chat.save(tmp_path / "s")
    with load(tmp_path / "s") as first, load(tmp_path / "s") as second:
        second.add_table(sales, "u")
        second.save(tmp_path / "s", overwrite=True)
        with pytest.raises(TableError, match="changed by another program.*Load the index again"):
            first.save(tmp_path / "x")
        assert not (tmp_path / "x").exists()


def seal(folder: Path) -> None:
    """Make the checksums right again after a change, as an attacker would."""
    meta = json.loads((folder / "index.json").read_text())
    for name in meta["members"]:
        data = (folder / name).read_bytes()
        meta["members"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    (folder / "index.json").write_text(json.dumps(meta))


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("CREATE VIEW v AS SELECT 1", "holds a view"),
        ("CREATE MACRO m(x) AS x + 1", "holds a macro"),
        ("CREATE MACRO m(x) AS TABLE SELECT x", "holds a macro"),
        ("CREATE SEQUENCE q", "holds a sequence"),
        ("CREATE SCHEMA q", "holds a schema"),
        ("CREATE TYPE mood AS ENUM ('a')", "holds a type"),
        ("CREATE INDEX i ON t (id)", "holds a index"),
        ("DROP TABLE t; CREATE TABLE t (id BIGINT CHECK (id > 0))", "holds a constraint"),
        ("DROP TABLE t; CREATE TABLE t (id BIGINT DEFAULT 5)", "holds a default"),
        ("DROP TABLE t; CREATE TABLE t (id BIGINT, g BIGINT AS (id + 1))", "holds a default"),
        ("CREATE TABLE extra (a INTEGER)", "exactly the tables"),
        ("DROP TABLE t", "exactly the tables"),
        ("DELETE FROM t WHERE id = 1", "listed columns and rows"),
        ("ALTER TABLE t RENAME COLUMN city TO town", "listed columns and rows"),
        ("ALTER TABLE t ALTER id TYPE VARCHAR", "listed columns and rows"),
    ],
)
def test_a_hostile_database_is_refused(
    chat: ChatboxRAG, sales: Path, tmp_path: Path, sql: str, message: str
) -> None:
    chat.add_table(sales, "t")
    chat.save(tmp_path / "s")
    with closing(duckdb.connect(str(tmp_path / "s" / "tables.duckdb"))) as db:
        db.execute(sql)
    with pytest.raises(IndexFormatError, match="tables.duckdb"):
        load(tmp_path / "s")  # the checksum finds it first
    seal(tmp_path / "s")
    with pytest.raises(TableError, match=message):
        load(tmp_path / "s")


def test_other_bad_folders(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> None:
    chat.add_table(sales, "t")
    chat.save(tmp_path / "s")

    def copy(name: str) -> Path:
        return Path(shutil.copytree(tmp_path / "s", tmp_path / name))

    wal = copy("wal")
    (wal / "tables.duckdb.wal").write_bytes(b"x")
    with pytest.raises(TableError, match="tables.duckdb.wal is in the folder"):
        load(wal)
    junk = copy("junk")
    (junk / "tables.duckdb").write_bytes(b"not a database" * 1000)
    seal(junk)
    with pytest.raises(TableError, match="cannot be used"):
        load(junk)
    for call in (load, inspect_index):
        with pytest.raises(IndexFormatError, match="the limit is 100"):
            call(tmp_path / "s", max_tables_bytes=100)
    missing = copy("missing")
    (missing / "tables.duckdb").unlink()
    with pytest.raises(IndexFormatError, match="missing"):
        load(missing)
    assert os.path.exists(tmp_path / "s" / "tables.duckdb")


BAD_LISTS: list[tuple[Callable[[dict[str, Any]], object], str]] = [
    (lambda t: t.update(name="T; DROP"), "not a valid table name"),
    (lambda t: t.update(file="../x.csv"), "file name"),
    (lambda t: t.update(n_rows=-1), "n_rows"),
    (lambda t: t.update(extra=1), "unknown field"),
    (lambda t: t.pop("sheet"), "'sheet' is missing"),
    (lambda t: t.update(columns=[]), "1 to 1000 columns"),
    (lambda t: t["columns"].append(["x", "BLOB"]), "allowed type"),
    (lambda t: t["columns"].append(["ID", "BIGINT"]), "same name"),
    (lambda t: t["columns"].append(["a\nb", "BIGINT"]), "allowed type"),
]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        *BAD_LISTS,
        (lambda t: t.update(values={"id": ["1"]}), "'values' is malformed"),
        (lambda t: t.update(values={"city": ["x" * 101]}), "'values' is malformed"),
        (lambda t: t.update(values={"city": ["x"] * 201}), "'values' is malformed"),
    ],
)
def test_a_hostile_table_list_is_refused(
    chat: ChatboxRAG, sales: Path, tmp_path: Path, change: Any, message: str
) -> None:
    chat.add_table(sales, "t")
    chat.save(tmp_path / "s")
    listed = tmp_path / "s" / "tables.json"
    raw = json.loads(listed.read_text())
    change(raw[0])
    listed.write_text(json.dumps(raw))
    seal(tmp_path / "s")
    for call in (load, inspect_index):
        with pytest.raises(IndexFormatError, match=message):
            call(tmp_path / "s")


# --- .rag files ---------------------------------------------------------------------------------


@pytest.fixture
def exported(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> Path:
    chat.add_table(sales, "t")
    chat.add_table(parquet(tmp_path / "o.parquet", "SELECT 1.5::DECIMAL(5,2) d, TIME '10:00' x"))
    chat.export(tmp_path / "e.rag", include_tables=True)
    return tmp_path / "e.rag"


def test_rag_round_trip(chat: ChatboxRAG, exported: Path) -> None:
    with zipfile.ZipFile(exported) as archive:
        assert {"tables.json", "tables/t.parquet", "tables/o.parquet"} < set(archive.namelist())
        assert "values" not in json.loads(archive.read("tables.json"))[0]
    assert [t.name for t in inspect_index(exported).tables] == ["o", "t"]
    with make_chat() as other:
        with pytest.warns(UserWarning, match=r"2 table\(s\) were imported.*: o, t\.") as caught:
            assert other.import_file(exported) == []
        assert caught[0].filename == __file__
        assert other._tables.records() == chat._tables.records()  # with values, computed here
        assert rows(other, "t") == rows(chat, "t") and rows(other, "o") == rows(chat, "o")
        with pytest.warns(UserWarning, match=r"0 table\(s\) were imported.* 2 already stored"):
            other.import_file(exported)


def test_tables_stay_out_of_a_rag_by_default(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> None:
    chat.add_table(sales)
    chat.export(tmp_path / "e.rag")
    assert inspect_index(tmp_path / "e.rag").tables == []
    with zipfile.ZipFile(tmp_path / "e.rag") as archive:
        assert all(SECRET.encode() not in archive.read(name) for name in archive.namelist())


def test_a_name_clash_on_import(exported: Path, write: Callable[..., Path]) -> None:
    with make_chat() as other:
        other.add_table(write("a\n1\n"), "t")
        with pytest.raises(ConfigError, match="a different table named 't'"):
            other.import_file(exported)
        assert other.tables == ["t"] and rows(other, "t") == [(1,)]
        with pytest.warns(UserWarning, match="2 table"):
            other.import_file(exported, replace=True)
        assert other.tables == ["o", "t"] and len(rows(other, "t")) == 3


def test_a_failed_import_leaves_nothing(
    chat: ChatboxRAG, exported: Path, pdfs: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.add(pdfs)
    chat.export(exported, include_tables=True, overwrite=True)
    with make_chat() as other:
        monkeypatch.setattr(other._store, "set_chunking_info", lambda info: 1 / 0)
        monkeypatch.setattr(other, "_sync_empty_index", lambda: None)
        with pytest.raises(ZeroDivisionError):
            other.import_file(exported)
        assert other.tables == [] and other.documents == []


@pytest.fixture
def pdfs(tmp_path: Path) -> Path:
    import runpy

    make = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]
    make([["Bananas are yellow."]]).write(tmp_path / "f.pdf")
    return tmp_path / "f.pdf"


def forge(source: Path, change: Callable[[dict[str, bytes], list[dict[str, Any]]], object]) -> Path:
    """Change members and the table list, with matching checksums."""
    with zipfile.ZipFile(source) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files.pop("manifest.json"))
    listed = json.loads(files["tables.json"])
    change(files, listed)
    files["tables.json"] = json.dumps(listed).encode()
    manifest["members"] = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        for name, data in files.items()
    }
    target = source.with_name("forged.rag")
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in {**files, "manifest.json": json.dumps(manifest).encode()}.items():
            archive.writestr(name, data)
    return target


def by_name(listed: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(table for table in listed if table["name"] == name)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f, t: f.update({"tables/../x.parquet": b""}), "is a path"),
        (lambda f, t: f.update({"tables/a/b.parquet": b""}), "is a path"),
        (lambda f, t: f.update({"other/t.parquet": b""}), "is a path"),
        (lambda f, t: f.update({"tables/x.parquet": b""}), "does not match the tables"),
        (lambda f, t: f.update({"tables.duckdb": b""}), "unknown member"),
        (lambda f, t: f.pop("tables/t.parquet"), "does not match the tables"),
        (lambda f, t: t.pop(), "does not match the tables"),
        (lambda f, t: t.append(t[0]), "lists a table twice"),
        (lambda f, t: t[0].update(n_rows=100_000_001), "more than 100000000 rows"),
        (lambda f, t: t[0].update(values={}), "unknown field"),
        *((lambda f, t, c=change: c(by_name(t, "t")), text) for change, text in BAD_LISTS[1:]),
    ],
)
def test_a_hostile_rag_is_refused(exported: Path, change: Any, message: str) -> None:
    bad = forge(exported, change)
    with make_chat() as other:
        for call in (other.import_file, inspect_index):
            with pytest.raises(IndexFormatError, match=message):
                call(bad)
        assert other.tables == []


def test_parquet_that_differs_from_the_list(exported: Path, tmp_path: Path) -> None:
    rows_1000 = parquet(tmp_path / "x.parquet", "SELECT 1.5::DECIMAL(5,2) d, TIME '1:00' x "
                        "FROM range(1000)").read_bytes()  # fmt: skip
    cases: list[tuple[Any, str]] = [
        (lambda f, t: f.update({"tables/o.parquet": rows_1000}), "listed 1 rows"),
        (lambda f, t: by_name(t, "o").update(n_rows=2), "listed 2 rows"),
        (lambda f, t: f.update({"tables/o.parquet": f["tables/t.parquet"]}), "listed columns"),
        (lambda f, t: f.update({"tables/o.parquet": b"junk"}), "cannot be used"),
    ]
    with make_chat() as other:
        for change, message in cases:
            with pytest.raises(TableError, match=message):
                other.import_file(forge(exported, change))
            assert other.tables == []
        other.save(tmp_path / "s")  # nothing staged is left
        with pytest.warns(UserWarning, match="2 table"):
            other.import_file(exported)


def test_unpacked_size_is_limited(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tables_module, "_WATCH_SECONDS", 0.01)
    big = "SELECT md5(i::VARCHAR) || md5((i + 1)::VARCHAR) AS a FROM range(400000) t(i)"
    with make_chat() as chat:
        chat.add_table(parquet(tmp_path / "b.parquet", big))
        chat.export(tmp_path / "b.rag", include_tables=True)
        store, record = chat._tables, chat._tables.records()[0]
        files = {"b": tmp_path / "b.parquet"}
        with pytest.raises(TableError, match="grow beyond 1,000,000 bytes"):
            store.stage_import([record], files, 1_000_000)
        assert len(rows(chat, "b")) == 400_000  # still usable


def test_export_row_limit(
    chat: ChatboxRAG, sales: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.add_table(sales)
    monkeypatch.setattr(tables_module, "MAX_EXPORT_ROWS", 2)
    with pytest.raises(TableError, match="have 3 rows; a .rag file can hold 2"):
        chat.export(tmp_path / "e.rag", include_tables=True)
    assert not (tmp_path / "e.rag").exists()


# --- safety settings of this DuckDB version -----------------------------------------------------


def test_connections_are_locked_down(chat: ChatboxRAG, sales: Path, tmp_path: Path) -> None:
    chat.add_table(sales, "t")
    chat.save(tmp_path / "s")
    other = tmp_path / "other.csv"
    other.write_text("a\n1\n")
    saved, o = tmp_path / "s" / "tables.duckdb", other.as_posix()
    blocked = [
        f"SELECT * FROM read_csv('{o}')",
        f"SELECT * FROM '{o}'",
        f"SELECT * FROM read_text('{o}')",
        f"SELECT * FROM glob('{tmp_path.as_posix()}/*')",
        f"COPY (SELECT 1) TO '{tmp_path.as_posix()}/out.csv'",
        f"ATTACH '{tmp_path.as_posix()}/n.duckdb'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "LOAD excel",
        "SET enable_external_access=true",
        "SET lock_configuration=false",
        f"SET allowed_paths=['{o}']",
    ]
    for options in ({"read_only": True}, {"read_only": True, "files": [sales]}, {"files": [sales]}):
        path = saved if "read_only" in options else tmp_path / "new.duckdb"
        with tables_module._connect(path, **options) as db:  # type: ignore[arg-type]
            for sql in blocked:
                with pytest.raises(duckdb.Error):
                    db.execute(sql).fetchall()
            if "files" in options:
                assert db.execute("SELECT count(*) FROM read_csv(?)", [str(sales)]).fetchone()
            if "read_only" in options:
                for sql in ("DELETE FROM t", "CREATE TABLE x (a INTEGER)"):
                    with pytest.raises(duckdb.Error):
                        db.execute(sql)
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "n.duckdb").exists()


def test_files_can_be_read_by_older_versions(chat: ChatboxRAG, sales: Path) -> None:
    chat.add_table(sales, "t")
    with closing(duckdb.connect(str(chat._tables.database()), read_only=True)) as db:
        tags = db.execute("SELECT tags FROM duckdb_databases() WHERE NOT internal").fetchone()[0]
    assert tags["storage_version"].startswith("v1.2.0")
