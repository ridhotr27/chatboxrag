"""Without the ``[tables]`` extra: clear errors, and the base install never imports it."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from chatboxrag import ChatboxRAG, ExtraNotInstalledError, inspect_index
from conftest import FakeChatModel, FakeEmbeddings

TABLE = {
    "name": "t",
    "file": "t.csv",
    "sheet": None,
    "file_hash": "0" * 64,
    "n_rows": 1,
    "columns": [["a", "BIGINT"]],
    "size_bytes": 4,
}


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch) -> ChatboxRAG:
    for module in ("duckdb", "openpyxl", "defusedxml"):
        monkeypatch.setitem(sys.modules, module, None)  # import then fails
    return ChatboxRAG(FakeChatModel(), FakeEmbeddings())


def entry(data: bytes) -> dict[str, object]:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def test_table_methods_raise(chat: ChatboxRAG, tmp_path: Path) -> None:
    for call in (
        lambda: chat.add_table(tmp_path / "t.csv"),
        lambda: chat.tables,
        lambda: chat.table_info(),
        lambda: chat.remove_table("t"),
        lambda: chat.export(tmp_path / "e.rag", include_tables=True),
    ):
        with pytest.raises(ExtraNotInstalledError, match=r"pip install 'chatboxrag\[tables\]'"):
            call()
    assert issubclass(ExtraNotInstalledError, ImportError)


def test_everything_else_works(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.save(tmp_path / "s")
    chat.export(tmp_path / "e.rag")
    chat.import_file(tmp_path / "e.rag")
    ChatboxRAG.load(tmp_path / "s", llm=FakeChatModel(), embeddings=FakeEmbeddings()).close()
    chat.close()


def test_a_folder_with_tables(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.save(tmp_path / "s")
    listed = json.dumps([{**TABLE, "values": {}}]).encode()
    (tmp_path / "s" / "tables.json").write_bytes(listed)
    (tmp_path / "s" / "tables.duckdb").write_bytes(b"data")
    meta = json.loads((tmp_path / "s" / "index.json").read_text())
    meta["includes"]["tables"] = True
    meta["members"].update({"tables.json": entry(listed), "tables.duckdb": entry(b"data")})
    (tmp_path / "s" / "index.json").write_text(json.dumps(meta))
    assert inspect_index(tmp_path / "s").tables[0].name == "t"
    with pytest.raises(ExtraNotInstalledError):
        ChatboxRAG.load(tmp_path / "s", llm=FakeChatModel(), embeddings=FakeEmbeddings())


def test_a_rag_with_tables(chat: ChatboxRAG, tmp_path: Path) -> None:
    chat.export(tmp_path / "e.rag")
    with zipfile.ZipFile(tmp_path / "e.rag") as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files.pop("manifest.json"))
    files["tables.json"] = json.dumps([TABLE]).encode()
    files["tables/t.parquet"] = b"data"
    manifest["includes"]["tables"] = True
    manifest["members"] = {name: entry(data) for name, data in files.items()}
    with zipfile.ZipFile(tmp_path / "t.rag", "w") as archive:
        for name, data in {**files, "manifest.json": json.dumps(manifest).encode()}.items():
            archive.writestr(name, data)
    with pytest.warns(UserWarning, match=r"1 table\(s\) that were NOT imported \(t\)"):
        assert chat.import_file(tmp_path / "t.rag") == []


def test_the_base_install_never_imports_the_extra() -> None:
    code = (
        "import sys, chatboxrag; "
        "print([m for m in ('duckdb', 'openpyxl', 'defusedxml') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr
