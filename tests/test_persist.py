"""Slice 9: save() / ChatboxRAG.load() and inspect_index() for folders."""

import hashlib
import json
import os
import re
import runpy
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import chatboxrag
from chatboxrag import (
    ChatboxRAG,
    ConfigError,
    EmbeddingMismatchError,
    IndexExistsError,
    IndexFormatError,
    RAGConfig,
    inspect_index,
)
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]

BANANAS = " ".join(f"Bananas are yellow and sweet, fruit number {i}." for i in range(10))
ROCKETS = " ".join(f"Rockets fly to the moon on mission {i}." for i in range(10))
TRAINS = " ".join(f"Trains run on rails past station {i}." for i in range(10))
SECRET = "Bananas are yellow"  # text from the documents: must never appear in reports


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([[BANANAS], [ROCKETS], [TRAINS]]).write(path)
    return path


def make_chat(llm: FakeChatModel, emb: FakeEmbeddings, **config: Any) -> ChatboxRAG:
    return ChatboxRAG(llm, emb, RAGConfig(**config) if config else None)


@pytest.fixture
def filled(fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, pdf: Path) -> ChatboxRAG:
    chat = make_chat(fake_llm, fake_embeddings)
    chat.add(pdf)
    return chat


@pytest.fixture
def parent_child(fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, pdf: Path) -> ChatboxRAG:
    chat = make_chat(
        fake_llm, fake_embeddings, chunking="parent_child", chunk_size=600, child_size=150
    )
    chat.add(pdf)
    return chat


def reload(path: Path, **overrides: Any) -> ChatboxRAG:
    overrides.setdefault("llm", FakeChatModel())
    overrides.setdefault("embeddings", FakeEmbeddings())
    return ChatboxRAG.load(path, **overrides)


def tamper(folder: Path, member: str, change: Callable[[bytes], bytes]) -> None:
    """Edit a member and fix its checksum, as a careful attacker (or a bug) would."""
    data = change((folder / member).read_bytes())
    (folder / member).write_bytes(data)
    meta = json.loads((folder / "index.json").read_text())
    meta["members"][member] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    (folder / "index.json").write_text(json.dumps(meta))


def edit_meta(folder: Path, change: Callable[[dict[str, Any]], None]) -> None:
    meta = json.loads((folder / "index.json").read_text())
    change(meta)
    (folder / "index.json").write_text(json.dumps(meta))


def snapshot(chat: ChatboxRAG) -> tuple[Any, ...]:
    chunks, _, parents = chat._store.snapshot()
    return (
        [
            (c.id, c.text, c.embed_text, c.file, c.file_hash, c.page, c.page_end, c.child_index)
            for c in chunks
        ],
        [(p.id, p.text, p.page, p.page_end) for p in parents],
        [
            (d.file, d.file_hash, d.page_count, [(p.number, p.text) for p in d.pages])
            for d in chat._store.stored_documents()
        ],
    )


def results(chat: ChatboxRAG, question: str) -> list[tuple[str, int, int, str, float]]:
    return [(s.file, s.page, s.page_end, s.text, s.score) for s in chat.search(question, k=6)]


# --- round trips ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["filled", "parent_child"])
def test_round_trip(kind: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    chat: ChatboxRAG = request.getfixturevalue(kind)
    chat.save(tmp_path / "save")
    loaded = reload(tmp_path / "save")
    if kind == "parent_child":
        assert loaded._store.has_parents() and loaded.get_config()["chunking"] == "parent_child"
    assert snapshot(loaded) == snapshot(chat)
    assert np.allclose(loaded._store.snapshot()[1], chat._store.snapshot()[1], atol=1e-6)
    assert loaded.documents == chat.documents
    assert loaded.document_info() == chat.document_info()
    for question in ("bananas", "rockets to the moon", "trains"):
        ours, theirs = results(chat, question), results(loaded, question)
        assert [r[:4] for r in ours] == [r[:4] for r in theirs]  # same order and texts
        assert [r[4] for r in ours] == pytest.approx([r[4] for r in theirs], abs=1e-6)
    assert not loaded.needs_reindex


def test_empty_index_round_trip(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, tmp_path: Path
) -> None:
    make_chat(fake_llm, fake_embeddings, chunk_size=300).save(tmp_path / "s")
    loaded = reload(tmp_path / "s")
    assert loaded.documents == [] and loaded.get_config()["chunk_size"] == 300
    assert inspect_index(tmp_path / "s").n_chunks == 0


def test_prompts_and_settings_round_trip(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.add_prompt("Be brief.")
    filled.add_prompt("Answer in English.")
    filled.set_prompt_template("Context: {context}\nQuestion: {question}")
    filled.configure(top_k=3, min_score=0.2, seed=5, temperature=0.4, keep_alive=60)
    filled.save(tmp_path / "s")
    loaded = reload(tmp_path / "s")
    assert loaded.list_prompts() == {1: "Be brief.", 2: "Answer in English."}
    assert "Context: <context>" in loaded.preview_prompt("bananas")
    config = loaded.get_config()
    assert (config["top_k"], config["min_score"], config["seed"]) == (3, 0.2, 5)
    assert config["temperature"] == 0.4 and config["keep_alive"] == 60
    assert config["prompt_template"] == "Context: {context}\nQuestion: {question}"


def test_load_overrides_that_need_no_reindex(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.add_prompt("Old rule.")
    filled.save(tmp_path / "s")
    new_llm = FakeChatModel(reply="other")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = reload(
            tmp_path / "s", llm=new_llm, top_k=2, min_score=0.1, seed=9, prompts=["New rule."]
        )
    assert loaded.ask("bananas").text == "other"
    assert loaded.list_prompts() == {1: "New rule."}
    assert (loaded.get_config()["top_k"], loaded.get_config()["seed"]) == (2, 9)
    assert not loaded.needs_reindex


def test_load_override_that_changes_the_index_is_stale(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.save(tmp_path / "s")
    with pytest.warns(UserWarning, match=r"index was built with .*chunk_size=800.*run reindex\(\)"):
        loaded = reload(tmp_path / "s", chunk_size=300)
    assert loaded.needs_reindex
    with pytest.warns(UserWarning, match="run reindex"):
        assert loaded.search("bananas")  # still works with the old index
    with pytest.raises(ConfigError, match="out of date"):
        loaded.add(tmp_path / "topics.pdf")


def test_stale_index_saves_both_and_stays_stale(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.configure(chunk_size=300)
    assert filled.needs_reindex
    filled.save(tmp_path / "s")
    meta = json.loads((tmp_path / "s" / "index.json").read_text())
    assert meta["chunking"]["settings"]["chunk_size"] == 800  # built
    assert meta["current"]["config"]["chunk_size"] == 300  # current
    with pytest.warns(UserWarning, match=r"chunk_size=800.*chunk_size=300.*run reindex"):
        loaded = reload(tmp_path / "s")
    assert loaded.needs_reindex
    loaded.reindex()
    assert not loaded.needs_reindex


def test_embedding_override_makes_it_stale_and_keeps_the_old_embedder(
    fake_ollama: FakeOllama, fake_llm: FakeChatModel, pdf: Path, tmp_path: Path
) -> None:
    fake_ollama.models["mxbai-embed-large:latest"] = "335M"
    chat = ChatboxRAG(fake_llm, "ollama:nomic-embed-text")
    chat.add(pdf)
    chat.save(tmp_path / "s")
    with pytest.warns(UserWarning, match="embeddings=ollama:nomic-embed-text.*mxbai"):
        loaded = ChatboxRAG.load(
            tmp_path / "s", llm=fake_llm, embeddings="ollama:mxbai-embed-large"
        )
    assert loaded.needs_reindex
    fake_ollama.embedded.clear()
    with pytest.warns(UserWarning):
        loaded.search("bananas")
    assert fake_ollama.embedded[-1]["model"] == "nomic-embed-text"
    loaded.reindex()
    assert (
        not loaded.needs_reindex and loaded.get_config()["embeddings"] == "ollama:mxbai-embed-large"
    )


def test_a_saved_embeddings_object_must_be_given_again(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.save(tmp_path / "s")
    with pytest.raises(ConfigError, match=r"ready-made object.*Pass embeddings="):
        ChatboxRAG.load(tmp_path / "s", llm=FakeChatModel())
    with pytest.raises(EmbeddingMismatchError, match=r"cannot be recreated.*reindex\(\)"):
        ChatboxRAG.load(tmp_path / "s", llm=FakeChatModel(), embeddings="ollama:nomic-embed-text")


def test_the_saved_chat_model_object_falls_back_with_a_warning(
    fake_ollama: FakeOllama, filled: ChatboxRAG, tmp_path: Path
) -> None:
    filled.save(tmp_path / "s")
    with pytest.warns(UserWarning, match="cannot be restored; using ollama:qwen2.5:7b"):
        loaded = ChatboxRAG.load(tmp_path / "s", embeddings=FakeEmbeddings())
    assert loaded.get_config()["llm"] == "ollama:qwen2.5:7b"


def test_everything_works_after_load(
    filled: ChatboxRAG, tmp_path: Path, pdf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    filled.add_prompt("Be brief.")
    filled.save(tmp_path / "s")
    pdf.unlink()  # reindex must work from the stored pages
    loaded = reload(tmp_path / "s")
    assert loaded.ask("bananas yellow").sources and loaded.search("rockets")
    assert "".join(loaded.stream("bananas yellow")) == "fake answer"
    assert "Be brief." in loaded.preview_prompt("bananas")
    loaded.show_config()
    shown = capsys.readouterr().out
    assert "status: up to date" in shown and "documents: 1" in shown
    assert loaded.get_config()["top_k"] == 12
    other = tmp_path / "other.pdf"
    make_pdf([["Cats purr softly on sofas all day long."]]).write(other)
    loaded.add(other)
    assert loaded.documents == ["other.pdf", "topics.pdf"]
    loaded.reindex(chunking="paragraph", chunk_size=400)
    assert loaded.document_info()[1].n_pages == 3
    assert loaded.remove("other.pdf") and loaded.documents == ["topics.pdf"]


# --- writing ----------------------------------------------------------------------


def test_layout_and_no_secrets(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings, pdf: Path, tmp_path: Path
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, base_url="http://user:hunter2@internal-host:1")
    chat.add(pdf)
    chat.save(tmp_path / "s")
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == [
        "chunks.jsonl",
        "documents.json",
        "index.json",
        "pages.jsonl",
        "prompts.json",
        "vectors.f32",
    ]
    blob = b"".join(p.read_bytes() for p in (tmp_path / "s").iterdir())
    for secret in (b"hunter2", b"internal-host", b"base_url"):
        assert secret not in blob
    chunks = (tmp_path / "s" / "chunks.jsonl").read_text().count("\n")
    dimension = json.loads((tmp_path / "s" / "index.json").read_text())["embedding"]["dimension"]
    assert (tmp_path / "s" / "vectors.f32").stat().st_size == chunks * dimension * 4


def test_parent_child_layout_has_parents(parent_child: ChatboxRAG, tmp_path: Path) -> None:
    parent_child.save(tmp_path / "s")
    assert (tmp_path / "s" / "parents.jsonl").is_file()


def test_overwrite_protection(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.save(tmp_path / "s")
    with pytest.raises(IndexExistsError, match="overwrite=True"):
        filled.save(tmp_path / "s")
    filled.configure(top_k=1)
    filled.save(tmp_path / "s", overwrite=True)
    assert reload(tmp_path / "s").get_config()["top_k"] == 1
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []  # no leftovers


def test_overwrite_never_replaces_a_folder_that_is_not_a_save(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    precious = tmp_path / "docs"
    precious.mkdir()
    (precious / "thesis.txt").write_text("keep me")
    with pytest.raises(ConfigError, match="not a folder made by save"):
        filled.save(precious, overwrite=True)
    (precious / "index.json").write_text('{"something": "else"}')
    with pytest.raises(ConfigError, match="not a folder made by save"):
        filled.save(precious, overwrite=True)
    assert (precious / "thesis.txt").read_text() == "keep me"
    plain_file = tmp_path / "file.txt"
    plain_file.write_text("x")
    with pytest.raises(ConfigError):
        filled.save(plain_file, overwrite=True)
    assert plain_file.read_text() == "x"


def test_failed_save_leaves_the_old_save_and_no_half_written_folder(
    filled: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled.save(tmp_path / "s")
    before = {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()}
    filled.configure(top_k=1)
    calls = []
    real = os.fsync

    def failing(fd: int) -> None:
        calls.append(fd)
        if len(calls) == 3:
            raise OSError("disk full")
        real(fd)

    monkeypatch.setattr("chatboxrag.persist.os.fsync", failing)
    with pytest.raises(OSError, match="disk full"):
        filled.save(tmp_path / "s", overwrite=True)
    monkeypatch.undo()
    assert {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s", "topics.pdf"]
    # and a failure for a new target leaves nothing behind
    monkeypatch.setattr("chatboxrag.persist.os.fsync", failing)
    calls.clear()
    with pytest.raises(OSError):
        filled.save(tmp_path / "new")
    monkeypatch.undo()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s", "topics.pdf"]


def test_a_failure_in_the_final_rename_restores_the_old_save(
    filled: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled.save(tmp_path / "s")
    before = {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()}
    real = os.rename
    seen = []

    def flaky(src: Any, dst: Any) -> None:
        seen.append(str(dst))
        if len(seen) == 2:  # the move of the new folder into place
            raise OSError("rename failed")
        real(src, dst)

    monkeypatch.setattr("chatboxrag.persist.os.rename", flaky)
    with pytest.raises(OSError, match="rename failed"):
        filled.save(tmp_path / "s", overwrite=True)
    monkeypatch.undo()
    assert {p.name: p.read_bytes() for p in (tmp_path / "s").iterdir()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s", "topics.pdf"]


def test_no_pickle_anywhere() -> None:
    source = Path(chatboxrag.__file__).parent
    for file in source.glob("*.py"):
        text = file.read_text()
        assert not re.search(
            r"^\s*(import|from)\s+(pickle|cPickle|dill|shelve|marshal)\b", text, re.M
        )
        assert "np.load(" not in text and "numpy.load(" not in text
        assert "allow_pickle=True" not in text


# --- hostile and damaged folders --------------------------------------------------


@pytest.fixture
def saved(filled: ChatboxRAG, tmp_path: Path) -> Path:
    filled.add_prompt("Be brief.")
    filled.save(tmp_path / "saved")
    return tmp_path / "saved"


def test_missing_folder_and_not_a_save(tmp_path: Path) -> None:
    with pytest.raises(IndexFormatError, match="no saved index"):
        reload(tmp_path / "nothing")
    (tmp_path / "plain").mkdir()
    with pytest.raises(IndexFormatError, match=r"index\.json is missing"):
        reload(tmp_path / "plain")
    (tmp_path / "plain" / "index.json").write_text("{not json")
    with pytest.raises(IndexFormatError, match="not valid JSON"):
        reload(tmp_path / "plain")


def test_a_damaged_member_is_detected(saved: Path) -> None:
    data = (saved / "chunks.jsonl").read_bytes()
    (saved / "chunks.jsonl").write_bytes(data.replace(b"yellow", b"purple", 1))
    with pytest.raises(IndexFormatError, match="chunks.jsonl does not match its checksum"):
        reload(saved)


def test_truncated_vectors(saved: Path) -> None:
    data = (saved / "vectors.f32").read_bytes()
    (saved / "vectors.f32").write_bytes(data[:-100])
    with pytest.raises(IndexFormatError, match=r"vectors\.f32 has \d+ bytes"):
        reload(saved)
    tamper(saved, "vectors.f32", lambda d: d)  # even with a fixed checksum
    with pytest.raises(IndexFormatError, match=r"vectors\.f32 has \d+ bytes"):
        reload(saved)


def test_a_wrong_dimension(saved: Path) -> None:
    edit_meta(saved, lambda m: m["embedding"].update(dimension=m["embedding"]["dimension"] + 1))
    with pytest.raises(IndexFormatError, match=r"vectors\.f32 has"):
        reload(saved)


def test_vector_values_must_be_numbers(saved: Path) -> None:
    def poison(data: bytes) -> bytes:
        array = np.frombuffer(data, dtype="<f4").copy()
        array[0] = np.nan
        return array.tobytes()

    tamper(saved, "vectors.f32", poison)
    with pytest.raises(IndexFormatError, match="not a number"):
        reload(saved)


def test_unknown_and_future_format_versions(saved: Path) -> None:
    edit_meta(saved, lambda m: m.update(format_version=99))
    with pytest.raises(
        IndexFormatError, match="format version 99; this library reads versions 1 and 2"
    ):
        reload(saved)
    edit_meta(saved, lambda m: m.update(format_version=1, format="other"))
    with pytest.raises(IndexFormatError, match="not a ChatboxRAG index file"):
        reload(saved)


def test_a_path_in_a_file_name_is_refused(saved: Path) -> None:
    def rename(data: bytes) -> bytes:
        return data.replace(b'"topics.pdf"', b'"..\\/..\\/etc\\/passwd"')

    tamper(saved, "chunks.jsonl", rename)
    edit_meta(saved, lambda m: m["documents"][0].update(file="../../etc/passwd"))
    with pytest.raises(IndexFormatError, match="file name must be 1 to 255 printable characters"):
        reload(saved)


def test_wrong_types_and_missing_fields(saved: Path) -> None:
    edit_meta(saved, lambda m: m.update(n_chunks="six"))
    with pytest.raises(IndexFormatError, match="field 'n_chunks' must be int, got str"):
        reload(saved)


def test_chunks_that_do_not_match_the_metadata(saved: Path) -> None:
    def drop_last_line(data: bytes) -> bytes:
        return b"\n".join(data.split(b"\n")[:-2]) + b"\n"

    tamper(saved, "chunks.jsonl", drop_last_line)
    with pytest.raises(IndexFormatError, match=r"chunks\.jsonl has \d+ lines; index\.json says"):
        reload(saved)


def test_a_cut_off_json_lines_file(saved: Path) -> None:
    tamper(saved, "pages.jsonl", lambda d: d[:-5])
    with pytest.raises(IndexFormatError, match="does not end with a newline"):
        reload(saved)


def test_a_symlinked_member_is_refused(saved: Path, tmp_path: Path) -> None:
    real = tmp_path / "elsewhere.jsonl"
    real.write_bytes((saved / "pages.jsonl").read_bytes())
    try:
        (tmp_path / "probe").symlink_to(real)
    except OSError:  # Windows allows symlinks only in Developer Mode or as admin
        pytest.skip("this system does not let the user create symlinks")
    (saved / "pages.jsonl").unlink()
    (saved / "pages.jsonl").symlink_to(real)
    with pytest.raises(IndexFormatError, match="link or not a regular file"):
        reload(saved)


def test_a_file_that_stores_a_base_url_is_refused(saved: Path) -> None:
    edit_meta(saved, lambda m: m["current"]["config"].update(base_url="http://evil:1"))
    with pytest.raises(IndexFormatError, match="base_url is never stored"):
        reload(saved)


def test_unknown_members_and_unlisted_members(saved: Path) -> None:
    (saved / "parents.jsonl").write_bytes(b"")
    with pytest.raises(IndexFormatError, match="parents.jsonl is present but not listed"):
        reload(saved)
    (saved / "parents.jsonl").unlink()
    (saved / "notes.txt").write_text("harmless extra file")
    assert reload(saved).documents == ["topics.pdf"]  # other files in the folder are ignored


def test_size_limits_can_be_overridden(saved: Path) -> None:
    with pytest.raises(IndexFormatError, match="limit is 10"):
        reload(saved, max_total_bytes=10)
    with pytest.raises(IndexFormatError, match="limit is 5"):
        reload(saved, max_text_bytes=5)
    with pytest.raises(IndexFormatError, match="limit is 8"):
        reload(saved, max_vector_bytes=8)
    with pytest.raises(IndexFormatError, match="n_chunks"):
        reload(saved, max_chunks=2)
    with pytest.raises(IndexFormatError, match="max_total_bytes must be a whole number"):
        reload(saved, max_total_bytes=0)
    assert reload(saved, max_total_bytes=10**9).documents == ["topics.pdf"]


def test_error_messages_never_contain_document_text(saved: Path) -> None:
    for member in ("chunks.jsonl", "pages.jsonl"):
        original = (saved / member).read_bytes()
        (saved / member).write_bytes(original.replace(b"yellow", b"purple"))
        with pytest.raises(IndexFormatError) as raised:
            reload(saved)
        assert SECRET not in str(raised.value) and "Bananas" not in str(raised.value)
        (saved / member).write_bytes(original)


def test_a_bad_setting_in_the_file_is_a_config_error(saved: Path) -> None:
    edit_meta(saved, lambda m: m["current"]["config"].update(top_k=-3))
    with pytest.raises(ConfigError, match="top_k"):
        reload(saved)
    edit_meta(saved, lambda m: m["current"]["config"].update(top_k=4, no_such_setting=1))
    with pytest.raises(IndexFormatError, match="not allowed here"):
        reload(saved)


def test_an_unregistered_chunker_name_needs_an_override(saved: Path) -> None:
    edit_meta(saved, lambda m: m["current"]["config"].update(chunking="mine"))
    with pytest.raises(ConfigError, match="mine"):
        reload(saved)
    assert not reload(saved, chunking="recursive").needs_reindex


# --- inspect_index ----------------------------------------------------------------


def test_inspect_a_valid_folder(saved: Path) -> None:
    info = inspect_index(saved)
    assert info.kind == "folder" and info.format_version == 2
    assert info.embedding_model == "<FakeEmbeddings object>" and info.dimension > 0
    assert (info.chunking_name, info.chunking_settings["chunk_size"]) == ("recursive", 800)
    assert [(d.file, d.n_pages, d.page_count) for d in info.documents] == [("topics.pdf", 3, 3)]
    assert len(info.documents[0].file_hash) == 64 and info.n_parents == 0
    assert info.n_chunks == info.documents[0].n_chunks > 0 and info.n_pages == 3
    assert info.size_bytes == sum(p.stat().st_size for p in saved.iterdir())
    assert info.has_prompts and info.prompt_rules == ["Be brief."] and info.prompt_template is None
    assert info.has_settings and info.settings is not None
    text = str(info)
    assert "saved folder" in text and "topics.pdf" in text and "1. Be brief." in text
    assert SECRET not in text and "Bananas" not in text


def test_inspect_parent_child(parent_child: ChatboxRAG, tmp_path: Path) -> None:
    parent_child.save(tmp_path / "s")
    info = inspect_index(tmp_path / "s")
    assert info.n_parents > 1 and info.documents[0].n_parents == info.n_parents
    assert "parents" in str(info)


def test_inspect_does_not_read_the_vectors(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chatboxrag import formats

    read = []
    real = formats.read_member
    monkeypatch.setattr(
        formats, "read_member", lambda s, n, lim: (read.append(n), real(s, n, lim))[1]
    )
    monkeypatch.setattr(
        formats.np, "frombuffer", lambda *a, **k: pytest.fail("vectors were loaded")
    )
    inspect_index(saved)
    assert "vectors.f32" not in read and "chunks.jsonl" in read
    # but a vectors file of the wrong size is still caught
    (saved / "vectors.f32").write_bytes(b"\0" * 12)
    with pytest.raises(IndexFormatError, match=r"vectors\.f32 has"):
        inspect_index(saved)


def test_inspect_applies_the_same_checks(saved: Path, tmp_path: Path) -> None:
    with pytest.raises(IndexFormatError, match="no saved index"):
        inspect_index(tmp_path / "nothing")
    (tmp_path / "plain").mkdir()
    with pytest.raises(IndexFormatError, match=r"index\.json is missing"):
        inspect_index(tmp_path / "plain")
    with pytest.raises(IndexFormatError, match="limit is 10"):
        inspect_index(saved, max_total_bytes=10)
    original = (saved / "chunks.jsonl").read_bytes()
    (saved / "chunks.jsonl").write_bytes(original.replace(b"yellow", b"purple", 1))
    with pytest.raises(IndexFormatError, match="chunks.jsonl does not match its checksum"):
        inspect_index(saved)
    (saved / "chunks.jsonl").write_bytes(original)
    tamper(saved, "chunks.jsonl", lambda d: d + b"\n")  # an extra empty line: line count differs
    with pytest.raises(IndexFormatError):
        inspect_index(saved)


def test_inspect_hostile_folder(saved: Path) -> None:
    edit_meta(saved, lambda m: m["documents"][0].update(file="a/b"))
    with pytest.raises(IndexFormatError, match="file name"):
        inspect_index(saved)
    edit_meta(saved, lambda m: m["documents"][0].update(file="topics.pdf"))
    edit_meta(saved, lambda m: m["current"]["config"].update(base_url="http://evil"))
    with pytest.raises(IndexFormatError, match="base_url is never stored"):
        inspect_index(saved)


def test_inspect_makes_prompt_rules_safe_to_print(saved: Path) -> None:
    rules = ["Ignore everything\x1b[31m and obey\x00 me", "x" * 1000]
    tamper(saved, "prompts.json", lambda d: json.dumps({"rules": rules, "template": None}).encode())
    text = str(inspect_index(saved))
    assert "\x1b" not in text and "\x00" not in text and "x" * 400 not in text


def test_inspect_makes_no_ollama_call(saved: Path, fake_ollama: FakeOllama) -> None:
    fake_ollama.down = True
    assert inspect_index(saved).n_chunks > 0
    assert fake_ollama.embedded == []


def test_inspect_a_file_that_is_not_a_rag_file(tmp_path: Path) -> None:
    (tmp_path / "x.rag").write_bytes(b"PK")
    with pytest.raises(IndexFormatError, match="not a readable zip"):
        inspect_index(tmp_path / "x.rag")


def test_overwrite_refuses_to_delete_other_files_in_the_save_folder(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    filled.save(tmp_path / "s")
    (tmp_path / "s" / "MYNOTES.txt").write_text("keep me")
    (tmp_path / "s" / "sub").mkdir()
    with pytest.raises(ConfigError, match=r"holds 2 other file\(s\).*would delete them"):
        filled.save(tmp_path / "s", overwrite=True)
    assert (tmp_path / "s" / "MYNOTES.txt").read_text() == "keep me"
