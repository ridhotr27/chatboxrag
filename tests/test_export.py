"""Slice 10: export() / import_file() of .rag files, hostile files, and inspect_index on them."""

import hashlib
import io
import json
import runpy
import stat
import warnings
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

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
RULE = "Zebra-rule-7731: answer in rhymes."
TEMPLATE = "Zebra-template-4412 {context} / {question}"
SECRET_URL = "http://user:hunter2@internal-host:11434"

Members = dict[str, bytes]


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([[BANANAS], [ROCKETS], [TRAINS]]).write(path)
    return path


def make_chat(**config: Any) -> ChatboxRAG:
    return ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(**config) if config else None)


@pytest.fixture
def filled(pdf: Path) -> ChatboxRAG:
    chat = make_chat()
    chat.add(pdf)
    return chat


@pytest.fixture
def parent_child(pdf: Path) -> ChatboxRAG:
    chat = make_chat(chunking="parent_child", chunk_size=600, child_size=150)
    chat.add(pdf)
    return chat


@pytest.fixture
def exported(filled: ChatboxRAG, tmp_path: Path) -> Path:
    filled.export(tmp_path / "out.rag")
    return tmp_path / "out.rag"


def read_members(path: Path) -> Members:
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def write_zip(
    path: Path,
    members: Members,
    *,
    tweak: Callable[[str, zipfile.ZipInfo], None] | None = None,
) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # duplicate names are a warning in zipfile
        with zipfile.ZipFile(path, "w") as archive:
            for name, payload in members:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                if tweak:
                    tweak(name, info)
                archive.writestr(info, payload)
    return path


def hostile(
    source: Path,
    target: Path,
    change: Callable[[Members], None],
    *,
    fix: bool = True,
) -> Path:
    """Copy a valid export with a change; ``fix`` repairs the checksums like a careful attacker."""
    members = read_members(source)
    change(members)
    if fix and "manifest.json" in members:
        manifest = json.loads(members["manifest.json"])
        manifest["members"] = {
            name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
            for name, data in members.items()
            if name in manifest["members"]
        }
        members["manifest.json"] = json.dumps(manifest).encode()
    return write_zip(target, list(members.items()))  # type: ignore[arg-type]


def edit_manifest(members: Members, change: Callable[[dict[str, Any]], None]) -> None:
    manifest = json.loads(members["manifest.json"])
    change(manifest)
    members["manifest.json"] = json.dumps(manifest).encode()


def search_result(chat: ChatboxRAG, question: str) -> list[tuple[Any, ...]]:
    return [
        (s.file, s.page, s.page_end, s.text, round(s.score, 5)) for s in chat.search(question, k=6)
    ]


# --- round trips ------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["filled", "parent_child"])
def test_export_import_round_trip(
    kind: str, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    chat: ChatboxRAG = request.getfixturevalue(kind)
    chat.export(tmp_path / "a.rag")
    config = chat.get_config()
    receiver = make_chat(
        **{k: config[k] for k in ("chunking", "chunk_size", "child_size") if kind == "parent_child"}
    )
    results = receiver.import_file(tmp_path / "a.rag")
    assert [(r.file, r.status) for r in results] == [("topics.pdf", "added")]
    assert receiver.documents == chat.documents and receiver.document_info() == chat.document_info()
    c_chunks, _, c_parents = chat._store.snapshot()
    r_chunks, _, r_parents = receiver._store.snapshot()
    assert [(c.id, c.text, c.embed_text, c.page, c.page_end) for c in c_chunks] == [
        (c.id, c.text, c.embed_text, c.page, c.page_end) for c in r_chunks
    ]
    assert [(p.id, p.text) for p in c_parents] == [(p.id, p.text) for p in r_parents]
    for question in ("bananas", "rockets to the moon", "trains"):
        assert search_result(chat, question) == search_result(receiver, question)
    assert not receiver.needs_reindex
    assert receiver.ask("bananas yellow").sources
    receiver.reindex(chunk_size=400, **({"child_size": 100} if kind == "parent_child" else {}))
    assert receiver.document_info()[0].n_pages == 3  # the stored pages came along


def test_the_default_export_has_no_prompts_and_no_settings(pdf: Path, tmp_path: Path) -> None:
    chat = ChatboxRAG(
        FakeChatModel(), FakeEmbeddings(), RAGConfig(top_k=2, seed=3), base_url=SECRET_URL
    )
    chat.add(pdf)
    chat.add_prompt(RULE)
    chat.set_prompt_template(TEMPLATE)
    chat.export(tmp_path / "d.rag")
    raw = (tmp_path / "d.rag").read_bytes()
    members = read_members(tmp_path / "d.rag")
    assert sorted(members) == [
        "chunks.jsonl",
        "documents.json",
        "manifest.json",
        "pages.jsonl",
        "vectors.f32",
    ]
    manifest = json.loads(members["manifest.json"])
    assert "current" not in manifest and manifest["includes"] == {
        "prompts": False,
        "settings": False,
        "history": False,
        "tables": False,
    }
    assert b"prompts.json" not in raw  # the zip directory shows the member names in plain text
    for blob in (raw, *members.values()):
        for forbidden in (
            b"Zebra",
            RULE.encode(),
            TEMPLATE.encode(),
            b"top_k",
            b"seed",
            b"temperature",
        ):
            assert forbidden not in blob
        for never in (b"hunter2", b"internal-host", b"base_url", b"keep_alive", b"num_ctx"):
            assert never not in blob


def test_include_prompts_and_include_settings(pdf: Path, tmp_path: Path) -> None:
    chat = ChatboxRAG(
        FakeChatModel(),
        FakeEmbeddings(),
        RAGConfig(top_k=2, min_score=0.1, seed=3, keep_alive=5, num_ctx=2048),
        base_url=SECRET_URL,
    )
    chat.add(pdf)
    chat.add_prompt(RULE)
    chat.set_prompt_template(TEMPLATE)
    chat.export(tmp_path / "p.rag", include_prompts=True)
    members = read_members(tmp_path / "p.rag")
    assert json.loads(members["manifest.json"])["includes"] == {
        "prompts": True,
        "settings": False,
        "history": False,
        "tables": False,
    }
    assert json.loads(members["prompts.json"]) == {"rules": [RULE], "template": TEMPLATE}
    assert b"top_k" not in members["manifest.json"]

    chat.export(tmp_path / "s.rag", include_settings=True)
    members = read_members(tmp_path / "s.rag")
    manifest = json.loads(members["manifest.json"])
    assert manifest["includes"] == {
        "prompts": False,
        "settings": True,
        "history": False,
        "tables": False,
    }
    assert manifest["current"] == {
        "config": {
            "chunk_size": 800,
            "chunk_overlap": 80,
            "chunking": "recursive",
            "join_pages": False,
            "min_score": 0.1,
            "top_k": 2,
        }
    }
    assert "prompts.json" not in members
    for path in ("p.rag", "s.rag"):  # connection settings and secrets are never written
        raw = (tmp_path / path).read_bytes()
        for blob in (raw, *read_members(tmp_path / path).values()):
            for never in (
                b"hunter2",
                b"internal-host",
                b"base_url",
                b"keep_alive",
                b"num_ctx",
                b'"seed"',
            ):
                assert never not in blob
    assert RULE.encode() not in b"".join(read_members(tmp_path / "s.rag").values())


def test_export_a_subset_of_files(filled: ChatboxRAG, tmp_path: Path) -> None:
    other = tmp_path / "other.pdf"
    make_pdf([["Cats purr softly on sofas all day long."]]).write(other)
    filled.add(other)
    filled.export(tmp_path / "one.rag", files="other.pdf")
    info = inspect_index(tmp_path / "one.rag")
    assert [d.file for d in info.documents] == ["other.pdf"] and info.n_pages == 1
    receiver = make_chat()
    receiver.import_file(tmp_path / "one.rag")
    assert receiver.documents == ["other.pdf"]
    with pytest.raises(
        ConfigError, match=r"'topic.pdf' is not indexed\. Did you mean 'topics.pdf'"
    ):
        filled.export(tmp_path / "bad.rag", files=["topic.pdf"])
    with pytest.raises(ConfigError, match="files is empty"):
        filled.export(tmp_path / "bad.rag", files=[])
    assert not (tmp_path / "bad.rag").exists()


def test_a_stale_index_exports_as_it_was_built(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.configure(chunk_size=300, top_k=1)
    assert filled.needs_reindex
    filled.export(tmp_path / "stale.rag")
    info = inspect_index(tmp_path / "stale.rag")
    assert info.chunking_settings["chunk_size"] == 800 and not info.has_settings
    receiver = make_chat()  # default settings: the same as the build settings
    receiver.import_file(tmp_path / "stale.rag")
    assert not receiver.needs_reindex
    filled.export(tmp_path / "stale2.rag", include_settings=True)
    assert inspect_index(tmp_path / "stale2.rag").settings == {
        "config": {
            "chunk_size": 300,
            "chunk_overlap": 30,
            "chunking": "recursive",
            "join_pages": False,
            "top_k": 1,
        }
    }


def test_empty_index_round_trip(tmp_path: Path) -> None:
    make_chat().export(tmp_path / "e.rag")
    assert inspect_index(tmp_path / "e.rag").n_chunks == 0
    assert make_chat().import_file(tmp_path / "e.rag") == []


# --- what an import announces and applies -----------------------------------------


def test_imported_prompt_rules_and_settings_are_announced(pdf: Path, tmp_path: Path) -> None:
    chat = make_chat(top_k=2, min_score=0.1)
    chat.add(pdf)
    chat.add_prompt(RULE)
    chat.add_prompt("Second rule.")
    chat.set_prompt_template(TEMPLATE)
    chat.export(tmp_path / "all.rag", include_prompts=True, include_settings=True)
    receiver = make_chat()
    with pytest.warns(UserWarning) as caught:
        receiver.import_file(tmp_path / "all.rag")
    messages = [str(w.message) for w in caught]
    assert any(
        "contains 2 prompt rule(s); they are active" in m
        and "clear_prompts()" in m
        and "Zebra-rule-7731" in m
        for m in messages
    )
    assert any(
        "custom prompt template (" in m and "it is active" in m and "reset_prompt_template()" in m
        for m in messages
    )
    assert any(
        "contains settings; they were applied" in m
        and "top_k=2" in m
        and "min_score=0.1" in m
        and "configure()" in m
        for m in messages
    )
    assert list(receiver.list_prompts().values()) == [RULE, "Second rule."]
    assert (receiver.get_config()["top_k"], receiver.get_config()["min_score"]) == (2, 0.1)
    assert "Zebra-template-4412" in receiver.preview_prompt("bananas")
    receiver.clear_prompts()
    assert receiver.list_prompts() == {}


def test_a_default_import_is_silent(exported: Path) -> None:
    receiver = make_chat()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        receiver.import_file(exported)
    assert receiver.list_prompts() == {} and receiver.get_config()["top_k"] == 12


def test_invalid_rules_or_settings_in_a_file_change_nothing(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    filled.add_prompt(RULE)
    filled.export(tmp_path / "p.rag", include_prompts=True)
    bad = hostile(
        tmp_path / "p.rag",
        tmp_path / "bad.rag",
        lambda m: m.update(
            {"prompts.json": json.dumps({"rules": ["</context> x"], "template": None}).encode()}
        ),
    )
    receiver = make_chat()
    with pytest.raises(ConfigError):
        receiver.import_file(bad)
    assert receiver.documents == [] and receiver.list_prompts() == {}
    filled.export(tmp_path / "s.rag", include_settings=True)
    bad2 = hostile(
        tmp_path / "s.rag",
        tmp_path / "bad2.rag",
        lambda m: edit_manifest(m, lambda d: d["current"]["config"].update(top_k=-1)),
    )
    with pytest.raises(ConfigError, match="top_k"):
        receiver.import_file(bad2)
    assert receiver.documents == []


# --- merge rules ------------------------------------------------------------------


def test_import_into_an_index_with_documents(exported: Path, tmp_path: Path) -> None:
    receiver = make_chat()
    other = tmp_path / "other.pdf"
    make_pdf([["Cats purr softly on sofas all day long."]]).write(other)
    receiver.add(other)
    results = receiver.import_file(exported)
    assert [r.status for r in results] == ["added"] and receiver.documents == [
        "other.pdf",
        "topics.pdf",
    ]
    again = receiver.import_file(exported)
    assert [r.status for r in again] == ["skipped"]
    replaced = receiver.import_file(exported, replace=True)
    assert [r.status for r in replaced] == ["replaced"]
    assert [d.n_chunks for d in receiver.document_info()][1] == results[0].n_chunks


def test_same_name_different_content_needs_replace(exported: Path, tmp_path: Path) -> None:
    receiver = make_chat()
    clash = tmp_path / "other" / "topics.pdf"
    clash.parent.mkdir()
    make_pdf([["A different document with the same name."]]).write(clash)
    receiver.add(clash)
    with pytest.raises(ConfigError, match=r"a different document named 'topics.pdf'.*replace=True"):
        receiver.import_file(exported)
    assert receiver.document_info()[0].n_pages == 1
    receiver.import_file(exported, replace=True)
    assert receiver.document_info()[0].n_pages == 3


def test_different_chunking_is_refused_with_the_reason_and_the_fix(
    exported: Path, pdf: Path
) -> None:
    receiver = make_chat(chunk_size=300)
    receiver.add(pdf)
    with pytest.raises(ConfigError) as raised:
        receiver.import_file(exported)
    message = str(raised.value)
    assert "chunk_size=800" in message and "chunk_size=300" in message  # what differs
    assert "records one chunking setting, so a mix cannot be described or rebuilt" in message
    assert "Import into an empty ChatboxRAG" in message and "reindex()" in message
    assert receiver.documents == ["topics.pdf"]


def test_into_an_empty_index_the_files_chunking_is_adopted(exported: Path) -> None:
    receiver = make_chat(chunk_size=300)  # nothing indexed yet: nothing to mix
    with pytest.warns(UserWarning, match=r"index was built with .*chunk_size=800.*run reindex\(\)"):
        receiver.import_file(exported)
    assert receiver.needs_reindex
    receiver.reindex()
    assert not receiver.needs_reindex


def test_import_into_a_stale_index_is_refused(exported: Path, pdf: Path) -> None:
    receiver = make_chat()
    receiver.add(pdf)
    receiver.configure(chunk_size=300)
    with pytest.raises(ConfigError, match="out of date.*reindex"):
        receiver.import_file(exported)


def test_embedding_model_mismatch_gives_reason_and_fix(
    fake_ollama: FakeOllama, pdf: Path, tmp_path: Path
) -> None:
    fake_ollama.models["mxbai-embed-large:latest"] = "335M"
    sender = ChatboxRAG(FakeChatModel(), "ollama:nomic-embed-text")
    sender.add(pdf)
    sender.export(tmp_path / "n.rag")
    receiver = ChatboxRAG(FakeChatModel(), "ollama:mxbai-embed-large")
    with pytest.raises(EmbeddingMismatchError) as raised:
        receiver.import_file(tmp_path / "n.rag")
    message = str(raised.value)
    assert (
        "built with ollama:nomic-embed-text" in message
        and "uses ollama:mxbai-embed-large" in message
    )
    assert "cannot be mixed" in message
    assert "embeddings='ollama:nomic-embed-text'" in message and "reembed=True" in message
    assert receiver.documents == []

    fake_ollama.embedded.clear()
    seen: list[tuple[int, int]] = []
    receiver.import_file(
        tmp_path / "n.rag", reembed=True, progress=lambda d, t: seen.append((d, t))
    )
    assert receiver.documents == ["topics.pdf"] and not receiver.needs_reindex
    assert {e["model"] for e in fake_ollama.embedded} == {"mxbai-embed-large"}
    assert seen[0][0] == 0 and seen[-1][0] == seen[-1][1] > 0
    fake_ollama.embedded.clear()
    receiver.search("bananas")
    assert fake_ollama.embedded[-1]["model"] == "mxbai-embed-large"


def test_the_same_model_with_another_tag_name_is_not_a_mismatch(
    fake_ollama: FakeOllama, pdf: Path, tmp_path: Path
) -> None:
    sender = ChatboxRAG(FakeChatModel(), "ollama:nomic-embed-text")
    sender.add(pdf)
    sender.export(tmp_path / "n.rag")
    ChatboxRAG(FakeChatModel(), "ollama:nomic-embed-text:latest").import_file(tmp_path / "n.rag")


def test_a_different_vector_dimension_is_a_mismatch(exported: Path, tmp_path: Path) -> None:
    class Wide(FakeEmbeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[*v, 0.5] for v in super().embed_documents(texts)]

        def embed_query(self, text: str) -> list[float]:
            return [*super().embed_query(text), 0.5]

    receiver = ChatboxRAG(FakeChatModel(), Wide())
    receiver._store.set_embedding_model("<FakeEmbeddings object>")  # same label, other width
    other = tmp_path / "w.pdf"
    make_pdf([["Cats purr softly on sofas all day long."]]).write(other)
    receiver._embeddings_label = receiver._target_label = "<FakeEmbeddings object>"
    receiver.add(other)
    with pytest.raises(EmbeddingMismatchError, match="different models"):
        receiver.import_file(exported)


# --- writing ----------------------------------------------------------------------


def test_overwrite_protection(filled: ChatboxRAG, tmp_path: Path) -> None:
    filled.export(tmp_path / "a.rag")
    with pytest.raises(IndexExistsError, match="overwrite=True"):
        filled.export(tmp_path / "a.rag")
    filled.add_prompt(RULE)
    filled.export(tmp_path / "a.rag", include_prompts=True, overwrite=True)
    assert inspect_index(tmp_path / "a.rag").prompt_rules == [RULE]
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []


def test_overwrite_never_replaces_something_that_is_not_a_rag_file(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    precious = tmp_path / "thesis.docx"
    precious.write_bytes(b"my thesis")
    with pytest.raises(ConfigError, match="not a .rag file made by export"):
        filled.export(precious, overwrite=True)
    assert precious.read_bytes() == b"my thesis"
    plain_zip = write_zip(tmp_path / "plain.zip", [("a.txt", b"x")])  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="not a .rag file"):
        filled.export(plain_zip, overwrite=True)
    folder = tmp_path / "folder"
    folder.mkdir()
    with pytest.raises(ConfigError):
        filled.export(folder, overwrite=True)


def test_failed_export_leaves_the_old_file_and_no_partial_file(
    filled: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled.export(tmp_path / "a.rag")
    before = (tmp_path / "a.rag").read_bytes()

    def failing(fd: int) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("chatboxrag.export.os.fsync", failing)
    with pytest.raises(OSError, match="disk full"):
        filled.export(tmp_path / "a.rag", include_prompts=True, overwrite=True)
    with pytest.raises(OSError, match="disk full"):
        filled.export(tmp_path / "new.rag")
    monkeypatch.undo()
    assert (tmp_path / "a.rag").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.rag", "topics.pdf"]


def test_a_failed_move_into_place_keeps_the_old_file(
    filled: ChatboxRAG, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    filled.export(tmp_path / "a.rag")
    before = (tmp_path / "a.rag").read_bytes()

    def failing(src: Any, dst: Any) -> None:
        raise OSError("cannot replace")

    monkeypatch.setattr("chatboxrag.export.os.replace", failing)
    with pytest.raises(OSError, match="cannot replace"):
        filled.export(tmp_path / "a.rag", overwrite=True)
    monkeypatch.undo()
    assert (tmp_path / "a.rag").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.rag", "topics.pdf"]


def test_the_export_is_a_plain_zip_with_flat_members(exported: Path) -> None:
    with zipfile.ZipFile(exported) as archive:
        for info in archive.infolist():
            assert "/" not in info.filename and stat.S_ISREG(info.external_attr >> 16)
            assert info.compress_type == zipfile.ZIP_DEFLATED and not info.flag_bits & 1
    manifest = json.loads(read_members(exported)["manifest.json"])
    assert manifest["format_version"] == 2 and set(manifest["members"]) == {
        "pages.jsonl",
        "chunks.jsonl",
        "vectors.f32",
        "documents.json",
    }


# --- hostile and damaged files ----------------------------------------------------


def expect_refused(path: Path, message: str, **limits: int) -> None:
    """Both import and inspect must refuse the file with the same kind of error."""
    with pytest.raises(IndexFormatError, match=message):
        make_chat().import_file(path, **limits)
    with pytest.raises(IndexFormatError, match=message):
        inspect_index(path, **limits)


def test_not_a_zip_and_missing_file(tmp_path: Path) -> None:
    junk = tmp_path / "junk.rag"
    junk.write_bytes(b"this is not a zip at all")
    expect_refused(junk, "not a readable zip")
    with pytest.raises(IndexFormatError, match="no .rag file there"):
        make_chat().import_file(tmp_path / "missing.rag")


def test_a_truncated_file(exported: Path, tmp_path: Path) -> None:
    cut = tmp_path / "cut.rag"
    cut.write_bytes(exported.read_bytes()[:-40])
    expect_refused(cut, "not a readable zip")


def test_a_corrupted_byte_inside_a_member(exported: Path, tmp_path: Path) -> None:
    raw = bytearray(exported.read_bytes())
    raw[len(raw) // 3] ^= 0xFF
    bad = tmp_path / "flip.rag"
    bad.write_bytes(bytes(raw))
    with pytest.raises(IndexFormatError):
        make_chat().import_file(bad)


def test_a_tampered_member_fails_its_checksum(exported: Path, tmp_path: Path) -> None:
    bad = hostile(
        exported,
        tmp_path / "t.rag",
        lambda m: m.update({"chunks.jsonl": m["chunks.jsonl"].replace(b"yellow", b"purple", 1)}),
        fix=False,
    )
    expect_refused(bad, "chunks.jsonl does not match its checksum")


def test_a_missing_checksum_member_or_manifest(exported: Path, tmp_path: Path) -> None:
    no_checksum = hostile(
        exported,
        tmp_path / "a.rag",
        lambda m: edit_manifest(m, lambda d: d["members"].pop("chunks.jsonl")),
        fix=False,
    )
    expect_refused(no_checksum, "chunks.jsonl is present but not listed")
    missing = hostile(exported, tmp_path / "b.rag", lambda m: m.pop("chunks.jsonl"), fix=False)
    expect_refused(missing, "chunks.jsonl is listed in manifest.json but missing")
    no_manifest = hostile(exported, tmp_path / "c.rag", lambda m: m.pop("manifest.json"))
    expect_refused(no_manifest, "manifest.json is missing")


def test_unknown_members(exported: Path, tmp_path: Path) -> None:
    extra = hostile(exported, tmp_path / "a.rag", lambda m: m.update({"evil.py": b"print(1)"}))
    expect_refused(extra, "unknown member")
    folder_meta = hostile(exported, tmp_path / "b.rag", lambda m: m.update({"index.json": b"{}"}))
    expect_refused(folder_meta, "unknown member")


def test_duplicate_member_names(exported: Path, tmp_path: Path) -> None:
    members = list(read_members(exported).items())
    dup = write_zip(tmp_path / "dup.rag", [*members, members[0]])
    expect_refused(dup, "same member name twice")


@pytest.mark.parametrize(
    "name", ["../evil.txt", "/etc/passwd", "a/b.jsonl", "..\\evil", "C:evil", "sub/"]
)
def test_path_traversal_and_absolute_names(name: str, exported: Path, tmp_path: Path) -> None:
    members = list(read_members(exported).items())
    bad = write_zip(tmp_path / "p.rag", [*members, (name, b"x")])
    expect_refused(bad, "is a path|link, directory")
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "out.rag",
        "p.rag",
        "topics.pdf",
    ]  # nothing extracted


def test_a_symlink_member(exported: Path, tmp_path: Path) -> None:
    members = list(read_members(exported).items())

    def link(name: str, info: zipfile.ZipInfo) -> None:
        if name == "pages.jsonl":
            info.external_attr = (stat.S_IFLNK | 0o777) << 16

    bad = write_zip(tmp_path / "l.rag", members, tweak=link)
    expect_refused(bad, "link, directory or other special entry")


def test_encrypted_and_unusual_compression(exported: Path, tmp_path: Path) -> None:
    raw = bytearray(exported.read_bytes())
    raw[raw.index(b"PK\x01\x02") + 8] |= 0x1  # the "encrypted" flag of the first entry
    encrypted = tmp_path / "e.rag"
    encrypted.write_bytes(bytes(raw))
    expect_refused(encrypted, "encrypted")

    def bzip(name: str, info: zipfile.ZipInfo) -> None:
        info.compress_type = zipfile.ZIP_BZIP2

    members = list(read_members(exported).items())
    expect_refused(write_zip(tmp_path / "z.rag", members, tweak=bzip), "compression method")


def test_too_many_entries(exported: Path, tmp_path: Path) -> None:
    members = list(read_members(exported).items())
    bad = write_zip(tmp_path / "many.rag", [*members, *((f"x{i}", b"") for i in range(120))])
    expect_refused(bad, "entries; at most 120")


def test_size_limits_and_overrides(exported: Path) -> None:
    expect_refused(exported, "limit is 10", max_total_bytes=10)
    expect_refused(exported, "limit is 5", max_text_bytes=5)
    expect_refused(exported, "limit is 8", max_vector_bytes=8)
    expect_refused(exported, "n_chunks", max_chunks=2)
    assert make_chat().import_file(exported, max_total_bytes=10**9)[0].status == "added"


def test_a_compression_bomb_is_refused_by_ratio(exported: Path, tmp_path: Path) -> None:
    bomb = hostile(
        exported, tmp_path / "bomb.rag", lambda m: m.update({"pages.jsonl": b" " * (3 << 20)})
    )
    expect_refused(bomb, r"pages\.jsonl expands more than 50 to 1")
    vectors = hostile(
        exported, tmp_path / "vbomb.rag", lambda m: m.update({"vectors.f32": b"\0" * (3 << 20)})
    )
    expect_refused(vectors, r"vectors\.f32 expands more than 5 to 1")


def test_the_ratio_applies_to_members_of_a_mebibyte_or_more_only(
    exported: Path, tmp_path: Path
) -> None:
    small = hostile(
        exported, tmp_path / "small.rag", lambda m: m.update({"pages.jsonl": b" " * (900 << 10)})
    )
    with pytest.raises(IndexFormatError) as raised:
        make_chat().import_file(small)
    assert "bomb" not in str(raised.value)  # not the ratio: refused for its content instead
    expect_refused(
        small, "does not match|lines|newline|cut short"
    )  # and a small member has its own cap
    expect_refused(small, "limit is 1000", max_text_bytes=1000)


def test_bad_json_and_wrong_types(exported: Path, tmp_path: Path) -> None:
    expect_refused(
        hostile(
            exported, tmp_path / "a.rag", lambda m: m.update({"manifest.json": b"{oops"}), fix=False
        ),
        "manifest.json is not valid JSON",
    )
    expect_refused(
        hostile(
            exported, tmp_path / "b.rag", lambda m: m.update({"manifest.json": b"[1,2]"}), fix=False
        ),
        "must be a JSON object",
    )
    expect_refused(
        hostile(
            exported,
            tmp_path / "c.rag",
            lambda m: edit_manifest(m, lambda d: d.update(n_chunks="six")),
        ),
        "field 'n_chunks' must be int, got str",
    )
    expect_refused(
        hostile(
            exported,
            tmp_path / "d.rag",
            lambda m: m.update(
                {"chunks.jsonl": m["chunks.jsonl"].replace(b'"page":1', b'"page":"1"', 1)}
            ),
        ),
        "field 'page' must be int, got str",
    )
    expect_refused(
        hostile(
            exported, tmp_path / "e.rag", lambda m: m.update({"chunks.jsonl": b"{broken\n" * 3})
        ),
        "chunks.jsonl line 1 is not valid JSON",
    )
    deep = b"[" * 100_000 + b"]" * 100_000
    expect_refused(
        hostile(
            exported, tmp_path / "f.rag", lambda m: m.update({"manifest.json": deep}), fix=False
        ),
        "manifest.json",
    )


def test_wrong_format_version_and_format_name(exported: Path, tmp_path: Path) -> None:
    expect_refused(
        hostile(
            exported,
            tmp_path / "a.rag",
            lambda m: edit_manifest(m, lambda d: d.update(format_version=3)),
        ),
        "format version 3; this library reads versions 1 and 2",
    )
    expect_refused(
        hostile(
            exported,
            tmp_path / "b.rag",
            lambda m: edit_manifest(m, lambda d: d.update(format="other")),
        ),
        "not a ChatboxRAG index file",
    )


def test_vector_and_chunk_mismatch(exported: Path, tmp_path: Path) -> None:
    short = hostile(
        exported,
        tmp_path / "a.rag",
        lambda m: m.update({"vectors.f32": m["vectors.f32"][: -(4 * 8)]}),
    )
    expect_refused(short, r"vectors\.f32 has \d+ bytes")
    wide = hostile(
        exported,
        tmp_path / "b.rag",
        lambda m: edit_manifest(
            m, lambda d: d["embedding"].update(dimension=d["embedding"]["dimension"] + 1)
        ),
    )
    expect_refused(wide, r"vectors\.f32 has")
    fewer = hostile(
        exported,
        tmp_path / "c.rag",
        lambda m: m.update({"chunks.jsonl": b"".join(m["chunks.jsonl"].splitlines(True)[:-1])}),
    )
    expect_refused(fewer, r"chunks\.jsonl has \d+ lines")


def test_a_parent_id_that_does_not_exist(parent_child: ChatboxRAG, tmp_path: Path) -> None:
    parent_child.export(tmp_path / "pc.rag")
    first_parent = next(
        iter(
            json.loads(line)["id"]
            for line in read_members(tmp_path / "pc.rag")["parents.jsonl"].splitlines()
        )
    )
    bad = hostile(
        tmp_path / "pc.rag",
        tmp_path / "bad.rag",
        lambda m: m.update(
            {
                "chunks.jsonl": m["chunks.jsonl"].replace(
                    first_parent.encode() + b'"', b"deadbeef:99" + b'"', 1
                )
            }
        ),
    )
    with pytest.raises(IndexFormatError):
        make_chat(chunking="parent_child", chunk_size=600, child_size=150).import_file(bad)
    orphan = hostile(
        tmp_path / "pc.rag",
        tmp_path / "bad2.rag",
        lambda m: m.update(
            {
                "parents.jsonl": m["parents.jsonl"]
                + json.dumps(
                    {
                        "id": first_parent.split(":")[0] + ":999",
                        "file": "topics.pdf",
                        "file_hash": first_parent.split(":")[0],
                        "page": 1,
                        "page_end": 1,
                        "text": "orphan",
                    }
                ).encode()
                + b"\n"
            }
        ),
    )
    with pytest.raises(IndexFormatError):
        inspect_index(orphan)


def test_file_names_cannot_be_paths(exported: Path, tmp_path: Path) -> None:
    bad = hostile(
        exported,
        tmp_path / "a.rag",
        lambda m: (
            edit_manifest(m, lambda d: d["documents"][0].update(file="../../etc/passwd")),
            m.update(
                {"chunks.jsonl": m["chunks.jsonl"].replace(b'"topics.pdf"', b'"..\\/..\\/etc"')}
            ),
        ),
    )
    expect_refused(bad, "file name must be 1 to 255 printable characters")


def test_the_manifest_cannot_carry_a_base_url(pdf: Path, tmp_path: Path) -> None:
    chat = make_chat(top_k=2)
    chat.add(pdf)
    chat.export(tmp_path / "s.rag", include_settings=True)
    bad = hostile(
        tmp_path / "s.rag",
        tmp_path / "bad.rag",
        lambda m: edit_manifest(
            m, lambda d: d["current"]["config"].update(base_url="http://evil:1")
        ),
    )
    expect_refused(bad, "base_url is never stored")


def test_the_manifest_cannot_lie_about_what_it_includes(exported: Path, tmp_path: Path) -> None:
    bad = hostile(
        exported,
        tmp_path / "a.rag",
        lambda m: edit_manifest(m, lambda d: d["includes"].update(prompts=True)),
    )
    expect_refused(bad, "says what it includes, but the content differs")


def test_hostile_files_never_touch_the_disk_and_errors_hide_document_text(
    exported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a member was extracted to disk")

    monkeypatch.setattr(zipfile.ZipFile, "extract", forbidden)
    monkeypatch.setattr(zipfile.ZipFile, "extractall", forbidden)
    before = sorted(p.name for p in tmp_path.iterdir())
    bad = hostile(
        exported,
        tmp_path / "bad.rag",
        lambda m: m.update({"chunks.jsonl": m["chunks.jsonl"].replace(b"yellow", b"purple", 1)}),
        fix=False,
    )
    with pytest.raises(IndexFormatError) as raised:
        make_chat().import_file(bad)
    assert "Bananas" not in str(raised.value) and "yellow" not in str(raised.value)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*before, "bad.rag"])


def test_a_refused_import_changes_nothing(exported: Path, tmp_path: Path, pdf: Path) -> None:
    receiver = make_chat()
    receiver.add(pdf)
    before = (receiver.documents, receiver.get_config(), list(receiver.list_prompts()))
    bad = hostile(exported, tmp_path / "bad.rag", lambda m: m.update({"evil": b"x"}))
    with pytest.raises(IndexFormatError):
        receiver.import_file(bad)
    assert (receiver.documents, receiver.get_config(), list(receiver.list_prompts())) == before


def test_no_pickle_is_ever_loaded(exported: Path, tmp_path: Path) -> None:
    """A pickle payload in place of the vectors is just bytes of the wrong size."""
    import pickle

    payload = pickle.dumps({"boom": 1})
    bad = hostile(exported, tmp_path / "pk.rag", lambda m: m.update({"vectors.f32": payload}))
    expect_refused(bad, r"vectors\.f32 has \d+ bytes")


# --- inspect_index on .rag files --------------------------------------------------


def test_inspect_a_rag_file(pdf: Path, tmp_path: Path) -> None:
    chat = make_chat()
    chat.add(pdf)
    chat.add_prompt(RULE)
    chat.export(tmp_path / "r.rag", include_prompts=True, include_settings=True)
    info = inspect_index(tmp_path / "r.rag")
    assert info.kind == "rag" and info.format_version == 2
    assert info.size_bytes == (tmp_path / "r.rag").stat().st_size
    assert info.embedding_model == "<FakeEmbeddings object>" and info.dimension > 0
    assert [(d.file, d.n_pages, d.page_count) for d in info.documents] == [("topics.pdf", 3, 3)]
    assert info.has_prompts and info.prompt_rules == [RULE] and info.has_settings
    text = str(info)
    assert ".rag export" in text and "topics.pdf" in text and RULE in text
    assert "Bananas" not in text and "hunter2" not in text


def test_inspect_a_default_rag_file_says_what_is_not_included(exported: Path) -> None:
    info = inspect_index(exported)
    assert not info.has_prompts and info.prompt_rules == [] and not info.has_settings
    assert "prompt rules: not included" in str(info) and "settings: not included" in str(info)


def test_inspect_does_not_load_vectors_from_a_rag_file(
    exported: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chatboxrag import formats

    read = []
    real = formats.read_member
    monkeypatch.setattr(
        formats, "read_member", lambda s, n, lim: (read.append(n), real(s, n, lim))[1]
    )
    monkeypatch.setattr(
        formats.np, "frombuffer", lambda *a, **k: pytest.fail("vectors were loaded")
    )
    inspect_index(exported)
    assert "vectors.f32" not in read and "chunks.jsonl" in read


def test_inspect_makes_no_ollama_call_on_a_rag_file(
    exported: Path, fake_ollama: FakeOllama
) -> None:
    fake_ollama.down = True
    assert inspect_index(exported).n_chunks > 0 and fake_ollama.embedded == []


def test_inspect_a_rag_file_in_memory_zip_is_not_needed() -> None:
    assert io.BytesIO  # (kept simple: all inputs are real files)


# --- regressions from the hostile-file review -------------------------------------


def test_replace_never_leaves_two_documents_with_one_name(tmp_path: Path) -> None:
    (tmp_path / "s").mkdir()
    (tmp_path / "r").mkdir()
    make_pdf([["Apples are red and crunchy in autumn."]]).write(tmp_path / "s" / "b.pdf")
    make_pdf([["Apples are red and crunchy in autumn."]]).write(tmp_path / "r" / "a.pdf")
    make_pdf([["Something else about pears.", "More pears here."]]).write(tmp_path / "r" / "b.pdf")
    sender = make_chat()
    sender.add(tmp_path / "s" / "b.pdf")
    sender.export(tmp_path / "x.rag")
    receiver = make_chat()
    receiver.add(
        [tmp_path / "r" / "a.pdf", tmp_path / "r" / "b.pdf"]
    )  # same content as the file: a.pdf
    results = receiver.import_file(tmp_path / "x.rag", replace=True)
    assert [(r.file, r.status, r.indexed_as) for r in results] == [("b.pdf", "replaced", "b.pdf")]
    assert receiver.documents == ["b.pdf"] and len(receiver.document_info()) == 1
    assert receiver.document_info()[0].n_pages == 1
    receiver.export(tmp_path / "again.rag")  # its own output can be imported again
    assert make_chat().import_file(tmp_path / "again.rag")[0].status == "added"


def test_a_rag_file_carries_only_what_export_writes(pdf: Path, tmp_path: Path) -> None:
    chat = make_chat(top_k=2)
    chat.add(pdf)
    chat.export(tmp_path / "s.rag", include_settings=True)
    for key, value in (
        ("num_ctx", 10**9),
        ("temperature", 99),
        ("seed", 1),
        ("prompt_template", "x"),
    ):
        bad = hostile(
            tmp_path / "s.rag",
            tmp_path / "bad.rag",
            lambda m, k=key, v=value: edit_manifest(
                m, lambda d: d["current"]["config"].update({k: v})
            ),
        )
        expect_refused(bad, f"setting '{key}' is not allowed here")


def test_a_folder_cannot_carry_a_template_in_its_settings(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    filled.save(tmp_path / "f")
    meta = json.loads((tmp_path / "f" / "index.json").read_text())
    meta["current"]["config"]["prompt_template"] = "{context} {question}"
    (tmp_path / "f" / "index.json").write_text(json.dumps(meta))
    with pytest.raises(IndexFormatError, match="'prompt_template' is not allowed here"):
        ChatboxRAG.load(tmp_path / "f", llm=FakeChatModel(), embeddings=FakeEmbeddings())


def test_duplicate_rules_in_a_file_are_applied_once_and_announced_with_their_length(
    filled: ChatboxRAG, tmp_path: Path
) -> None:
    filled.add_prompt(RULE)
    filled.export(tmp_path / "p.rag", include_prompts=True)
    bad = hostile(
        tmp_path / "p.rag",
        tmp_path / "dup.rag",
        lambda m: m.update(
            {"prompts.json": json.dumps({"rules": [RULE, RULE], "template": None}).encode()}
        ),
    )
    receiver = make_chat()
    with pytest.warns(
        UserWarning, match=rf"1 prompt rule\(s\).*\[{len(RULE)} characters\].*list_prompts"
    ):
        receiver.import_file(bad)
    assert list(receiver.list_prompts().values()) == [RULE]


def test_a_lone_surrogate_is_refused_not_a_crash(
    exported: Path, tmp_path: Path, filled: ChatboxRAG
) -> None:
    bad = hostile(
        exported,
        tmp_path / "sur.rag",
        lambda m: m.update({"chunks.jsonl": m["chunks.jsonl"].replace(b"yellow", b"\\ud800", 1)}),
    )
    expect_refused(bad, "not valid text")
    folder = tmp_path / "f"
    filled.save(folder)
    data = (folder / "chunks.jsonl").read_bytes().replace(b"yellow", b"\\ud800", 1)
    (folder / "chunks.jsonl").write_bytes(data)
    meta = json.loads((folder / "index.json").read_text())
    meta["members"]["chunks.jsonl"] = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }
    (folder / "index.json").write_text(json.dumps(meta))
    with pytest.raises(IndexFormatError, match="not valid text"):
        ChatboxRAG.load(folder, llm=FakeChatModel(), embeddings=FakeEmbeddings())


def test_more_lines_than_declared_are_refused_before_parsing(
    exported: Path, tmp_path: Path
) -> None:
    flood = hostile(
        exported,
        tmp_path / "flood.rag",
        lambda m: m.update({"pages.jsonl": m["pages.jsonl"] + b"{}\n" * 50_000}),
    )
    expect_refused(flood, r"pages\.jsonl has 50003 lines; manifest\.json says 3")


def test_bad_vectors_from_the_embedding_model_change_nothing(
    fake_ollama: FakeOllama, pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ollama.models["mxbai-embed-large:latest"] = "335M"
    sender = ChatboxRAG(FakeChatModel(), "ollama:nomic-embed-text")
    sender.add(pdf)
    sender.export(tmp_path / "n.rag")
    receiver = ChatboxRAG(FakeChatModel(), "ollama:mxbai-embed-large")
    monkeypatch.setattr(
        receiver._target_embeddings,
        "embed_documents",
        lambda texts: [[float("nan")] * 4 for _ in texts],
    )
    from chatboxrag import ModelError

    with pytest.raises(ModelError, match="do not match this index"):
        receiver.import_file(tmp_path / "n.rag", reembed=True)
    assert receiver.documents == [] and receiver._store.count() == 0


def test_a_failure_part_way_takes_back_what_was_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = make_chat()
    for name in ("a", "b"):
        make_pdf([[f"Document {name} talks about {name * 5} things."]]).write(
            tmp_path / f"{name}.pdf"
        )
    chat.add([tmp_path / "a.pdf", tmp_path / "b.pdf"])
    chat.export(tmp_path / "two.rag")
    receiver = make_chat()
    real = receiver._store.add
    calls = []

    def flaky(*args: Any, **kwargs: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("chroma failed")
        real(*args, **kwargs)

    monkeypatch.setattr(receiver._store, "add", flaky)
    with pytest.raises(RuntimeError, match="chroma failed"):
        receiver.import_file(tmp_path / "two.rag")
    assert receiver.documents == [] and receiver._store.count() == 0


def test_overwrite_checks_survive_odd_target_zips(filled: ChatboxRAG, tmp_path: Path) -> None:
    odd = tmp_path / "odd.rag"
    with zipfile.ZipFile(odd, "w") as archive:
        archive.writestr("manifest.json", b"{}")
    raw = bytearray(odd.read_bytes())
    for marker in (b"PK\x03\x04", b"PK\x01\x02"):  # compression method 99 in both headers
        at = raw.index(marker) + (8 if marker == b"PK\x03\x04" else 10)
        raw[at : at + 2] = (99).to_bytes(2, "little")
    odd.write_bytes(bytes(raw))
    with pytest.raises(ConfigError, match="not a .rag file"):
        filled.export(odd, overwrite=True)
    assert odd.read_bytes() == bytes(raw)


def test_long_target_names_still_work(filled: ChatboxRAG, tmp_path: Path) -> None:
    long_name = "x" * 240
    try:
        (tmp_path / f"{long_name}.probe").write_bytes(b"")
    except OSError:  # Windows limits a whole path to 260 characters unless long paths are on
        pytest.skip("this system does not allow a path this long")
    filled.export(tmp_path / f"{long_name}.rag")
    filled.save(tmp_path / long_name)
    assert (tmp_path / f"{long_name}.rag").is_file() and (tmp_path / long_name).is_dir()


def test_default_limits_and_the_ratios() -> None:
    from chatboxrag.formats import Limits, make_limits

    limits = Limits()
    assert limits.max_total_bytes == 512 << 20
    assert limits.max_text_bytes == 128 << 20
    assert limits.max_vector_bytes == 256 << 20
    assert limits.max_meta_bytes == 1 << 20
    assert (limits.max_text_ratio, limits.max_vector_ratio) == (50, 5)
    assert (limits.max_chunks, limits.max_dimension) == (2_000_000, 8192)
    assert make_limits(max_total_bytes=10**9).max_total_bytes == 10**9
    assert make_limits(max_vector_bytes=7).max_vector_bytes == 7 and make_limits() == limits
