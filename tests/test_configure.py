"""Slice 8: get_config, show_config, configure, stale index, reindex, progress, batching."""

import runpy
import warnings
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import (
    ChatboxRAG,
    ConfigError,
    ModelNotInstalledError,
    OllamaUnreachableError,
    RAGConfig,
)
from chatboxrag.chunking import chunk_pdf, make_chunker
from chatboxrag.config import resolve
from chatboxrag.loaders import load_pdf
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]

BANANAS = " ".join(f"Bananas are yellow and sweet, fruit number {i}." for i in range(10))
ROCKETS = " ".join(f"Rockets fly to the moon on mission {i}." for i in range(10))
TRAINS = " ".join(f"Trains run on rails past station {i}." for i in range(10))


class OtherEmbeddings(FakeEmbeddings):
    """A different embeddings class, so it counts as another embedding model."""


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([[BANANAS], [ROCKETS], [TRAINS]]).write(path)
    return path


@pytest.fixture
def chat(fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings) -> ChatboxRAG:
    return ChatboxRAG(fake_llm, fake_embeddings)


@pytest.fixture
def filled(chat: ChatboxRAG, pdf: Path) -> ChatboxRAG:
    chat.add(pdf)
    return chat


def named_chat(fake_ollama: FakeOllama, **models: str) -> ChatboxRAG:
    """A chat with named Ollama models (the fake server lists them)."""
    fake_ollama.models.update({"qwen2:7b": "7.6B", "mxbai-embed-large:latest": "335M"})
    return ChatboxRAG(
        models.get("llm", "ollama:qwen2:0.5b"), models.get("emb", "ollama:nomic-embed-text")
    )


def index_ids(chat: ChatboxRAG) -> list[str]:
    return sorted(chat._store._collection.get(include=[])["ids"])


# --- get_config -------------------------------------------------------------------


def test_get_config_has_resolved_values(chat: ChatboxRAG) -> None:
    config = chat.get_config()
    assert config["chunking"] == "recursive"
    assert (config["chunk_size"], config["chunk_overlap"], config["top_k"]) == (800, 80, 12)
    assert (config["child_size"], config["child_overlap"]) == (300, 30)
    assert config["chunker"] == {
        "name": "recursive",
        "settings": {"chunk_size": 800, "chunk_overlap": 80, "join_pages": False},
    }
    assert config["llm"] == "<FakeChatModel object>"
    assert config["embeddings"] == "<FakeEmbeddings object>"
    assert config["llm_size_class"] == "small"
    assert (config["num_ctx"], config["max_tokens"], config["keep_alive"]) == (6144, 256, 1800)
    # None only where None is meant.
    nones = {name for name, value in config.items() if value is None}
    assert nones == {"min_score", "seed", "prompt_template"}


def test_get_config_per_method_and_named_models(fake_ollama: FakeOllama) -> None:
    config = RAGConfig(chunking="parent_child")
    chat = ChatboxRAG("ollama:qwen2:0.5b", "ollama:nomic-embed-text", config)
    values = chat.get_config()
    assert (values["chunk_size"], values["child_size"], values["child_overlap"]) == (800, 300, 30)
    assert values["top_k"] == 4
    assert values["llm"] == "ollama:qwen2:0.5b"
    assert values["embeddings"] == "ollama:nomic-embed-text"
    assert values["llm_size_class"] == "tiny"
    assert values["base_url"] == "http://127.0.0.1:11434"
    assert values["chunker"]["name"] == "parent_child"


def test_get_config_is_a_copy_and_reads_the_live_prompt(chat: ChatboxRAG) -> None:
    chat.add_prompt("Be brief.")
    chat.set_prompt_template("Q: {question}\nC: {context}")
    config = chat.get_config()
    assert config["prompt_rules"] == ["Be brief."]
    assert config["prompt_template"] == "Q: {question}\nC: {context}"
    config["top_k"] = 99
    config["chunker"]["settings"]["chunk_size"] = 1
    config["prompt_rules"].append("x")
    assert chat.get_config()["top_k"] == 12
    assert chat.get_config()["chunker"]["settings"]["chunk_size"] == 800
    assert chat.list_prompts() == {1: "Be brief."}


# --- show_config ------------------------------------------------------------------


def test_show_config_up_to_date(filled: ChatboxRAG, capsys: pytest.CaptureFixture[str]) -> None:
    filled.add_prompt("Secret rule text")
    assert filled.show_config() is None
    out = capsys.readouterr().out
    for title in ("Chunking", "Retrieval", "Models", "Prompt", "Index"):
        assert title in out
    assert "status: up to date" in out
    assert "documents: 1" in out and "pages kept: 3" in out
    assert "chunk_size         800" in out
    assert "*" not in out.split("Chunking")[1].split("Retrieval")[0]  # nothing differs
    assert "group_size" in out and "(not used by this method)" in out
    # Never anything that could be document, file or rule text.
    for text in ("Bananas", "topics.pdf", "Secret rule"):
        assert text not in out


def test_show_config_marks_changes_and_stale_index(
    filled: ChatboxRAG, capsys: pytest.CaptureFixture[str]
) -> None:
    filled.configure(chunk_size=300, top_k=2)
    filled.show_config()
    out = capsys.readouterr().out
    assert "STALE" in out and "reindex()" in out
    assert "chunk_size=800" in out and "chunk_size=300" in out
    line = next(line for line in out.splitlines() if line.strip().startswith("chunk_size"))
    assert "*" in line and "(default 800)" in line
    top_k = next(line for line in out.splitlines() if line.strip().startswith("top_k"))
    assert "(default 12)" in top_k
    assert "built with: chunking='recursive' chunk_size=800" in out


def test_show_config_empty_index_and_min_score(
    chat: ChatboxRAG, capsys: pytest.CaptureFixture[str]
) -> None:
    chat.show_config()
    out = capsys.readouterr().out
    assert "documents: 0" in out and "nothing indexed yet" in out
    assert "min_score          off" in out


# --- configure --------------------------------------------------------------------


def test_configure_changes_only_what_is_passed(filled: ChatboxRAG) -> None:
    before = filled.get_config()
    change = filled.configure(top_k=2, seed=7)
    assert change.changed == {"top_k": (12, 2), "seed": (None, 7)}
    assert change.needs_reindex is False
    after = filled.get_config()
    assert {k: v for k, v in after.items() if before[k] != v} == {"top_k": 2, "seed": 7}


def test_configure_none_goes_back_to_automatic(chat: ChatboxRAG) -> None:
    chat.configure(top_k=2, chunk_size=300)
    assert chat.get_config()["chunk_overlap"] == 30
    chat.configure(top_k=None, chunk_size=None)
    config = chat.get_config()
    assert (config["top_k"], config["chunk_size"], config["chunk_overlap"]) == (12, 800, 80)


def test_unset_values_follow_the_method(chat: ChatboxRAG) -> None:
    chat.configure(chunking="parent_child")
    config = chat.get_config()
    assert (config["chunk_size"], config["child_size"], config["top_k"]) == (800, 300, 4)
    chat.configure(chunk_size=1000, child_size=250, top_k=3)
    chat.configure(chunking="paragraph")
    assert chat.get_config()["chunk_size"] == 1000  # an explicit value is kept


def test_configure_error_changes_nothing(filled: ChatboxRAG) -> None:
    before = filled.get_config()
    for bad in (
        {"top_k": 2, "chunk_size": -5},
        {"top_k": 2, "no_such_setting": 1},
        {"top_k": 2, "min_score": 7},
        {"top_k": 2, "chunking": "parent_child", "child_size": 5000},
        {"top_k": 2, "llm": 42},
    ):
        with pytest.raises(ConfigError):
            filled.configure(**bad)
        assert filled.get_config() == before
        assert not filled.needs_reindex


def test_settings_that_need_no_reindex_apply_at_once(
    filled: ChatboxRAG, fake_llm: FakeChatModel
) -> None:
    ids = index_ids(filled)
    filled.configure(top_k=1)
    assert len(filled.search("bananas")) == 1
    assert len(filled.ask("bananas yellow").sources) == 1
    filled.configure(min_score=0.999)
    assert filled.ask("bananas yellow").sources == []  # below min_score: model not called
    assert len(fake_llm.prompts) == 1
    filled.configure(min_score=None, prompt_template="Context: {context}\nQ: {question}")
    assert filled.preview_prompt("bananas").startswith("Context: ")
    filled.configure(seed=3)
    assert not filled.needs_reindex
    assert index_ids(filled) == ids


def test_irrelevant_setting_warns(chat: ChatboxRAG) -> None:
    with pytest.warns(UserWarning, match="group_size is ignored by chunking='recursive'"):
        chat.configure(group_size=3)


def test_switching_method_warns_about_settings_that_become_ignored(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    config = RAGConfig(chunking="parent_child", chunk_size=600, child_size=200)
    chat = ChatboxRAG(fake_llm, fake_embeddings, config)
    with pytest.warns(UserWarning, match="child_size is ignored by chunking='recursive'"):
        chat.configure(chunking="recursive")


def test_no_warning_when_everything_applies(chat: ChatboxRAG) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chat.configure(chunk_size=500, chunk_overlap=50, top_k=3, seed=1)
        chat.configure(chunking="paragraph", chunk_overlap=None, min_chunk_chars=100)


def test_configure_budget_warning(chat: ChatboxRAG) -> None:
    with pytest.warns(UserWarning, match=r"top_k \(30\)"):
        chat.configure(top_k=30)


def test_configure_warns_at_the_callers_line(chat: ChatboxRAG) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        chat.configure(group_size=3)
    assert caught[0].filename == __file__


def test_base_url_and_model_have_their_own_messages(chat: ChatboxRAG) -> None:
    with pytest.raises(ConfigError, match="base_url cannot be changed after construction"):
        chat.configure(base_url="http://elsewhere:11434")
    with pytest.raises(ConfigError, match=r"unknown setting 'model': use llm=\.\.\."):
        chat.configure(model="ollama:qwen2:7b")


def test_connection_settings_rebuild_the_chat_model(fake_ollama: FakeOllama) -> None:
    chat = named_chat(fake_ollama)
    old = chat._llm
    chat.configure(num_ctx=8192, keep_alive=60, temperature=0.5, seed=4, max_tokens=100)
    assert chat._llm is not old
    llm: Any = chat._llm
    assert (llm.num_ctx, llm.keep_alive, llm.temperature, llm.seed) == (8192, 60, 0.5, 4)
    assert llm.num_predict == 100
    assert chat._target_embeddings.keep_alive == 60  # type: ignore[attr-defined]
    same = chat._llm
    chat.configure(top_k=2)
    assert chat._llm is same  # not rebuilt when no model setting changed


def test_model_settings_with_a_ready_chat_model_are_ignored(
    chat: ChatboxRAG, caplog: pytest.LogCaptureFixture
) -> None:
    llm = chat._llm
    chat.configure(temperature=0.9)
    assert chat._llm is llm
    assert chat.get_config()["temperature"] == 0.9
    assert "ignored: a chat model object keeps its own settings" in caplog.text


# --- error messages ---------------------------------------------------------------

MESSAGES = [
    ({"chunking": "paragrph"}, r"unknown chunking method 'paragrph'.*Did you mean 'paragraph'\?"),
    ({"chunk_sise": 5}, r"unknown setting 'chunk_sise'\. Did you mean 'chunk_size'\? Valid"),
    ({"ll": "x"}, r"unknown setting 'll'\. Did you mean 'llm'\?"),
    ({"chunk_size": -5}, r"chunk_size must be a whole number, 1 or more; got -5"),
    ({"chunk_size": "800"}, r"chunk_size must be a whole number, 1 or more; got '800'"),
    ({"top_k": 0}, r"top_k must be a whole number, 1 or more; got 0"),
    ({"top_k": "4"}, r"top_k must be a whole number, 1 or more; got '4'"),
    ({"top_k": True}, r"top_k must be a whole number, 1 or more; got True"),
    ({"min_score": "x"}, r"min_score must be a number from -1 to 1.*got 'x'"),
    ({"temperature": -1}, r"temperature must be a number, 0 or more; got -1"),
    ({"keep_alive": 1.5}, r"keep_alive must be whole seconds.*got 1\.5"),
    (
        {"chunk_overlap": 900},
        r"chunk_overlap must be at least 0 and smaller than chunk_size \(800\), got 900",
    ),
    (
        {"chunking": "parent_child", "chunk_size": 300, "child_size": 300},
        r"child_size must be smaller than chunk_size \(300\), got 300",
    ),
    (
        {"chunking": "parent_child", "child_size": 100, "child_overlap": 100},
        r"child_overlap must be smaller than child_size \(100\), got 100",
    ),
    (
        {"parent_chunking": "paragrap"},
        r"parent_chunking must be one of recursive, paragraph, page; got 'paragrap'\. "
        r"Did you mean 'paragraph'\?",
    ),
    (
        {"llm_size_class": "smal"},
        r"llm_size_class must be one of .*got 'smal'\. Did you mean 'small'",
    ),
    ({"join_pages": "yes"}, r"join_pages must be True or False, got 'yes'"),
    (
        {"prompt_template": "no fields"},
        r"prompt_template must use the \{context\} and \{question\}",
    ),
]


@pytest.mark.parametrize(("settings", "message"), MESSAGES)
def test_configure_error_messages(chat: ChatboxRAG, settings: dict[str, Any], message: str) -> None:
    before = chat.get_config()
    with pytest.raises(ConfigError, match=message):
        chat.configure(**settings)
    assert chat.get_config() == before


@pytest.mark.parametrize(
    ("settings", "message"),
    [m for m in MESSAGES if "no fields" not in m[0].get("prompt_template", "")],
)
def test_construction_gives_the_same_messages(settings: dict[str, Any], message: str) -> None:
    config = {k: v for k, v in settings.items() if k not in ("chunk_sise", "ll")}
    if len(config) != len(settings):
        return  # unknown names are only possible in configure()
    with pytest.raises(ConfigError, match=message):
        RAGConfig(**config)


def test_unknown_provider_gets_a_suggestion(chat: ChatboxRAG) -> None:
    with pytest.raises(ConfigError, match="Did you mean 'ollama'"):
        chat.configure(llm="olama:qwen2:7b")


# --- changing the chat model ------------------------------------------------------


def test_model_change_to_an_installed_model(fake_ollama: FakeOllama) -> None:
    chat = named_chat(fake_ollama)
    assert chat.get_config()["llm_size_class"] == "tiny"
    change = chat.configure(llm="ollama:qwen2:7b")
    assert change.changed["llm"] == ("ollama:qwen2:0.5b", "ollama:qwen2:7b")
    assert change.changed["llm_size_class"] == ("tiny", "medium")  # from Ollama's parameter size
    llm: Any = chat._llm
    assert llm.model == "qwen2:7b"
    assert chat.check().llm.name == "qwen2:7b"
    assert not change.needs_reindex


def test_model_change_to_a_missing_model_keeps_the_old_one(fake_ollama: FakeOllama) -> None:
    chat = named_chat(fake_ollama)
    old_llm, before = chat._llm, chat.get_config()
    with pytest.raises(ModelNotInstalledError) as raised:
        chat.configure(llm="ollama:qwen2:7bb", top_k=2)
    message = str(raised.value)
    assert "Installed:" in message and "qwen2:7b" in message
    assert "Did you mean 'ollama:qwen2:7b'?" in message and "ollama pull qwen2:7bb" in message
    assert chat._llm is old_llm
    assert chat.get_config() == before  # top_k=2 was not applied either


def test_model_change_privacy_and_errors(
    fake_ollama: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    chat = named_chat(fake_ollama)
    with pytest.raises(ConfigError, match="cloud model"):
        chat.configure(llm="ollama:gpt-oss:120b-cloud")
    with pytest.raises(ConfigError, match="invalid model name"):
        chat.configure(llm="qwen2:7b")
    fake_ollama.down = True
    with pytest.raises(OllamaUnreachableError):
        chat.configure(llm="ollama:qwen2:7b")
    assert chat.get_config()["llm"] == "ollama:qwen2:0.5b"

    fake_ollama.down = False
    remote = ChatboxRAG("ollama:qwen2:0.5b", "ollama:nomic-embed-text", base_url="http://far:1")
    caplog.clear()
    fake_ollama.models["qwen2:7b"] = "7.6B"
    remote.configure(llm="ollama:qwen2:7b")
    assert "is not on this machine" in caplog.text


def test_model_change_to_a_ready_object_and_size_override(
    fake_ollama: FakeOllama, fake_llm: FakeChatModel
) -> None:
    chat = named_chat(fake_ollama)
    chat.configure(llm=fake_llm)
    assert chat._llm is fake_llm
    assert chat.get_config()["llm"] == "<FakeChatModel object>"
    chat.configure(llm_size_class="large")
    assert chat.get_config()["llm_size_class"] == "large"
    chat.configure(llm_size_class=None)
    assert chat.get_config()["llm_size_class"] == "small"


def test_model_change_rechecks_the_context_budget(fake_ollama: FakeOllama) -> None:
    chat = named_chat(fake_ollama)
    with pytest.warns(UserWarning, match="num_ctx"):
        chat.configure(llm="ollama:qwen2:7b", num_ctx=1000)


# --- stale index ------------------------------------------------------------------


def test_stale_marking_and_warnings(filled: ChatboxRAG) -> None:
    ids = index_ids(filled)
    before = [(s.text, s.score) for s in filled.search("bananas", k=5)]
    change = filled.configure(chunk_size=300)
    assert change.needs_reindex and filled.needs_reindex

    message = (
        r"index was built with .*chunk_size=800.*, current setting is .*chunk_size=300.*, "
        r"run reindex\(\)"
    )
    with pytest.warns(UserWarning, match=message):
        found = filled.search("bananas", k=5)
    with pytest.warns(UserWarning, match=message):
        answer = filled.ask("bananas yellow")
    with pytest.warns(UserWarning, match=message):
        list(filled.stream("bananas yellow"))
    with pytest.warns(UserWarning, match=message):
        filled.preview_prompt("bananas")
    # They still work with the old index, which is unchanged.
    assert [(s.text, s.score) for s in found] == before
    assert answer.sources
    assert index_ids(filled) == ids


def test_stale_warning_once_per_call_site(filled: ChatboxRAG) -> None:
    filled.configure(chunk_size=300)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(3):
            filled.search("bananas")
        assert len(caught) == 1
        assert caught[0].filename == __file__
        filled.search("bananas")  # a different line: a different call site
        assert len(caught) == 2


def test_add_on_a_stale_index_raises(filled: ChatboxRAG, tmp_path: Path) -> None:
    other = tmp_path / "other.pdf"
    make_pdf([["rockets fly to the moon"]]).write(other)
    filled.configure(chunk_size=300)
    with pytest.raises(ConfigError, match=r"index is out of date.*Run reindex\(\)"):
        filled.add(other)
    assert filled.documents == ["topics.pdf"]


def test_setting_back_removes_the_stale_mark(filled: ChatboxRAG) -> None:
    filled.configure(chunk_size=300)
    assert filled.needs_reindex
    filled.configure(chunk_size=None)
    assert not filled.needs_reindex
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        filled.search("bananas")


def test_other_settings_do_not_make_the_index_stale(filled: ChatboxRAG, fake_llm: Any) -> None:
    filled.configure(top_k=2, min_score=0.1, seed=1, prompt_template="{context} {question}")
    filled.configure(llm=FakeChatModel(), temperature=0.3, num_ctx=8192, keep_alive=5)
    assert not filled.needs_reindex


def test_an_empty_index_is_never_stale(
    chat: ChatboxRAG, pdf: Path, fake_embeddings: FakeEmbeddings
) -> None:
    change = chat.configure(chunking="paragraph", embeddings=OtherEmbeddings())
    assert not change.needs_reindex
    chat.add(pdf)  # built the way it is now set
    assert chat._store.chunking_info()["name"] == "paragraph"  # type: ignore[index]
    assert not chat.needs_reindex
    assert fake_embeddings.documents == []  # the new embedder did the work
    chat.remove("topics.pdf")
    chat.configure(chunking="recursive")
    assert not chat.needs_reindex


def test_embedding_change_makes_the_index_stale_but_questions_keep_working(
    fake_ollama: FakeOllama, fake_llm: FakeChatModel, pdf: Path
) -> None:
    fake_ollama.models["mxbai-embed-large:latest"] = "335M"
    chat = ChatboxRAG(fake_llm, "ollama:nomic-embed-text")
    chat.add(pdf)
    change = chat.configure(embeddings="ollama:mxbai-embed-large")
    assert change.needs_reindex
    assert change.changed["embeddings"] == ("ollama:nomic-embed-text", "ollama:mxbai-embed-large")

    fake_ollama.embedded.clear()
    with pytest.warns(UserWarning, match="embeddings=ollama:nomic-embed-text.*mxbai-embed-large"):
        assert chat.search("bananas")
    # The question is embedded by the model that made the index, with its prefix.
    assert fake_ollama.embedded[-1]["model"] == "nomic-embed-text"
    assert fake_ollama.embedded[-1]["input"] == ["search_query: bananas"]
    with pytest.raises(ConfigError, match="out of date"):
        chat.add(pdf)

    chat.reindex()
    assert not chat.needs_reindex
    fake_ollama.embedded.clear()
    chat.search("bananas")
    assert fake_ollama.embedded[-1]["model"] == "mxbai-embed-large"
    assert fake_ollama.embedded[-1]["input"] == ["bananas"]  # no prefix for this model
    assert chat.get_config()["embeddings"] == "ollama:mxbai-embed-large"


def test_reindex_needs_the_new_embedding_model_to_be_installed(
    fake_ollama: FakeOllama, fake_llm: FakeChatModel, pdf: Path
) -> None:
    chat = ChatboxRAG(fake_llm, "ollama:nomic-embed-text")
    chat.add(pdf)
    chat.configure(embeddings="ollama:not-installed-model")  # only a warning here
    store = chat._store
    with pytest.raises(ModelNotInstalledError):
        chat.reindex()
    assert chat._store is store and chat.needs_reindex


# --- reindex ----------------------------------------------------------------------


def expected_chunks(path: Path, **settings: Any) -> Any:
    resolved = resolve(RAGConfig(**settings))
    chunker = make_chunker(resolved.chunking, resolved.chunk)
    return chunk_pdf(load_pdf(path), chunker)


def test_reindex_rebuilds_to_the_new_method_without_the_pdf(filled: ChatboxRAG, pdf: Path) -> None:
    old_texts = {s.text for s in filled.search("x", k=100)}
    pdf.unlink()  # the files are not needed
    summary = filled.reindex(chunking="paragraph", chunk_size=400)
    assert not filled.needs_reindex
    assert filled.get_config()["chunker"]["name"] == "paragraph"

    make_pdf([[BANANAS], [ROCKETS], [TRAINS]]).write(pdf)  # same document, for the expectation
    expected = expected_chunks(pdf, chunking="paragraph", chunk_size=400)
    assert index_ids(filled) == sorted(c.id for c in expected)
    assert {s.text for s in filled.search("x", k=100)} == {c.text for c in expected}
    assert {s.text for s in filled.search("x", k=100)} != old_texts
    assert [(d.file, d.n_pages, d.n_chunks, d.n_parents) for d in summary] == [
        ("topics.pdf", 3, len(expected), 0)
    ]
    assert filled.documents == ["topics.pdf"]


def test_reindex_with_the_same_settings_gives_identical_chunks(filled: ChatboxRAG) -> None:
    ids = index_ids(filled)
    results = [(s.file, s.page, s.text, s.score) for s in filled.search("bananas", k=10)]
    old_store = filled._store
    filled.reindex()
    assert filled._store is not old_store
    assert index_ids(filled) == ids
    assert [(s.file, s.page, s.text, s.score) for s in filled.search("bananas", k=10)] == results
    assert filled.ask("bananas yellow").sources  # the graph uses the new store


def test_reindex_to_parent_child_keeps_parents_and_pages(filled: ChatboxRAG) -> None:
    filled.reindex(chunking="parent_child", chunk_size=600, child_size=150)
    info = filled.document_info()[0]
    assert info.n_parents > 1 and info.n_chunks > info.n_parents and info.n_pages == 3
    assert filled._store.has_parents()
    filled.reindex(chunking="recursive")
    assert not filled._store.has_parents()


def test_reindex_on_an_empty_index(chat: ChatboxRAG) -> None:
    assert chat.reindex(chunk_size=300) == []
    assert chat.get_config()["chunk_size"] == 300


def test_reindex_with_a_bad_setting_changes_nothing(filled: ChatboxRAG) -> None:
    ids, store, config = index_ids(filled), filled._store, filled.get_config()
    with pytest.raises(ConfigError):
        filled.reindex(chunk_size=-1)
    assert filled._store is store and index_ids(filled) == ids and filled.get_config() == config


def test_reindex_failure_keeps_the_old_index(
    filled: ChatboxRAG, fake_embeddings: FakeEmbeddings, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids, store = index_ids(filled), filled._store
    before = [(s.text, s.score) for s in filled.search("bananas", k=10)]
    docs = filled.document_info()
    monkeypatch.setattr("chatboxrag.recommend.EMBED_BATCH_SIZE", 1)
    calls: list[int] = []
    real = fake_embeddings.embed_documents

    def fail_on_second(texts: list[str]) -> list[list[float]]:
        calls.append(1)
        if len(calls) == 2:
            raise ConnectionError("model went away")
        return real(texts)

    monkeypatch.setattr(fake_embeddings, "embed_documents", fail_on_second)
    with pytest.raises(ConnectionError):
        filled.reindex(chunk_size=300)
    assert len(calls) == 2
    assert filled._store is store and index_ids(filled) == ids
    assert [(s.text, s.score) for s in filled.search("bananas", k=10)] == before
    assert filled.document_info() == docs
    assert filled.get_config()["chunk_size"] == 300  # the setting stays: reindex() can be retried
    assert filled.needs_reindex

    monkeypatch.setattr(fake_embeddings, "embed_documents", real)
    filled.reindex()
    assert not filled.needs_reindex and index_ids(filled) != ids


def test_progress_callback_can_cancel_a_reindex(
    filled: ChatboxRAG, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids, store = index_ids(filled), filled._store
    monkeypatch.setattr("chatboxrag.recommend.EMBED_BATCH_SIZE", 2)

    class Cancel(Exception):
        pass

    def progress(done: int, total: int) -> None:
        if done >= 2:
            raise Cancel

    with pytest.raises(Cancel):
        filled.reindex(chunk_size=300, progress=progress)
    assert filled._store is store and index_ids(filled) == ids


def test_reindex_without_stored_pages_says_so(filled: ChatboxRAG) -> None:
    filled._store._pages.clear()
    with pytest.raises(ConfigError, match="no stored pages.*add the PDFs again"):
        filled.reindex()


def test_the_old_collection_is_freed_after_a_swap(filled: ChatboxRAG) -> None:
    old = filled._store
    name = old._collection.name
    filled.reindex()
    client = filled._store._client
    assert name not in [c if isinstance(c, str) else c.name for c in client.list_collections()]


def test_remove_deletes_the_stored_pages(filled: ChatboxRAG) -> None:
    assert filled._store.stored_documents()
    filled.remove("topics.pdf")
    assert filled._store.stored_documents() == []


# --- progress and batching --------------------------------------------------------


def test_progress_callback_counts(
    chat: ChatboxRAG, pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat.configure(chunk_size=300)
    monkeypatch.setattr("chatboxrag.recommend.EMBED_BATCH_SIZE", 2)
    seen: list[tuple[int, int]] = []
    chat.add(pdf, progress=lambda done, total: seen.append((done, total)))
    total = chat.document_info()[0].n_chunks
    assert total > 4
    assert seen[0] == (0, total) and seen[-1] == (total, total)
    assert [done for done, _ in seen] == sorted(done for done, _ in seen)
    assert all(t == total for _, t in seen)
    assert len(seen) == 1 + -(-total // 2)

    seen.clear()
    chat.reindex(chunk_size=250, progress=lambda done, total: seen.append((done, total)))
    assert seen[-1][0] == seen[-1][1] == chat.document_info()[0].n_chunks


def test_progress_true_writes_to_stderr(
    chat: ChatboxRAG, pdf: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    chat.add(pdf, progress=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "embedding" in captured.err and "chunks (100%)" in captured.err
    assert "Bananas" not in captured.err


def test_progress_must_be_a_bool_or_a_function(chat: ChatboxRAG, pdf: Path) -> None:
    with pytest.raises(ConfigError, match="progress must be True, False, None or a function"):
        chat.add(pdf, progress="yes")  # type: ignore[arg-type]
    assert chat.documents == []


@pytest.mark.parametrize("size", [1, 7, 10_000])
def test_batching_gives_the_same_chunks_ids_and_vectors(
    size: int,
    pdf: Path,
    fake_llm: FakeChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("chatboxrag.recommend.EMBED_BATCH_SIZE", size)
    embeddings = FakeEmbeddings()
    calls: list[int] = []
    real = embeddings.embed_documents
    monkeypatch.setattr(
        embeddings, "embed_documents", lambda texts: (calls.append(len(texts)), real(texts))[1]
    )
    chat = ChatboxRAG(fake_llm, embeddings, RAGConfig(chunk_size=300))
    chat.add(pdf)

    expected = expected_chunks(pdf, chunk_size=300)
    assert index_ids(chat) == sorted(c.id for c in expected)
    assert embeddings.documents == [c.embed_text for c in expected]  # same order
    stored = chat._store._collection.get(include=["embeddings", "documents"])
    by_id = {
        i: (d, list(e))
        for i, d, e in zip(stored["ids"], stored["documents"], stored["embeddings"], strict=True)
    }
    for chunk in expected:
        text, vector = by_id[chunk.id]
        assert text == chunk.text
        assert vector == pytest.approx(real([chunk.embed_text])[0])
    assert calls == [min(size, len(expected) - i) for i in range(0, len(expected), size)]
