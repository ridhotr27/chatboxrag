"""Slice 8: the rule-based recommendation and its one table of numbers."""

import inspect
import runpy
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import chatboxrag.chunking as chunking
import chatboxrag.config as config
import chatboxrag.recommend as rec
from chatboxrag import ChatboxRAG, RAGConfig, Recommendation
from chatboxrag.errors import OllamaUnreachableError
from chatboxrag.hardware import Hardware
from chatboxrag.models import gpu_share, known_size, model_context
from chatboxrag.recommend import (
    ColumnStats,
    ModelSize,
    TableStats,
    history_advice,
    is_coded,
    is_cryptic,
    model_advice,
    num_ctx_hint,
    outdated_by,
    page_language,
    ram_rule,
    recommend_settings,
    routing_advice,
    settings_to_apply,
    tables_advice,
)
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]
GB = 1_000_000_000
SEVEN = ModelSize("7.6B", 7.6, "medium")


def advise(**changes: Any) -> Recommendation:
    args: dict[str, Any] = {
        "query_style": "factual",
        "size_class": "medium",
        "num_ctx": 6144,
        "max_tokens": 256,
        "embedding_max_tokens": 2048,
    }
    args.update(changes)
    return recommend_settings(**args)


def test_worked_example_matches_the_defaults() -> None:
    """The default setup: a 7B model, num_ctx 6144, nomic-embed-text, factual, English."""
    result = advise()
    assert result.settings == {"chunk_size": 800, "top_k": 12, "chunk_overlap": 80}
    assert (rec.CHUNK_SIZE, rec.TOP_K, rec.MAX_DEFAULT_OVERLAP) == (800, 12, 80)
    assert "top_k 12: budget // chunk, kept between 2 and 12" in result.reasons
    assert advise(num_ctx=4096).settings["top_k"] == 12


def test_smaller_models_get_fewer_chunks() -> None:
    # budget // 200 tokens: tiny 1200 -> 6, small 2000 -> 10, large 4000 -> 20, kept at 12
    got = {size: advise(size_class=size).settings["top_k"] for size in ("tiny", "small", "large")}
    assert got == {"tiny": 6, "small": 10, "large": 12}
    assert advise(num_ctx=800).settings["top_k"] == 2  # 394 tokens left: at least 2 chunks


def test_analytical_questions_get_bigger_chunks() -> None:
    result = advise(query_style="analytical", size_class="medium")
    assert result.settings == {"chunk_size": 3200, "top_k": 3, "chunk_overlap": 320}


def test_embedding_limit_caps_the_chunk() -> None:
    result = advise(
        query_style="analytical", size_class="large", num_ctx=16384, embedding_max_tokens=512
    )
    assert result.settings["chunk_size"] == 1636  # 409 tokens * 4 characters
    assert any("embedding model reads only 512 tokens" in w for w in result.warnings)


def test_tiny_model_gets_the_demo_quality_message() -> None:
    result = advise(size_class="tiny", parameter_size="0.5B")
    text = " ".join(result.warnings)
    assert "demo quality" in text and "0.5B" in text and "7B" in text
    assert not any("demo quality" in w for w in advise(size_class="small").warnings)
    assert not any("demo quality" in w for w in advise(size_class="medium").warnings)


def test_smaller_models_get_smaller_budgets() -> None:
    tiny = advise(size_class="tiny", query_style="analytical")
    large = advise(size_class="large", query_style="analytical", num_ctx=16384)
    assert tiny.settings["chunk_size"] < large.settings["chunk_size"]


def test_parent_child_gets_a_parent_and_a_derived_child() -> None:
    result = advise(method="parent_child")
    assert result.settings == {
        "chunk_size": 800,
        "top_k": 4,
        "child_size": 300,
        "child_overlap": 30,
    }
    assert "chunk_overlap" not in result.settings


def test_non_english_and_scanned_pages_warn() -> None:
    result = advise(language="id", scanned_ratio=0.5)
    text = " ".join(result.warnings)
    assert "50% of the pages" in text and "bge-m3" not in text  # that is embedding advice
    assert result.settings["chunk_size"] == 600  # 3 characters per token


def test_min_score_is_not_recommended_yet() -> None:
    result = advise()
    assert "min_score" not in result.settings
    assert any("min_score is not recommended yet" in w for w in result.warnings)


def test_explain_returns_text_and_never_prints(capsys: pytest.CaptureFixture[str]) -> None:
    text = advise().explain()
    assert "rule-based, unverified" in text and "chunk_size = 800" in text
    assert "configure(**recommendation.settings)" in text
    assert capsys.readouterr().out == ""


def test_page_language() -> None:
    english = "The quick brown fox jumps over the lazy dog and the cat is on the mat. " * 10
    indonesian = "Kucing itu duduk di atas tikar dan anjing berlari ke arah pantai yang luas. " * 10
    assert page_language(english) == "en"
    assert page_language(indonesian) == "id"
    assert (
        page_language("El gato duerme en la casa y el perro corre por la playa. " * 10) == "other"
    )
    assert page_language("the " * 49) is None  # too few words to judge
    assert page_language("the " * 50) == "en"


def test_one_table_of_numbers() -> None:
    """The fallbacks used by chunking and config are the table's values."""
    assert chunking.CHUNK_SIZE is rec.CHUNK_SIZE or chunking.CHUNK_SIZE == rec.CHUNK_SIZE
    assert config.TOP_K == rec.TOP_K and config.NUM_CTX == rec.NUM_CTX
    assert chunking.CHILD_SIZE == rec.CHILD_SIZE == 300
    assert rec.METHOD_DEFAULTS["parent_child"] == {"chunk_size": 800, "top_k": 4}
    source = inspect.getsource(rec.recommend_settings)
    assert "200" not in source and "0.8" not in source  # the numbers live in the table


def test_chat_recommend_uses_the_model_and_the_documents(
    fake_ollama: FakeOllama, tmp_path: Any
) -> None:
    chat = ChatboxRAG("ollama:qwen2:0.5b", "ollama:nomic-embed-text")
    result = chat.recommend()
    assert isinstance(result, Recommendation)
    assert any("demo quality" in w for w in result.warnings)  # qwen2:0.5b is tiny
    assert result.settings["chunk_size"] == 800
    chat.configure(**result.settings)  # advice is applied by the user
    assert chat.get_config()["top_k"] == 6  # a tiny model: 1200 // 200
    assert chat.recommend("analytical").settings["chunk_size"] > 800


def test_chat_recommend_for_parent_child_and_objects(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking="parent_child"))
    assert chat.recommend().settings["child_size"] == 300
    with pytest.raises(Exception, match="query_style"):
        chat.recommend("chatty")  # type: ignore[arg-type]


# --- model size -------------------------------------------------------------------------------


def fit(size: ModelSize = SEVEN, **facts: Any) -> str:
    return model_advice("ollama:m", size, **{"ram_bytes": 16 * GB, "cpu_count": 8, **facts})


@pytest.mark.parametrize(
    ("gigabytes", "advised"),
    [
        *((0.5, "up to about 1.5B"), (7.9, "up to about 1.5B"), (8, "about 3B")),
        *((15.9, "about 3B"), (16, "7 to 8B"), (31.9, "7 to 8B")),
        *((32, "up to about 14B"), (128, "up to about 14B")),
    ],
)
def test_the_ram_table_at_each_boundary(gigabytes: float, advised: str) -> None:
    ram = int(gigabytes * GB)
    assert ram_rule(ram).advised == advised
    text = fit(ram_bytes=ram)
    assert f"advised for this RAM: {advised}" in text
    assert f"{gigabytes:g} GB RAM" in text  # 7.9 is not shown as 8, which has another rule


@pytest.mark.parametrize(("gib", "from_gb"), [(7.7, 8), (15.8, 16), (31.2, 32)])
def test_a_computer_reports_a_little_less_than_it_has(gib: float, from_gb: int) -> None:
    assert ram_rule(int(gib * 2**30)).from_gb == from_gb


def test_model_that_fits_and_model_that_does_not() -> None:
    assert fit() == (
        "ollama:m should fit: 16 GB RAM, 8 CPU cores, model 7.6B; advised for this RAM: 7 to 8B "
        "(rule-based, unverified; GPU use unknown)"
    )
    assert fit(ram_bytes=8 * GB, gpu=0.0) == (
        "ollama:m may be slow or not fit; try ollama:qwen2.5:3b: 8 GB RAM, 8 CPU cores, model "
        "7.6B; advised for this RAM: about 3B (rule-based, unverified; GPU not detected)"
    )
    assert "should fit" in fit(ModelSize("3.8B", 3.8, "small"), ram_bytes=8 * GB)
    assert "should fit" in fit(ModelSize("14.8B", 14.8, "large"), ram_bytes=32 * GB)
    assert "try ollama:qwen2.5:14b" in fit(ModelSize("70.6B", 70.6, "large"), ram_bytes=64 * GB)
    assert "try" not in fit(ModelSize("size class small", None, "small"), ram_bytes=8 * GB)


def test_a_model_on_the_gpu_gets_no_smaller_model() -> None:
    text = fit(ram_bytes=8 * GB, gpu=1.0)
    assert text == (
        "ollama:m is running on the GPU (100% of it), so no smaller model is advised: 8 GB RAM, "
        "model 7.6B (rule-based, unverified; running on the GPU)"
    )
    partly = fit(ram_bytes=8 * GB, gpu=0.45)
    assert "try ollama:qwen2.5:3b" in partly and "45% on the GPU" in partly


def test_no_size_advice_without_the_facts() -> None:
    for text, why in (
        (fit(ram_bytes=None), "could not be read, so there is no size advice: model 7.6B"),
        (fit(ModelSize()), "size of the chat model is not known"),
        (fit(local=False), "Ollama runs on another computer"),
    ):
        assert why in text and "rule-based, unverified" in text
        assert "should fit" not in text and "try" not in text
    assert "GB RAM" not in fit(local=False)  # this computer does not matter then
    assert "GB RAM" not in fit(local=False, gpu=1.0)


def test_known_size_prefers_the_count() -> None:
    size = known_size("m:7b", "500M", "large")
    assert size == ModelSize("500M", 0.5, "tiny")
    assert known_size("m:7b", None, "large") == ModelSize("size class large", None, "large")
    assert known_size("m:7b", None, None) == ModelSize("7B (from its name)", 7.0, "medium")
    assert known_size("m", None, None) == known_size(None, None, None) == ModelSize()


def test_gpu_share(fake_ollama: FakeOllama) -> None:
    def share(model: str = "qwen2.5:7b") -> float | None:
        return gpu_share("http://127.0.0.1:11434", model)

    assert share() is None  # not loaded
    fake_ollama.loaded = {"qwen2.5:7b": (200, 90), "other:latest": (100, 100)}
    assert share() == 0.45 and share("other") == 1.0
    fake_ollama.loaded = {"qwen2.5:7b": (200, None)}
    assert share() is None  # not reported
    fake_ollama.loaded = {"qwen2.5:7b": (0, 0)}
    assert share() is None
    fake_ollama.down = True
    assert share() is None and model_context("http://127.0.0.1:11434", "qwen2.5:7b") is None


def test_num_ctx_hint(fake_ollama: FakeOllama) -> None:
    assert num_ctx_hint(4096, None) is None and num_ctx_hint(4096, 8192) is None
    assert "supports 32768" in str(num_ctx_hint(4096, 32768))
    fake_ollama.context_length = 32768
    result = ChatboxRAG().recommend(apply=True)
    assert any("num_ctx=12288" in r and "slower" in r for r in result.reasons)
    assert "num_ctx" not in result.settings
    chosen = ChatboxRAG(config=RAGConfig(num_ctx=4096)).recommend()  # the user's own choice
    assert not any("supports" in r for r in chosen.reasons)


def test_chat_model_advice(fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    chat = ChatboxRAG()
    fake_ollama.calls.clear()
    assert "GPU use unknown" in chat.recommend().model_advice
    assert set(fake_ollama.calls) <= {"list", "show", "ps", "close"}  # nothing loads a model
    fake_ollama.loaded = {"qwen2.5:7b": (100, 100)}
    monkeypatch.setattr("chatboxrag.chat.read_hardware", lambda: Hardware(4 * GB, 2, "test"))
    assert "running on the GPU" in chat.recommend().model_advice
    fake_ollama.loaded = {}
    assert "try ollama:qwen2.5:1.5b" in chat.recommend().model_advice
    remote = ChatboxRAG(base_url="http://192.168.1.5:11434")
    assert "another computer" in remote.recommend().model_advice


def test_recommend_works_without_ollama(fake_ollama: FakeOllama) -> None:
    fake_ollama.down = True
    chat = ChatboxRAG()
    fake_ollama.calls.clear()
    result = chat.recommend()
    assert "7B (from its name)" in result.model_advice and "GPU use unknown" in result.model_advice
    assert result.settings["chunk_size"] == 800
    assert set(fake_ollama.calls) == {"list", "close"}  # one try, then no more waiting
    with pytest.raises(OllamaUnreachableError):
        chat.ask("still down?")


# --- history ----------------------------------------------------------------------------------


def turns(**changes: Any) -> tuple[list[str], int | None]:
    args = {"wanted": 3, "num_ctx": 4096, "max_tokens": 256, "top_k": 4, "chunk_size": 800}
    return history_advice(**{**args, **changes})


def test_history_budget() -> None:
    assert turns() == (
        [
            "history_turns 3 fits: about 423 tokens per turn (assumed), 2623 tokens free = "
            "num_ctx 4096 - 150 prompt - 256 answer - 1067 for 4 chunks"
        ],
        3,
    )
    lines, advised = turns(top_k=3, chunk_size=3200)
    assert advised == 1 and lines[0].startswith("history_turns 3 does not fit; use 1: about 423")
    lines, advised = turns(top_k=3, chunk_size=3200, stored=[("q" * 100, "a" * 200)] * 2)
    assert advised == 3 and "about 100 tokens per turn (average of 2 stored turns)" in lines[0]
    assert "(average of 1 stored turn)" in turns(stored=[("q", "a")])[0][0]
    for chunk_size in (3600, 9000):  # little room, and less than none
        lines, advised = turns(top_k=3, chunk_size=chunk_size)
        assert advised is None and "no earlier turn fits" in lines[0]
    assert turns(wanted=0, tiny=True) == ([], 0)


def test_tiny_model_and_rewriting() -> None:
    size = ModelSize("494.03M", 0.494, "tiny")
    text = turns(tiny=True, size=size)[0][1]
    assert "a tiny model (494.03M)" in text and "rewrite_followups=False" in text
    assert len(turns(tiny=True, rewrite=False)[0]) == len(turns()[0]) == 1
    assert all(x.startswith("when history is on: ") for x in turns(history_on=False, tiny=True)[0])


@pytest.mark.filterwarnings("ignore:top_k \\(12\\) x chunk_size")  # 12 chunks + 3 turns > 4096
def test_chat_history_advice() -> None:
    def chat(**config: Any) -> ChatboxRAG:
        return ChatboxRAG(config=RAGConfig(**config))

    assert chat().recommend().history_advice == []
    assert "when history is on" in chat(history_turns=2).recommend().history_advice[0]
    rag = chat(history=True, num_ctx=4096)
    result = rag.recommend("analytical")
    assert result.settings["history_turns"] == 1 and "(assumed)" in result.history_advice[0]
    assert "history_turns" not in chat(history=True).recommend().settings  # 3 fits and is in use
    rag._history.add_session("a" * 32)
    rag._history.add_turn(
        "a" * 32,
        "zebra?",
        "a secret zebra",
        asked_at=datetime.now(UTC),
        sources=[],
        llm="x",
        route=None,
        sql=None,
    )
    result = rag.recommend("analytical")
    assert "average of 1 stored turn" in result.history_advice[0]
    assert "zebra" not in result.explain()


# --- tables and routing -----------------------------------------------------------------------


def test_coded_columns() -> None:
    assert is_coded(ColumnStats("status", True, 3), 100)
    assert is_coded(ColumnStats("type", True, 3), 100)
    assert is_coded(ColumnStats("region", False, 10, 3), 100)
    for column in (
        ColumnStats("status", True, 11),  # too many values
        ColumnStats("status", True, 0),  # only empty cells
        ColumnStats("price", False, None),  # a type that cannot hold codes
        ColumnStats("city", False, 4, 7),  # words, not codes
        ColumnStats("Year", True, 5),
    ):
        assert not is_coded(column, 100)
    assert not is_coded(ColumnStats("status", True, 3), 3)  # every row has its own value


def test_cryptic_names() -> None:
    for name in ("disc_pct", "amt", "QTY", "st", "cust_cd", "order_dt", "trx"):
        assert is_cryptic(name), name
    for name in ("id", "City", "date", "type", "amount", "order_id", "length", "status", "2024"):
        assert not is_cryptic(name), name
    assert not is_cryptic("\u57ce\u5e02")


def test_tables_advice_text() -> None:
    columns = [ColumnStats("status", True, 3), ColumnStats("disc_pct"), ColumnStats("amt")]
    table = TableStats("sales", 50, columns)
    assert tables_advice(SEVEN, [table]) == [
        "table sales: status looks like a code (whole numbers or text of at most 3 characters, "
        "10 or fewer different values): say what each code means with "
        "describe_table('sales', columns={...})",
        "table sales: the names disc_pct, amt are hard to understand: describe them in the same "
        "way",
    ]
    only = TableStats("t", 50, [ColumnStats("amt")])
    assert tables_advice(SEVEN, [only])[0].endswith("with describe_table('t', columns={...})")
    many = TableStats("t", 50, [ColumnStats(f"x{n}", True, 2) for n in range(8)])
    assert "x4 and 3 more look like codes" in tables_advice(SEVEN, [many])[0]
    assert "this one has 1.5B" in tables_advice(ModelSize("1.5B", 1.5, "tiny"), [])[0]
    assert "this one has 2.6B" in tables_advice(ModelSize("2.6B", 2.6, "small"), [])[0]
    assert "not known" in tables_advice(ModelSize(), [])[0]
    assert tables_advice(ModelSize("3.1B", 3.1, "small"), []) == []


def test_routing_advice_text() -> None:
    def text(on: bool, count: str | None, override: Any = None) -> str:
        return routing_advice(judge_on=on, parameter_size=count, override=override, minimum=1.0)[0]

    assert "chat model chooses" in text(True, "7.6B") and "7.6B, more than 1B" in text(True, "7.6B")
    assert "llm_size_class is 'small'" in text(True, None, "small")
    off = text(False, "494.03M")
    assert "guess: the model has 494.03M" in off and "set llm_size_class" in off
    assert "size of the model is not known" in text(False, None)


@pytest.fixture
def sales(tmp_path: Path) -> Path:
    for module in ("duckdb", "openpyxl", "defusedxml"):
        pytest.importorskip(module)
    rows = [
        f"{n % 3 + 1},{'Medan' if n % 2 else 'Bandung'},{n * 1.5},{2020 + n % 4},"
        f"{'zqb' if n % 2 else 'zqa'},{n % 2}"
        for n in range(40)
    ]
    path = tmp_path / "sales.csv"
    path.write_text("\n".join(["status,city,amount,year,region,kind", *rows]), encoding="utf-8")
    return path


def test_chat_tables_advice(fake_ollama: FakeOllama, sales: Path, tmp_path: Path) -> None:
    with ChatboxRAG() as chat:
        assert chat.recommend().tables_advice == []
        chat.add_table(sales, columns={"kind": "0 is retail, 1 is wholesale"})
        result = chat.recommend()
        assert len(result.tables_advice) == 1
        assert result.tables_advice[0].startswith("table sales: status, region look like codes")
        assert result.routing_advice == []  # no documents
        chat.describe_table("sales", columns={"status": "1 open, 2 paid, 3 sent"})
        assert chat.recommend().tables_advice[0].startswith("table sales: region looks like a code")
        text = result.explain()
        for hidden in ("Bandung", "zqa", "retail", str(tmp_path), "2021"):
            assert hidden not in text

        make_pdf([["The office opens at nine."]]).write(tmp_path / "office.pdf")
        chat.add(tmp_path / "office.pdf")
        chat.add_prompt("Answer like a pirate.")
        result = chat.recommend()
        assert "chat model chooses" in result.routing_advice[0]
        text = result.explain()
        titles = [x for x in text.splitlines() if x and not x.startswith(" ")]
        sections = ["Settings", "Documents", "Model", "Embedding", "Tables", "Routing", "Warnings"]
        assert titles[1:-1] == sections
        assert "pirate" not in text and "nine" not in text

        chat.configure(llm="ollama:qwen2:0.5b")
        result = chat.recommend()
        assert "used as a guess" in result.routing_advice[0]
        assert "this one has 494.03M" in result.tables_advice[0]
        chat.configure(llm_size_class="small")
        assert "llm_size_class is 'small'" in chat.recommend().routing_advice[0]


def test_column_stats_time_limit_and_unreadable(
    sales: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ChatboxRAG() as chat:
        chat.add_table(sales)
        tables, seen, total = chat._tables.column_stats()
        assert (seen, total) == (5, 5)
        stats = {c.name: c for c in tables[0].columns}
        assert stats["status"] == ColumnStats("status", True, 3)
        assert stats["region"] == ColumnStats("region", False, 2, 3)
        assert stats["amount"].distinct is None
        assert chat._tables.column_stats(seconds=0)[1:] == (0, 5)
        real = chat._tables.column_stats
        monkeypatch.setattr(chat._tables, "column_stats", lambda: real(seconds=0))
        assert any("only 0 of 5 table columns" in w for w in chat.recommend().warnings)

        def fail() -> Any:
            raise rec.ConfigError("no")

        monkeypatch.setattr(chat._tables, "column_stats", fail)
        assert any("could not be read" in w for w in chat.recommend().warnings)


# --- applying ---------------------------------------------------------------------------------

ADVICE = {"chunk_size": 800, "top_k": 4, "chunk_overlap": 80}
IN_USE = {"chunk_size": 500, "top_k": 2, "chunk_overlap": 50, "min_chunk_chars": 200}


def test_what_may_be_applied() -> None:
    assert settings_to_apply(ADVICE, IN_USE, set()) == (ADVICE, [])
    wanted, skipped = settings_to_apply(ADVICE, IN_USE, {"chunk_size"})
    assert wanted == {"top_k": 4}
    assert skipped == [
        "chunk_size = 500 (set by you; recommended 800)",
        "chunk_overlap = 50 (goes with your chunk_size; recommended 80)",
    ]
    for name, value in (("chunk_overlap", 900), ("min_chunk_chars", 801)):
        wanted, skipped = settings_to_apply(ADVICE, {**IN_USE, name: value}, {name})
        assert wanted == {"top_k": 4}
        assert f"your {name} does not fit" in " ".join(skipped)
    child = {"chunk_size": 800, "child_size": 300, "child_overlap": 30}
    used = {"chunk_size": 900, "child_size": 200, "child_overlap": 20}
    assert settings_to_apply(child, used, {"child_size"})[0] == {"chunk_size": 800}
    assert settings_to_apply(child, {**used, "child_size": 850}, {"child_size"})[0] == {}
    big = settings_to_apply(child, {**used, "child_overlap": 300}, {"child_overlap"})
    assert big[0] == {"chunk_size": 800}
    assert settings_to_apply(ADVICE, IN_USE, set(), ["chunk_size", "chunk_overlap"])[0] == {
        "top_k": 4
    }


def test_outdated_by() -> None:
    assert outdated_by({"chunk_size"}, {"chunk_size", "chunk_overlap"}) == ["chunk_overlap"]
    assert outdated_by({"chunk_size", "chunk_overlap"}, {"chunk_overlap"}) == []
    applied = {"chunk_size", "top_k", "chunk_overlap", "history_turns"}
    assert set(outdated_by({"chunking"}, applied, new_method=True)) == applied - {"history_turns"}
    assert outdated_by({"chunking", "top_k"}, {"top_k"}, new_method=True) == []
    assert outdated_by({"chunk_size"}, set()) == outdated_by({"top_k"}, {"chunk_overlap"}) == []


def make(**config: Any) -> ChatboxRAG:
    return ChatboxRAG(config=RAGConfig(**config))


def test_apply_changes_only_what_the_user_did_not_set(
    fake_ollama: FakeOllama, tmp_path: Path
) -> None:
    chat = make(top_k=4)
    make_pdf([["The office opens at nine."]]).write(tmp_path / "office.pdf")
    chat.add(tmp_path / "office.pdf")
    before, embedded = chat.get_config(), len(fake_ollama.embedded)
    chat.recommend("analytical")
    assert chat.get_config() == before  # advice only

    result = chat.recommend("analytical", apply=True)
    assert result.applied is not None
    assert result.applied.changed["chunk_size"] == (800, 3200)
    assert result.skipped == ["top_k = 4 (set by you; recommended 3)"]
    after = chat.get_config()
    assert (after["chunk_size"], after["chunk_overlap"], after["top_k"]) == (3200, 320, 4)
    assert (after["llm"], after["embeddings"]) == (before["llm"], before["embeddings"])
    assert chat.needs_reindex and result.applied.needs_reindex
    assert len(fake_ollama.embedded) == embedded
    text = result.explain()
    assert "chunk_size: 800 -> 3200" in text and "run reindex()" in text
    assert "Left alone\n  - top_k = 4 (set by you" in text and "Apply with" not in text


def test_apply_with_nothing_to_change() -> None:
    chat = make()
    result = chat.recommend(apply=True)
    assert result.applied is not None
    assert (result.applied.changed, result.applied.needs_reindex) == ({}, False)
    assert result.skipped == [] and "Applied: nothing to change" in result.explain()
    assert chat._config.chunk_size is None  # still automatic


@pytest.mark.filterwarnings("ignore:top_k \\(12\\) x chunk_size")  # 12 chunks + 3 turns > 4096
def test_apply_again_and_the_user_takes_over() -> None:
    chat = make(history=True, num_ctx=4096)
    chat.recommend("analytical", apply=True)
    config = chat.get_config()
    assert (config["chunk_size"], config["top_k"], config["history_turns"]) == (3200, 3, 1)
    result = chat.recommend("factual", apply=True)  # may replace what it applied
    assert result.skipped == []
    config = chat.get_config()
    assert (config["chunk_size"], config["top_k"], config["history_turns"]) == (800, 12, 1)

    chat.recommend("analytical", apply=True)
    chat.configure(chunk_size=300)  # the applied overlap of 320 must not get in the way
    assert chat.get_config()["chunk_overlap"] == 30
    result = chat.recommend("analytical", apply=True)
    assert chat.get_config()["chunk_size"] == 300
    assert result.skipped[0] == "chunk_size = 300 (set by you; recommended 3200)"


def test_apply_with_a_chunker_object() -> None:
    chunker = chunking.RecursiveChunker.from_settings(chunking.ChunkSettings(chunk_size=500))
    chat = make(chunking=chunker)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = chat.recommend("analytical", apply=True)
    assert chat.get_config()["top_k"] == 3
    assert "not used by this chunking method" in result.skipped[0]
