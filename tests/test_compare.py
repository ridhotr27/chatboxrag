"""Step 2 of the evaluation: models in RAGConfig, and compare()."""

import runpy
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import (
    ChatboxRAG,
    CompareReport,
    ConfigError,
    EvalReport,
    ModelNotInstalledError,
    RAGConfig,
)
from chatboxrag.evaluate import best_config, check_configs, config_label, unique_labels
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]

BANANAS = "Bananas are yellow and sweet. They grow in warm places near the sea."
DATASET = "The dataset holds 903,019 references collected by the team over ten years."
ROCKETS = "Rockets fly to the moon. The launch was in July from a site near the sea."

QUESTIONS: list[dict[str, Any]] = [
    {"question": "What colour are bananas?", "answer": "yellow"},
    {"question": "How many references does the dataset hold?", "answer": "903,019 references"},
    {"question": "When was the rocket launch?", "answer": "July"},
    {"question": "Who is the CEO of Nvidia?", "answer": None},
]


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "topics.pdf"
    make_pdf([[BANANAS], [DATASET], [ROCKETS]]).write(path)
    return path


@pytest.fixture
def chat(pdf: Path) -> ChatboxRAG:
    chat = ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(top_k=1))
    chat.add(pdf)
    return chat


# --- models in RAGConfig ---------------------------------------------------


def test_rag_config_takes_model_names() -> None:
    config = RAGConfig(llm="ollama:qwen2.5:7b", embeddings="ollama:bge-m3")
    assert (config.llm, config.embeddings) == ("ollama:qwen2.5:7b", "ollama:bge-m3")


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"embeddings": FakeEmbeddings()}, "must be a model name.*ChatboxRAG\\(embeddings=...\\)"),
        ({"llm": "qwen2:0.5b"}, "invalid model name"),
        ({"llm": "ollama:gpt-oss:20b-cloud"}, "cloud model"),
        ({"embeddings": "openai:text-embedding-3"}, "supported providers: ollama"),
    ],
)
def test_rag_config_rejects_bad_models(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        RAGConfig(**values)


def test_models_from_rag_config_are_used(fake_ollama: FakeOllama) -> None:
    fake_ollama.models["bge-m3:latest"] = "567M"
    chat = ChatboxRAG(config=RAGConfig(embeddings="ollama:bge-m3", top_k=3))
    assert chat.get_config()["embeddings"] == "ollama:bge-m3"
    assert chat.get_config()["llm"] == "ollama:qwen2.5:7b"  # the default
    assert chat.get_config()["top_k"] == 3


def test_a_model_given_twice(fake_ollama: FakeOllama) -> None:
    same = ChatboxRAG("ollama:qwen2:0.5b", config=RAGConfig(llm="ollama:qwen2:0.5b"))
    assert same.get_config()["llm"] == "ollama:qwen2:0.5b"
    with pytest.raises(ConfigError, match="llm is given twice"):
        ChatboxRAG("ollama:qwen2.5:7b", config=RAGConfig(llm="ollama:qwen2:0.5b"))
    with pytest.raises(ConfigError, match="embeddings is given twice.*FakeEmbeddings object"):
        ChatboxRAG(embeddings=FakeEmbeddings(), config=RAGConfig(embeddings="ollama:bge-m3"))


def test_models_are_not_saved_in_the_config(fake_ollama: FakeOllama, tmp_path: Path) -> None:
    fake_ollama.models["bge-m3:latest"] = "567M"
    chat = ChatboxRAG(config=RAGConfig(embeddings="ollama:bge-m3", top_k=3))
    chat.save(tmp_path / "saved")
    loaded = ChatboxRAG.load(tmp_path / "saved")
    assert loaded.get_config()["embeddings"] == "ollama:bge-m3"  # from the saved models
    assert loaded.get_config()["top_k"] == 3


# --- helpers ---------------------------------------------------------------


def test_config_labels() -> None:
    assert config_label(RAGConfig()) == "current settings"
    assert config_label(RAGConfig(top_k=8)) == "top_k 8"
    assert (
        config_label(RAGConfig(top_k=8, chunking="parent_child", embeddings="ollama:bge-m3"))
        == "bge-m3, parent_child, top_k 8"
    )
    assert config_label(RAGConfig(llm="ollama:qwen2.5:7b")) == "llm qwen2.5:7b"
    assert unique_labels(["top_k 8", "a", "top_k 8"]) == ["top_k 8", "a", "top_k 8 (2)"]


@pytest.mark.parametrize(
    "configs",
    [[], RAGConfig(), "RAGConfig()", [RAGConfig(), {"top_k": 8}]],
    ids=["empty", "one-config", "text", "a-dict"],
)
def test_check_configs(configs: object) -> None:
    with pytest.raises(ConfigError, match="RAGConfig"):
        check_configs(configs)


def report(correct: int, index_seconds: float | None = 1.0) -> EvalReport:
    from chatboxrag import EvalResult

    results = [EvalResult("q", "a", None, None, n < correct, [], 0.0) for n in range(4)]
    return EvalReport(results, {}, 0.0, 0.0, index_seconds, 3)


def test_best_config() -> None:
    assert best_config([report(1), report(3), report(2)]) == 1
    assert best_config([report(2, 5.0), report(2, 1.0)]) == 1  # same score: faster index
    assert best_config([report(2), report(2)]) == 0  # then the first
    assert best_config([]) is None


# --- compare ---------------------------------------------------------------


def test_compare_scores_every_config(chat: ChatboxRAG) -> None:
    before = (chat.document_info(), chat.get_config(), chat.needs_reindex)
    result = chat.compare(
        QUESTIONS, configs=[RAGConfig(), RAGConfig(top_k=3), RAGConfig(chunk_size=100)]
    )

    assert isinstance(result, CompareReport)
    assert result.labels == ["current settings", "top_k 3", "chunk_size 100"]
    assert [r.settings["top_k"] for r in result.reports] == [1, 3, 1]
    assert [r.settings["chunk_size"] for r in result.reports] == [800, 800, 100]
    assert result.shared_with == [None, 0, None]  # top_k does not need its own index
    assert result.reports[0].index_seconds == result.reports[1].index_seconds
    assert all(r.index_pages == 3 for r in result.reports)
    assert all(r.n_answerable == 3 for r in result.reports)
    assert [len(r.results[0].sources) for r in result.reports] == [1, 3, 1]
    assert result.settings == [{}, {"top_k": 3}, {"chunk_size": 100}]
    # the user's own index and settings are not touched
    assert (chat.document_info(), chat.get_config(), chat.needs_reindex) == before


def test_best_can_be_applied(chat: ChatboxRAG) -> None:
    result = chat.compare(QUESTIONS, configs=[RAGConfig(chunk_size=50, chunk_overlap=0)])
    assert result.best_index == 0
    assert result.best == {"chunk_size": 50, "chunk_overlap": 0}
    chat.reindex(**result.best)
    assert chat.get_config()["chunk_size"] == 50


def test_compare_with_other_embedding_models(fake_ollama: FakeOllama, pdf: Path) -> None:
    fake_ollama.models["bge-m3:latest"] = "567M"
    chat = ChatboxRAG(config=RAGConfig(top_k=1))
    chat.add(pdf)
    fake_ollama.embedded.clear()

    result = chat.compare(
        QUESTIONS,
        configs=[RAGConfig(), RAGConfig(embeddings="ollama:bge-m3"), RAGConfig(top_k=2)],
    )
    assert result.labels[1] == "bge-m3"
    assert result.reports[1].settings["embeddings"] == "ollama:bge-m3"
    assert result.shared_with == [None, None, 0]
    assert {request["model"] for request in fake_ollama.embedded} == {
        "nomic-embed-text",
        "bge-m3",
    }
    assert chat.get_config()["embeddings"] == "ollama:nomic-embed-text"  # unchanged


def test_missing_models_are_found_before_any_work(fake_ollama: FakeOllama, pdf: Path) -> None:
    chat = ChatboxRAG()
    chat.add(pdf)
    calls: list[tuple[int, int]] = []
    with pytest.raises(ModelNotInstalledError, match="bge-m3"):
        chat.compare(
            QUESTIONS,
            configs=[RAGConfig(), RAGConfig(embeddings="ollama:bge-m3")],
            progress=lambda done, total: calls.append((done, total)),
        )
    assert calls == []


def test_progress_and_cancel(chat: ChatboxRAG) -> None:
    calls: list[tuple[int, int]] = []
    chat.compare(
        QUESTIONS,
        configs=[RAGConfig(), RAGConfig(chunk_size=100)],
        progress=lambda done, total: calls.append((done, total)),
    )
    total = calls[0][1]
    assert calls[0] == (0, total)  # the estimate comes first
    assert calls[-1] == (total, total)
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)
    assert {t for _, t in calls} == {total}

    before = chat.document_info()

    def stop(done: int, total: int) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        chat.compare(QUESTIONS, configs=[RAGConfig(chunk_size=100)], progress=stop)
    assert chat.document_info() == before


def test_progress_true_prints_the_plan(
    chat: ChatboxRAG, capsys: pytest.CaptureFixture[str]
) -> None:
    chat.compare(QUESTIONS, configs=[RAGConfig(), RAGConfig(chunk_size=100)], progress=True)
    err = capsys.readouterr().err
    assert "compare: 2 configurations, 2 index(es) to build" in err
    assert "index 1/2: current settings" in err
    assert "index 2/2: chunk_size 100" in err
    assert "embedding" in err and "(100%)" in err


def test_compare_errors(chat: ChatboxRAG) -> None:
    with pytest.raises(ConfigError, match="non-empty list of RAGConfig"):
        chat.compare(QUESTIONS, configs=[])
    with pytest.raises(ConfigError, match="question 1"):
        chat.compare([{"question": "q"}], configs=[RAGConfig()])
    with pytest.raises(ConfigError, match="progress must be"):
        chat.compare(QUESTIONS, configs=[RAGConfig()], progress="yes")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="no documents"):
        ChatboxRAG(FakeChatModel(), FakeEmbeddings()).compare(QUESTIONS, configs=[RAGConfig()])


def test_compare_reads_a_questions_file(chat: ChatboxRAG, tmp_path: Path) -> None:
    path = tmp_path / "questions.csv"
    path.write_text("question,answer\nWhat colour are bananas?,yellow\n", encoding="utf-8")
    result = chat.compare(path, configs=[RAGConfig()])
    assert result.reports[0].search_correct == 1


def test_compare_text(chat: ChatboxRAG) -> None:
    configs = [RAGConfig(chunk_size=40, chunk_overlap=0), RAGConfig(), RAGConfig(top_k=3)]
    result = chat.compare(QUESTIONS, configs=configs)
    assert [r.search_correct for r in result.reports] == [2, 3, 3]
    lines = str(result).splitlines()

    assert lines[0] == '3 configurations, 4 questions: 3 answerable, 1 should be "I don\'t know"'
    assert lines[2].split() == [
        "configuration",
        "search",
        "correct",
        "index",
        "time",
        "search",
        "/q",
    ]
    rows = lines[3:6]
    assert [row.split("  ")[1].strip() for row in rows] == [
        "current settings",  # the best comes first
        "top_k 3",
        "chunk_size 40, chunk_overlap 0",
    ]
    assert "100% (3/3)" in rows[0] and "s/page" in rows[0]
    assert "same index as current settings" in rows[1]
    assert "67% (2/3)" in rows[2]
    assert len({row.rindex(" s") for row in rows}) == 1  # the table lines up
    assert "Best: current settings." in lines
    assert "Tied with top_k 3 on search correct." in lines
    assert "Apply it with: rag.reindex(**result.best)" in lines
    assert "Each answerable question is 33% of the score." in lines
    assert lines[-1].startswith("Total test time:")


def compare_report(scores: list[int]) -> CompareReport:
    reports = [report(score) for score in scores]
    labels = [f"config {n}" for n in range(len(scores))]
    return CompareReport(
        labels, reports, [{}] * len(scores), [None] * len(scores), best_config(reports), 1.0
    )


@pytest.mark.parametrize(
    ("scores", "note"),
    [
        ([4, 3], "The gap to config 1 is 1 question (search correct), which may be chance."),
        ([1, 3], "The gap to config 0 is 2 questions (search correct), which may be chance."),
        ([4, 4], "Tied with config 1 on search correct."),
        ([4, 1], None),
        ([4], None),
    ],
)
def test_near_ties_are_flagged(scores: list[int], note: str | None) -> None:
    lines = str(compare_report(scores)).splitlines()
    notes = [line for line in lines if "may be chance" in line or line.startswith("Tied")]
    assert notes == ([] if note is None else [note])


def test_misses_of_the_best_are_listed(chat: ChatboxRAG) -> None:
    questions = [*QUESTIONS, {"question": "What colour are bananas?", "answer": "purple"}]
    text = str(chat.compare(questions, configs=[RAGConfig()]))
    assert "Best configuration:\nMissed by search (1):" in text
    assert "expected 'purple'" in text
