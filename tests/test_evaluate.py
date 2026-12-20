"""evaluate(), step 1: search correct, times and misses."""

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from chatboxrag import ChatboxRAG, ConfigError, EvalReport, RAGConfig, Source
from chatboxrag.evaluate import (
    Question,
    answer_in_text,
    check_questions,
    normalize,
    read_questions,
    score_search,
)
from conftest import FakeChatModel, FakeEmbeddings

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]

BANANAS = "Bananas are yellow and sweet. They grow in warm places."
DATASET = "The dataset holds 903,019 references collected by the team."
ROCKETS = "Rockets fly to the moon. The launch was in July."

QUESTIONS: list[dict[str, Any]] = [
    {"question": "What colour are bananas?", "answer": "yellow"},
    {"question": "How many references does the dataset hold?", "answer": "903,019 references"},
    {"question": "Where do bananas grow?", "answer": "on the moon"},  # search finds bananas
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


def source(text: str, page: int = 1, page_end: int | None = None) -> Source:
    return Source("topics.pdf", page, text, 0.9, page_end)


# --- matching --------------------------------------------------------------


def test_normalize() -> None:
    assert normalize("  Dataﬁle  903,019\nRefer-\nences ") == "datafile 903019 references"
    assert normalize("1,234,567 and 12,34") == "1234567 and 12,34"


@pytest.mark.parametrize(
    ("answer", "text", "found"),
    [
        ("903,019 references", "it holds 903019 references.", True),
        ("F1 score", "We report the f1 score on the test set.", True),
        ("yellow.", "Bananas are Yellow", True),  # case and trailing punctuation
        ("cat", "a category of words", False),  # not inside a longer word
        ("12", "page 123", False),
        ("Yes", "All training data is in English.", False),
    ],
)
def test_short_answer_must_appear_whole(answer: str, text: str, found: bool) -> None:
    assert answer_in_text(answer, text) is found


def test_long_answer_needs_most_content_words() -> None:
    answer = "The model was trained on news articles and books from the public library"
    # content words: model trained news articles books public library (7)
    four = "The model saw news articles and books."  # model news articles books: 4/7 = 57%
    five = "The model was trained on news articles and books."  # + trained: 5/7 = 71%
    assert not answer_in_text(answer, four)
    assert answer_in_text(answer, five)


def test_score_search() -> None:
    q = Question("q", "yellow")
    assert score_search(q, [source("blue"), source("bananas are yellow")]) is True
    assert score_search(q, [source("blue")]) is False
    assert score_search(q, []) is False
    assert score_search(Question("q", None), [source("yellow")]) is None


def test_page_must_be_among_the_results() -> None:
    q = Question("q", "yellow", page=3)
    assert score_search(q, [source("yellow", page=3)]) is True
    assert score_search(q, [source("yellow", page=1), source("other", page=3)]) is True
    assert score_search(q, [source("yellow", page=2, page_end=4)]) is True  # spans page 3
    assert score_search(q, [source("yellow", page=1)]) is False


# --- checking questions ----------------------------------------------------


def test_check_questions_keeps_the_fields() -> None:
    rows = [{"question": " Q? ", "answer": " A ", "file": "a.pdf", "page": "6"}]
    assert check_questions(rows, ["a.pdf"]) == [Question("Q?", "A", "a.pdf", 6)]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"answer": "a"}, "question 1: 'question' must be"),
        ({"question": "  ", "answer": "a"}, "'question' must be"),
        ({"question": "q"}, "'answer' is missing"),
        ({"question": "q", "answer": ""}, "'answer' must be a non-empty text"),
        ({"question": "q", "answer": 5}, "'answer' must be"),
        ({"question": "q", "answer": "a", "page": 0}, "'page' must be a whole number"),
        ({"question": "q", "answer": "a", "page": 2.5}, "'page' must be"),
        ({"question": "q", "answer": "a", "page": True}, "'page' must be"),
        ({"question": "q", "answer": "a", "file": "topic.pdf"}, "Did you mean 'topics.pdf'"),
        ({"question": "q", "anwser": "a"}, "unknown field 'anwser'.*Did you mean 'answer'"),
        ("just text", "expected a dict"),
    ],
)
def test_bad_questions_name_the_field(row: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        check_questions([row], ["topics.pdf"])


def test_no_questions() -> None:
    with pytest.raises(ConfigError, match="no questions"):
        check_questions([], ["topics.pdf"])


def test_the_row_number_is_named() -> None:
    rows = [{"question": "q", "answer": "a"}, {"question": "q", "answer": "a", "page": -1}]
    with pytest.raises(ConfigError, match="question 2:"):
        check_questions(rows, [])


# --- questions files -------------------------------------------------------


def test_json_file(tmp_path: Path) -> None:
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(QUESTIONS), encoding="utf-8")
    assert read_questions(path) == QUESTIONS


def test_csv_file(tmp_path: Path) -> None:
    path = tmp_path / "questions.csv"
    path.write_text(
        "﻿question,answer,file,page\n"  # Excel adds a byte-order mark
        'How big?,"903,019 references",,\n'
        "Which metric?,F1 score,paper.pdf,6\n"
        "Who is the CEO?,,,\n"
        ",,,\n",  # an empty row is skipped
        encoding="utf-8",
    )
    rows = read_questions(path)
    assert rows == [
        {"question": "How big?", "answer": "903,019 references", "file": None, "page": None},
        {"question": "Which metric?", "answer": "F1 score", "file": "paper.pdf", "page": "6"},
        {"question": "Who is the CEO?", "answer": None, "file": None, "page": None},
    ]
    assert check_questions(rows, ["paper.pdf"])[1] == Question(
        "Which metric?", "F1 score", "paper.pdf", 6
    )


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("q.txt", "", "use a .json or .csv file"),
        ("q.json", "{not json", "not valid JSON"),
        ("q.json", '{"question": "q"}', "expected a JSON list"),
        ("q.csv", "text,answer\nq,a\n", "at least 'question' and 'answer'"),
        ("q.csv", "question,answer,pages\nq,a,1\n", "unknown column 'pages'.*'page'"),
        ("q.csv", "question,answer\nq,a,extra\n", "more cells than columns"),
    ],
)
def test_bad_files(tmp_path: Path, name: str, content: str, message: str) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        read_questions(path)


def test_missing_or_unreadable_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        read_questions(tmp_path / "missing.csv")
    path = tmp_path / "latin.csv"
    path.write_bytes(b"question,answer\nCaf\xe9?,yes\n")
    with pytest.raises(ConfigError, match="UTF-8"):
        read_questions(path)


# --- ChatboxRAG.evaluate ---------------------------------------------------


def test_evaluate_scores_each_question(chat: ChatboxRAG) -> None:
    report = chat.evaluate(QUESTIONS)

    assert isinstance(report, EvalReport)
    assert [r.search_correct for r in report.results] == [True, True, False, None]
    assert (report.n_questions, report.n_answerable, report.n_unanswerable) == (4, 3, 1)
    assert report.search_correct == 2
    assert report.search_correct_rate == pytest.approx(2 / 3)
    assert [m.question for m in report.misses] == ["Where do bananas grow?"]
    assert report.misses[0].sources[0].text == BANANAS  # what search returned
    assert report.settings == {
        "embeddings": "<FakeEmbeddings object>",
        "chunking": "recursive",
        "chunk_size": 800,
        "top_k": 1,
    }
    assert all(len(r.sources) == 1 for r in report.results)  # top_k chunks
    assert report.search_seconds_median >= 0
    assert report.total_seconds >= report.search_seconds_median


def test_evaluate_reads_a_file(chat: ChatboxRAG, tmp_path: Path) -> None:
    path = tmp_path / "questions.csv"
    path.write_text(
        "question,answer,page\nWhat colour are bananas?,yellow,1\nWho is the CEO?,,\n",
        encoding="utf-8",
    )
    for questions in (path, str(path)):
        report = chat.evaluate(questions)
        assert [r.search_correct for r in report.results] == [True, None]
        assert report.results[0].page == 1


def test_file_limits_the_search(tmp_path: Path, pdf: Path) -> None:
    other = tmp_path / "other.pdf"
    make_pdf([["Bananas are yellow, says the other file."]]).write(other)
    chat = ChatboxRAG(FakeChatModel(), FakeEmbeddings(), RAGConfig(top_k=3))
    chat.add([pdf, other])
    q = {"question": "What colour are bananas?", "answer": "yellow", "file": "other.pdf"}
    result = chat.evaluate([q]).results[0]
    assert {s.file for s in result.sources} == {"other.pdf"}
    assert result.search_correct is True


def test_page_is_checked(chat: ChatboxRAG) -> None:
    rows = [
        {"question": "What colour are bananas?", "answer": "yellow", "page": 1},
        {"question": "What colour are bananas?", "answer": "yellow", "page": 3},
    ]
    assert [r.search_correct for r in chat.evaluate(rows).results] == [True, False]


def test_evaluate_errors(chat: ChatboxRAG) -> None:
    with pytest.raises(ConfigError, match="not one dict"):
        chat.evaluate({"question": "q", "answer": "a"})  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="question 1: 'answer' is missing"):
        chat.evaluate([{"question": "q"}])
    with pytest.raises(ConfigError, match="no documents are indexed"):
        ChatboxRAG(FakeChatModel(), FakeEmbeddings()).evaluate([{"question": "q", "answer": "a"}])


def test_evaluate_changes_nothing(chat: ChatboxRAG) -> None:
    before = (chat.document_info(), chat.get_config())
    chat.evaluate(QUESTIONS)
    assert (chat.document_info(), chat.get_config()) == before


def test_only_unanswerable_questions(chat: ChatboxRAG) -> None:
    report = chat.evaluate([{"question": "Who is the CEO?", "answer": None}])
    assert report.search_correct_rate is None
    assert "no answerable questions" in str(report)


# --- index time ------------------------------------------------------------


def test_index_time_after_add_and_reindex(chat: ChatboxRAG) -> None:
    report = chat.evaluate(QUESTIONS)
    assert report.index_pages == 3
    assert report.index_seconds is not None and report.index_seconds > 0

    chat.reindex(chunk_size=300)
    report = chat.evaluate(QUESTIONS)
    assert report.index_pages == 3
    assert report.settings["chunk_size"] == 300


def test_index_time_adds_up(chat: ChatboxRAG, tmp_path: Path) -> None:
    other = tmp_path / "other.pdf"
    make_pdf([["Trains run on rails."], ["Ships sail on the sea."]]).write(other)
    first = chat.evaluate(QUESTIONS).index_seconds
    chat.add(other)
    report = chat.evaluate(QUESTIONS)
    assert report.index_pages == 5
    assert report.index_seconds is not None and first is not None
    assert report.index_seconds > first


def test_index_time_not_measured(chat: ChatboxRAG, pdf: Path, tmp_path: Path) -> None:
    chat.save(tmp_path / "saved")
    loaded = ChatboxRAG.load(tmp_path / "saved", llm=FakeChatModel(), embeddings=FakeEmbeddings())
    report = loaded.evaluate(QUESTIONS)
    assert (report.index_seconds, report.index_pages) == (None, None)
    assert "index time              not measured" in str(report)

    make_pdf([[BANANAS + " New text."], [DATASET], [ROCKETS]]).write(pdf)
    chat.add(pdf)  # replaces the old version: its time is no longer the index's
    assert chat.evaluate(QUESTIONS).index_seconds is None


def test_index_time_not_measured_after_remove(chat: ChatboxRAG, tmp_path: Path) -> None:
    other = tmp_path / "other.pdf"
    make_pdf([["Trains run on rails."]]).write(other)
    chat.add(other)
    chat.remove("other.pdf")  # the measured time included it
    assert chat.evaluate(QUESTIONS).index_seconds is None


# --- the printed report ----------------------------------------------------


def test_report_text(chat: ChatboxRAG) -> None:
    text = str(chat.evaluate(QUESTIONS))
    assert text.startswith('4 questions: 3 answerable, 1 should be "I don\'t know"\n')
    assert "Settings: <FakeEmbeddings object>, recursive 800, top_k 1" in text
    assert "  search correct          67% (2/3)" in text
    assert "  index time              " in text and "s per page, 3 pages)" in text
    assert "s per question (median)" in text
    assert "each one is 33% of the score" in text
    assert "Missed by search (1):" in text
    assert "'Where do bananas grow?'  expected 'on the moon'" in text
    assert "search returned: topics.pdf p.1 'Bananas are yellow" in text


def test_report_text_is_safe_to_print(chat: ChatboxRAG) -> None:
    report = chat.evaluate([{"question": "Bananas\x1b[2J?", "answer": "moon\x07"}])
    text = str(report)
    assert "\x1b" not in text and "\x07" not in text
