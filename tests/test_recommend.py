"""Slice 8: the rule-based recommendation and its one table of numbers."""

import inspect
from typing import Any

import pytest

import chatboxrag.chunking as chunking
import chatboxrag.config as config
import chatboxrag.recommend as rec
from chatboxrag import ChatboxRAG, RAGConfig, Recommendation
from chatboxrag.recommend import detect_language, recommend_settings
from conftest import FakeChatModel, FakeEmbeddings, FakeOllama


def advise(**changes: Any) -> Recommendation:
    args: dict[str, Any] = {
        "query_style": "factual",
        "size_class": "small",
        "num_ctx": 4096,
        "max_tokens": 256,
        "embedding_max_tokens": 2048,
    }
    args.update(changes)
    return recommend_settings(**args)


def test_worked_example_matches_the_defaults() -> None:
    result = advise()
    assert result.settings == {"chunk_size": 800, "top_k": 4, "chunk_overlap": 80}
    assert (rec.CHUNK_SIZE, rec.TOP_K, rec.MAX_DEFAULT_OVERLAP) == (800, 4, 80)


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
    assert "bge-m3" in text and "50% of the pages" in text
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


def test_detect_language() -> None:
    english = "The quick brown fox jumps over the lazy dog and the cat is on the mat. " * 10
    indonesian = "Kucing itu duduk di atas tikar dan anjing berlari ke arah pantai yang luas. " * 10
    assert detect_language(english) == "en"
    assert detect_language(indonesian) != "en"
    assert detect_language("short") == "en"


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
    assert chat.get_config()["top_k"] == 4
    assert chat.recommend("analytical").settings["chunk_size"] > 800


def test_chat_recommend_for_parent_child_and_objects(
    fake_llm: FakeChatModel, fake_embeddings: FakeEmbeddings
) -> None:
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(chunking="parent_child"))
    assert chat.recommend().settings["child_size"] == 300
    with pytest.raises(Exception, match="query_style"):
        chat.recommend("chatty")  # type: ignore[arg-type]
