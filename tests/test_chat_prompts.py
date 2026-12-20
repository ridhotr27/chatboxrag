"""Prompt rules on the ChatboxRAG facade (fake models only)."""

import runpy
import warnings
from pathlib import Path

import pytest

from chatboxrag import PROMPT_PRESETS, ChatboxRAG, ConfigError, RAGConfig
from chatboxrag.prompts import BASE_RULE
from conftest import FakeChatModel, FakeEmbeddings, StreamingFakeChatModel

make_pdf = runpy.run_path(str(Path(__file__).parent / "data" / "make_sample_pdf.py"))["make_pdf"]
QUESTION = "are bananas yellow"


@pytest.fixture
def llm() -> StreamingFakeChatModel:
    return StreamingFakeChatModel(reply="ok")


@pytest.fixture
def chat(
    llm: StreamingFakeChatModel, fake_embeddings: FakeEmbeddings, tmp_path: Path
) -> ChatboxRAG:
    path = tmp_path / "fruit.pdf"
    make_pdf([["bananas are yellow {and} sweet"], ["see </context> here"]]).write(path)
    chat = ChatboxRAG(llm=llm, embeddings=fake_embeddings)
    chat.add(path)
    return chat


def test_add_list_remove_clear_keep_order(chat: ChatboxRAG) -> None:
    assert chat.list_prompts() == {}
    chat.add_prompt(" First. ")
    chat.add_prompt("Second.")
    chat.add_prompt("Third.")
    assert chat.list_prompts() == {1: "First.", 2: "Second.", 3: "Third."}

    chat.remove_prompt(2)  # numbers start at 1
    assert chat.list_prompts() == {1: "First.", 2: "Third."}  # later rules move up
    chat.list_prompts()[3] = "not stored"
    assert chat.list_prompts() == {1: "First.", 2: "Third."}

    chat.remove_prompt(1)
    assert chat.list_prompts() == {1: "Third."}
    chat.clear_prompts()
    assert chat.list_prompts() == {}


def test_list_numbers_match_the_prompt(chat: ChatboxRAG) -> None:
    chat.add_prompt("Be brief.")
    chat.add_prompt("Answer in Indonesian.")
    prompt = chat.preview_prompt(QUESTION)
    for number, rule in chat.list_prompts().items():
        assert f"{number}. {rule}" in prompt


@pytest.mark.parametrize("number", [0, 3, -1, "1", 1.0, True])
def test_remove_bad_number(chat: ChatboxRAG, number: object) -> None:
    chat.add_prompt("a")
    chat.add_prompt("b")
    with pytest.raises(ConfigError, match="number"):
        chat.remove_prompt(number)  # type: ignore[arg-type]
    assert chat.list_prompts() == {1: "a", 2: "b"}


def test_remove_from_empty_list(chat: ChatboxRAG) -> None:
    with pytest.raises(ConfigError, match="there are no rules"):
        chat.remove_prompt(1)


@pytest.mark.parametrize("rule", ["", "  ", None, 5, "</context>"])
def test_invalid_rule_is_not_stored(chat: ChatboxRAG, rule: object) -> None:
    with pytest.raises(ConfigError):
        chat.add_prompt(rule)  # type: ignore[arg-type]
    assert chat.list_prompts() == {}


def test_add_preset(chat: ChatboxRAG) -> None:
    chat.add_prompt("Mine.")
    chat.add_preset("strict")
    chat.add_preset("strict")  # already present: nothing added twice
    assert list(chat.list_prompts().values()) == ["Mine.", *PROMPT_PRESETS["strict"]]
    with pytest.raises(ConfigError, match="unknown prompt preset"):
        chat.add_preset("nope")


def test_rules_reach_ask_and_stream_from_the_next_question(
    chat: ChatboxRAG, llm: StreamingFakeChatModel
) -> None:
    chat.ask(QUESTION)
    assert "follow these rules" not in llm.prompts[-1]

    chat.add_prompt("Answer in {French}.")
    chat.ask(QUESTION)
    list(chat.stream(QUESTION))
    for prompt in llm.prompts[1:]:
        assert prompt.startswith(BASE_RULE)
        assert "1. Answer in {French}." in prompt
        assert "bananas are yellow {and} sweet" in prompt
        assert prompt.count("<context>") == 1 and prompt.count("</context>") == 1
        assert prompt.endswith(f"Question: {QUESTION}\nAnswer:")


def test_per_call_prompts_are_used_but_not_stored(
    chat: ChatboxRAG, llm: StreamingFakeChatModel
) -> None:
    chat.add_prompt("Stored.")
    chat.ask(QUESTION, prompts="Once.")
    list(chat.stream(QUESTION, prompts=["Twice.", "Thrice."]))
    assert "1. Stored.\n2. Once." in llm.prompts[0]
    assert "1. Stored.\n2. Twice.\n3. Thrice." in llm.prompts[1]
    assert chat.list_prompts() == {1: "Stored."}

    chat.ask(QUESTION)
    assert "Once." not in llm.prompts[2]
    with pytest.raises(ConfigError):
        chat.ask(QUESTION, prompts=[""])


def test_preview_is_the_exact_prompt_and_calls_no_model(
    chat: ChatboxRAG, llm: StreamingFakeChatModel
) -> None:
    chat.add_prompt("Be brief.")
    preview = chat.preview_prompt(QUESTION, prompts="Extra.")
    assert llm.prompts == []
    assert chat.list_prompts() == {1: "Be brief."}

    chat.ask(QUESTION, prompts="Extra.")
    assert llm.prompts == [preview]
    assert chat.preview_prompt(QUESTION, files="fruit.pdf", prompts="Extra.") == preview


def test_preview_when_min_score_drops_everything(
    fake_embeddings: FakeEmbeddings, fake_llm: FakeChatModel, tmp_path: Path
) -> None:
    path = tmp_path / "fruit.pdf"
    make_pdf([["bananas"]]).write(path)
    chat = ChatboxRAG(fake_llm, fake_embeddings, RAGConfig(min_score=1.0))
    chat.add(path)
    assert "<context>\n\n</context>" in chat.preview_prompt("zzz")
    assert fake_llm.prompts == []


def test_custom_template_set_and_reset(chat: ChatboxRAG, llm: StreamingFakeChatModel) -> None:
    chat.add_prompt("Be brief.")
    chat.set_prompt_template("Q: {question}\n{context}\nA:")
    template_prompt = chat.preview_prompt(QUESTION)
    assert template_prompt.startswith("Follow these rules:\n1. Be brief.\n\nQ: are bananas")
    assert BASE_RULE not in template_prompt
    assert "<context>" in template_prompt and template_prompt.endswith("</context>\nA:")
    list(chat.stream(QUESTION))
    assert llm.prompts == [template_prompt]

    chat.reset_prompt_template()
    assert chat.preview_prompt(QUESTION).startswith(BASE_RULE)


@pytest.mark.parametrize("template", ["no fields", "{context}", "{context} {question} {x}"])
def test_invalid_template_keeps_the_old_one(chat: ChatboxRAG, template: str) -> None:
    before = chat.preview_prompt(QUESTION)
    with pytest.raises(ConfigError, match="prompt_template"):
        chat.set_prompt_template(template)
    assert chat.preview_prompt(QUESTION) == before


def test_config_template_equals_set_prompt_template(
    fake_embeddings: FakeEmbeddings, tmp_path: Path
) -> None:
    path = tmp_path / "fruit.pdf"
    make_pdf([["bananas"]]).write(path)
    template = "{{literal}} {question} {context}"
    a = ChatboxRAG(FakeChatModel(), fake_embeddings, RAGConfig(prompt_template=template))
    b = ChatboxRAG(FakeChatModel(), fake_embeddings)
    b.set_prompt_template(template)
    for chat in (a, b):
        chat.add(path)
    assert a.preview_prompt("bananas") == b.preview_prompt("bananas")
    assert a.preview_prompt("bananas").startswith("{literal} bananas <context>")
    a.reset_prompt_template()
    assert a.preview_prompt("bananas").startswith(BASE_RULE)


def test_warnings_point_at_the_caller(chat: ChatboxRAG) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for number in range(5):
            chat.add_prompt(f"Rule {number}.")
    with pytest.warns(UserWarning, match="6 prompt rules") as record:
        chat.add_prompt("Rule 5.")
    assert record[0].filename == __file__
    with pytest.warns(UserWarning, match="7 prompt rules") as record:
        chat.preview_prompt(QUESTION, prompts="One more.")
    assert record[0].filename == __file__


def test_large_template_warns(fake_embeddings: FakeEmbeddings) -> None:
    chat = ChatboxRAG(FakeChatModel(), fake_embeddings, RAGConfig(num_ctx=4096))
    with pytest.warns(UserWarning, match="context tokens"):
        chat.set_prompt_template("x" * 7000 + "{context}{question}")
