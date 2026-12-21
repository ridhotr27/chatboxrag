"""Numbers about the documents, the dry run, and the advice on chunking and embeddings."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import chatboxrag.docstats as docstats
from chatboxrag import ChatboxRAG, RAGConfig
from chatboxrag.docstats import document_stats
from chatboxrag.hardware import Hardware
from chatboxrag.loaders import LoadedPDF, Page
from chatboxrag.models import is_multilingual
from chatboxrag.recommend import DocumentStats, documents_advice, embedding_advice
from conftest import FakeEmbeddings, FakeOllama

GB = 1_000_000_000
ENGLISH = "The report of the year is on the table and it was read by the staff. "  # 70 characters
INDONESIAN = "Laporan ini adalah hasil kerja yang telah dibuat oleh tim untuk semua orang. "
SPANISH = "El informe del proyecto fue escrito por el equipo durante varios meses. "


def block(length: int) -> str:
    """One paragraph of this length without a sentence end inside."""
    return ("word " * length)[: length - 1] + "."


def doc_of(*texts: str, file: str = "a.pdf", empty: int = 0) -> LoadedPDF:
    pages = [Page(number, text) for number, text in enumerate(texts, 1)]
    return LoadedPDF(file, f"hash-{file}", len(texts) + empty, pages)


def advice(stats: DocumentStats, **changes: Any) -> str:
    facts: dict[str, Any] = {
        "method": "recursive",
        "top_k": 4,
        "num_ctx": 4096,
        "max_tokens": 256,
        "embedding_max_tokens": 2048,
    }
    return "\n".join(documents_advice(stats, **{**facts, **changes}))


# --- statistics -----------------------------------------------------------------------------


def test_exact_numbers() -> None:
    first = "\n\n".join([block(50), block(300), block(900)])  # 1254 characters
    second = "\n\n".join([block(100), block(200)])  # 302 characters
    stats = document_stats([doc_of(first, second, empty=1), doc_of("Title", file="b.pdf")])
    assert (stats.documents, stats.pages, stats.empty_pages, stats.looked_at) == (2, 3, 1, 3)
    assert (stats.page_median, stats.page_p90) == (302, 1254)
    assert stats.empty_share == 0.25
    # The title page is too short to be judged.
    assert (stats.judged_pages, stats.blank_share, stats.reliable) == (2, 1.0, True)
    assert (stats.paragraph_median, stats.paragraph_p90) == (200, 900)
    assert (stats.heading_share, stats.long_share, stats.long_limit) == (0.2, 0.2, 800)
    assert stats.sentence_median == 200
    assert document_stats([doc_of(first, second)], chunk_size=250).long_share == 0.4


@pytest.mark.parametrize(("blank", "reliable"), [(8, True), (7, False)])
def test_reliable_from_80_percent(blank: int, reliable: bool) -> None:
    with_lines, without = f"{block(200)}\n\n{block(200)}", block(400)
    stats = document_stats([doc_of(*[with_lines] * blank, *[without] * (10 - blank))])
    assert (stats.blank_share, stats.reliable) == (blank / 10, reliable)


@pytest.mark.parametrize(
    ("english", "indonesian", "other", "expected"),
    [(5, 0, 0, "en"), (0, 5, 0, "id"), (0, 0, 5, "other"), (4, 1, 0, "mixed"), (9, 1, 0, "en")],
)
def test_language(english: int, indonesian: int, other: int, expected: str) -> None:
    pages = [ENGLISH * 5] * english + [INDONESIAN * 5] * indonesian + [SPANISH * 6] * other
    stats = document_stats([doc_of(*pages, "Contents")])
    assert stats.language == expected  # exactly 80% is still mixed
    counts = {"en": english, "id": indonesian, "other": other}
    assert stats.languages == {name: n for name, n in counts.items() if n}


def test_nothing_to_judge() -> None:
    nothing = document_stats([])
    assert (nothing.pages, nothing.language, nothing.empty_share) == (0, "en", 0.0)
    assert (
        documents_advice(
            nothing,
            method="recursive",
            top_k=4,
            num_ctx=4096,
            max_tokens=256,
            embedding_max_tokens=512,
        )
        == []
    )
    title = document_stats([doc_of("Title")])
    assert (title.reliable, title.language, dict(title.languages)) == (False, "en", {})
    text = advice(title)
    assert "1 page with text in 1 document, 0 without text" in text
    assert "language: not judged" in text and "paragraphs: not judged" in text


def test_a_large_corpus_is_sampled_evenly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docstats, "STATS_MAX_PAGES", 10)
    pages = [Page(number, "x") for number in range(100)]
    assert [page.number for page in docstats._sample(pages)] == list(range(0, 100, 10))
    stats = document_stats([doc_of(*[block(300)] * 40)])
    assert (stats.pages, stats.looked_at) == (40, 10)
    assert stats.scores[0].chunks == 40  # scaled up
    text = advice(stats)
    assert (
        "come from 10 pages, spread evenly" in text and "recursive (800): about 40 chunks" in text
    )
    monkeypatch.setattr(docstats, "STATS_MAX_CHARS", 1500)
    assert document_stats([doc_of(*[block(300)] * 40)]).looked_at == 5


# --- dry run --------------------------------------------------------------------------------


def test_scores_known_by_hand() -> None:
    # Two paragraphs of 500: too long for one chunk of 800 together, so each gets its own.
    page = f"{block(500)}\n\n{block(500)}"
    scores = {s.method: s for s in document_stats([doc_of(page, page)]).scores}
    assert list(scores) == ["recursive", "paragraph", "paragraph_group", "page", "parent_child"]
    assert {name: s.chunks for name, s in scores.items()} == {
        "recursive": 4,
        "paragraph": 4,
        "paragraph_group": 4,
        "page": 2,
        "parent_child": 8,
    }
    assert scores["parent_child"].parents == 4
    assert all(s.uncut == 1.0 and s.in_range == 1.0 for s in scores.values())

    long = f"{block(1000)}\n\n{block(300)}"  # the first paragraph cannot stay whole
    scores = {s.method: s for s in document_stats([doc_of(long)]).scores}
    assert (scores["paragraph"].uncut, scores["page"].uncut) == (0.5, 1.0)
    assert (scores["paragraph"].chunks, scores["page"].chunks) == (3, 1)
    assert scores["paragraph"].in_range == pytest.approx(
        2 / 3
    )  # 800, 200 and 300 characters; from 300


def test_scores_without_reliable_paragraphs() -> None:
    stats = document_stats([doc_of(block(900), block(900))])
    assert [s.method for s in stats.scores] == ["recursive", "page", "parent_child"]
    assert all(s.uncut is None for s in stats.scores)
    text = advice(stats)
    assert "paragraph and paragraph_group are not scored" in text and "uncut," not in text


def test_sizes_and_range_of_the_dry_run() -> None:
    page = f"{block(500)}\n\n{block(500)}"
    sizes = {s.method: s.sizes for s in document_stats([doc_of(page)], chunk_size=400).scores}
    assert sizes == {
        "recursive": "400",
        "paragraph": "400",
        "paragraph_group": "400, 2/1",
        "page": "400",
        "parent_child": "400/200",
    }
    ranges = {
        s.method: s.range_tokens
        for s in document_stats([doc_of(page)], embedding_max_tokens=512).scores
    }
    assert ranges["recursive"] == (100, 409)
    assert ranges["parent_child"] == (100, 1000)  # parents are not embedded
    # A chunk_size of 1 leaves no room for children; that method is left out.
    tiny = document_stats([doc_of(page)], chunk_size=1).scores
    assert "parent_child" not in [s.method for s in tiny]


# --- advice on the chunking method -------------------------------------------------------------

RELIABLE = DocumentStats(
    documents=1,
    pages=10,
    looked_at=10,
    judged_pages=10,
    blank_share=0.9,
    paragraph_median=500,
    paragraph_p90=700,
    pages_fit=0.5,
)


@pytest.mark.parametrize(
    ("changes", "method", "expected"),
    [
        ({"blank_share": 0.79}, "recursive", "keep recursive: it does not depend on"),
        ({"blank_share": 0.0}, "paragraph", "recursive is safer than paragraph here"),
        ({"blank_share": 0.0}, "page", "keep page, or use recursive"),
        ({"paragraph_median": 400}, "recursive", 'chunking="paragraph_group", group_size=2'),
        ({"paragraph_median": 401}, "recursive", "no method stands out"),
        ({"long_share": 0.2, "paragraph_median": 100}, "recursive", 'try chunking="paragraph"'),
        ({"long_share": 0.2}, "paragraph", 'keep chunking="paragraph"'),
        ({"pages_fit": 0.8}, "recursive", 'parent_chunking="page", are options to test'),
    ],
)
def test_chunking_advice(changes: dict[str, Any], method: str, expected: str) -> None:
    text = advice(replace(RELIABLE, **changes), method=method)
    assert expected in text
    assert text.endswith("confirm with compare() on a few of your own questions")
    assert ("options to test" in text) is ("pages_fit" in changes)


@pytest.mark.parametrize(
    ("p90", "changes", "expected"),
    [
        (1234, {}, "such as 1300"),
        (9000, {}, "such as 2700"),  # 4 chunks must fit in 3690 tokens
        (9000, {"embedding_max_tokens": 512}, "such as 1200"),  # 80% of 512 tokens
        (9000, {"top_k": 14}, None),  # no room for larger chunks
    ],
)
def test_a_larger_chunk_size_stays_within_the_limits(
    p90: int, changes: dict[str, Any], expected: str | None
) -> None:
    text = advice(replace(RELIABLE, long_share=0.3, paragraph_p90=p90), **changes)
    assert (expected in text) if expected else ("larger chunk_size" not in text)


# --- advice on the embedding model -------------------------------------------------------------


def embedding(**changes: Any) -> str:
    facts: dict[str, Any] = {
        "model": "nomic-embed-text",
        "multilingual": False,
        "max_tokens": 2048,
        "embedded_chars": 800,
        "stats": replace(RELIABLE, languages={"en": 10}),
        "installed": ["nomic-embed-text:latest"],
        "ram_bytes": 16 * GB,
    }
    return "\n".join(embedding_advice(**{**facts, **changes}))


FOREIGN = {"stats": replace(RELIABLE, languages={"id": 9, "en": 1})}


def test_the_model_fits() -> None:
    assert embedding() == (
        "ollama:nomic-embed-text fits: the text is 100% English, chunks have up to 267 tokens, "
        "its limit is 2048"
    )
    assert "its limit is not known" in embedding(max_tokens=None)
    assert embedding(model=None) == ""  # a ready-made object
    assert "fits: the text is 90% Indonesian" in embedding(
        **FOREIGN, model="bge-m3:latest", multilingual=True, max_tokens=8192
    )


@pytest.mark.parametrize(
    ("installed", "gigabytes", "expected"),
    [
        ([], 16, "use ollama:bge-m3 (not installed: ollama pull bge-m3)"),
        (["BGE-M3:latest"], 16, "use ollama:bge-m3 (installed)"),
        (["qwen3-embedding:0.6b"], 16, "use ollama:qwen3-embedding:0.6b (installed)"),
        (["qwen3-embedding:0.6b", "bge-m3:latest"], 16, "use ollama:bge-m3 (installed)"),
        (["qwen3-embedding:4b"], 16, "use ollama:bge-m3 (not installed"),  # too big for 16 GB
        (["qwen3-embedding:4b"], 32, "use ollama:qwen3-embedding:4b (installed)"),
        (["bge-m3:latest"], 7.9, "use ollama:qwen3-embedding:0.6b (not installed"),
        (None, 16, "use ollama:bge-m3 (Ollama could not be asked"),
        ([], None, "use ollama:bge-m3"),  # another computer
    ],
)
def test_other_languages_need_a_multilingual_model(
    installed: list[str] | None, gigabytes: float | None, expected: str
) -> None:
    ram = None if gigabytes is None else int(gigabytes * GB)
    text = embedding(**FOREIGN, installed=installed, ram_bytes=ram)
    assert text.startswith("the text is 90% Indonesian and ollama:nomic-embed-text is not known")
    assert expected in text and "reindex() is needed" in text


def test_mixed_and_other_text() -> None:
    mixed = embedding(stats=replace(RELIABLE, languages={"en": 5, "id": 5}))
    assert (
        "the text is mixed (English 50%, Indonesian 50%, other 0%)" in mixed and "bge-m3" in mixed
    )
    other = embedding(stats=replace(RELIABLE, languages={"other": 10}))
    assert "100% not English or Indonesian" in other and "bge-m3" in other


def test_text_longer_than_the_limit() -> None:
    assert " fits" in embedding(embedded_chars=6144)  # 2,048 tokens
    text = embedding(embedded_chars=6145)
    assert "chunks of up to 2049 tokens may not fit" in text and "use ollama:bge-m3" in text
    text = embedding(model="bge-m3", max_tokens=8192, multilingual=True, embedded_chars=30_000)
    assert "use ollama:qwen3-embedding:0.6b" in text  # it must read more than the one in use
    text = embedding(
        model="qwen3-embedding:0.6b", max_tokens=32768, multilingual=True, embedded_chars=200_000
    )
    assert text.endswith("use a smaller chunk_size")

    pages = replace(RELIABLE, languages={"en": 10}, pages_too_long=0.11)
    text = embedding(stats=pages)
    assert " fits" in text and "only for whole pages as chunks: then use ollama:bge-m3" in text
    assert "whole pages" not in embedding(stats=replace(pages, pages_too_long=0.1))


def test_the_big_model_needs_memory_or_a_gpu() -> None:
    big = "may also run ollama:qwen3-embedding:4b"
    assert big in embedding(ram_bytes=32 * GB) and big in embedding(gpu=0.9)
    assert big not in embedding() and big not in embedding(gpu=0.5)
    assert big not in embedding(ram_bytes=7 * GB, gpu=1.0)
    assert big not in embedding(ram_bytes=32 * GB, model="qwen3-embedding:4b", multilingual=True)


def test_multilingual_names() -> None:
    for name in ("bge-m3", "BGE-M3:latest", "someone/bge-m3:q4", "paraphrase-multilingual"):
        assert is_multilingual(name)
    assert not is_multilingual("nomic-embed-text") and not is_multilingual("all-minilm:l6-v2")


# --- in ChatboxRAG ---------------------------------------------------------------------------


def chat_with(monkeypatch: pytest.MonkeyPatch, *docs: LoadedPDF, **config: Any) -> ChatboxRAG:
    chat = ChatboxRAG(config=RAGConfig(**config))
    by_name = {doc.file: doc for doc in docs}
    monkeypatch.setattr("chatboxrag.chat.load_pdf", lambda path: by_name[Path(path).name])
    chat.add([f"private-folder/{name}" for name in by_name])
    return chat


def test_recommend_shows_numbers_but_no_text(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = f"ZEBRA {ENGLISH * 3}\n\n{ENGLISH * 3}"
    chat = chat_with(monkeypatch, doc_of(page, page, file="secret-name.pdf"))
    fake_ollama.calls.clear()
    result = chat.recommend(apply=True)
    assert set(fake_ollama.calls) <= {"list", "show", "ps", "close"}
    text = result.explain()
    order = [
        text.index(f"\n{title}\n") for title in ("Settings", "Documents", "Model", "Embedding")
    ]
    assert order == sorted(order)
    assert "2 pages with text in 1 document" in text and "of paragraphs uncut" in text
    assert "ollama:nomic-embed-text fits" in text
    for private in ("ZEBRA", "report of the year", "secret-name", "private-folder"):
        assert private not in text


def test_advice_is_never_applied(fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ollama.models["bge-m3:latest"] = "567M"
    short = "\n\n".join([INDONESIAN.strip()] * 8)
    chat = chat_with(monkeypatch, doc_of(short, short))
    before = chat.get_config()
    result = chat.recommend(apply=True)
    assert any("paragraph_group" in line for line in result.documents_advice)
    assert "use ollama:bge-m3 (installed)" in result.embedding_advice[0]
    after = chat.get_config()
    for name in ("chunking", "embeddings", "group_size", "overlap_paragraphs"):
        assert after[name] == before[name] and name not in result.settings
    assert after["chunk_size"] == 600  # 3 characters per token


def test_the_whole_text_decides_the_language(monkeypatch: pytest.MonkeyPatch) -> None:
    pages = [ENGLISH * 60] * 5 + [INDONESIAN * 5] * 5  # the first 20,000 characters are English
    result = chat_with(monkeypatch, doc_of(*pages)).recommend()
    assert result.settings["chunk_size"] == 600
    assert "mixed" in result.embedding_advice[0]


def test_without_ollama_and_with_a_ready_made_embedder(
    fake_ollama: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = chat_with(monkeypatch, doc_of(INDONESIAN * 5))
    fake_ollama.down = True
    assert "Ollama could not be asked" in chat.recommend().embedding_advice[0]
    fake_ollama.down = False
    own = ChatboxRAG(embeddings=FakeEmbeddings())
    assert own.recommend().embedding_advice == [] == own.recommend().documents_advice
    assert "Documents" not in own.recommend().explain()


def test_memory_of_another_computer_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("chatboxrag.chat.read_hardware", lambda: Hardware(64 * GB, 8, "test"))
    assert "4b" in " ".join(ChatboxRAG().recommend().embedding_advice)
    remote = ChatboxRAG(base_url="http://10.0.0.5:11434")
    assert "4b" not in " ".join(remote.recommend().embedding_advice)
