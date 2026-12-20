"""Smoke test against a real Ollama (build order step 4). Run: pytest -m ollama -s

Needs `ollama pull qwen2:0.5b` and `ollama pull nomic-embed-text`.
Optional: SMOKE_PDF=/path/to/file.pdf runs the flow on your own PDF without assertions,
and SMOKE_QUESTIONS=/path/to/questions.txt (one per line) replaces the questions for it.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import pytest
from langchain_ollama import ChatOllama, OllamaEmbeddings

from chatboxrag.chunking import Chunk, ChunkSettings, RecursiveChunker, chunk_pdf
from chatboxrag.loaders import load_pdf
from chatboxrag.store import ChromaStore, SearchHit

pytestmark = pytest.mark.ollama

SMOKE_PDF = Path(__file__).parent / "data" / "smoke.pdf"

# Worked example: qwen2:0.5b, factual questions, English.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 80
TOP_K = 4

LLM = "qwen2:0.5b"
EMBEDDINGS = "nomic-embed-text"

# The default prompt.
PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the document."
Keep the answer short.

Context:
{context}

Question: {question}
Answer:"""

# (question worded differently from the PDF, text that marks the answer chunk)
IN_DOCUMENT = [
    ("How long do I have to get my money back if I change my mind?", "fourteen days"),
    ("On which day of the week can I not visit the store at all?", "closed every Monday"),
    ("Where should I send a written grievance?", "help@marigold-bikes.example"),
    ("What is the charge for having my fixed bike brought to my house?", "seven euros"),
]
NOT_IN_DOCUMENT = "What is the starting salary for a newly hired employee?"
QUESTIONS = [question for question, _ in IN_DOCUMENT] + [NOT_IN_DOCUMENT]


@dataclass
class Result:
    question: str
    hits: list[SearchHit]
    answer: str


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep document text on this machine even if LangSmith tracing is configured."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


def run_flow(pdf: Path, questions: list[str]) -> tuple[list[Chunk], list[Result]]:
    """load -> chunk -> embed -> store -> search -> answer, for each question."""
    chunker = RecursiveChunker(ChunkSettings(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP))
    chunks = chunk_pdf(load_pdf(pdf), chunker)
    embeddings = OllamaEmbeddings(model=EMBEDDINGS)
    llm = ChatOllama(model=LLM, temperature=0, num_ctx=4096, num_predict=256)
    store = ChromaStore()
    try:
        documents = [f"search_document: {chunk.text}" for chunk in chunks]
        store.add(chunks, embeddings.embed_documents(documents))
        results = []
        for question in questions:
            hits = store.search(embeddings.embed_query(f"search_query: {question}"), k=TOP_K)
            context = "\n\n".join(hit.chunk.text for hit in hits)
            reply = llm.invoke(PROMPT.format(context=context, question=question))
            results.append(Result(question, hits, str(reply.content).strip()))
    except Exception as exc:
        pytest.fail(
            f"Ollama call failed: {exc}\nIs Ollama running, and are '{LLM}' and "
            f"'{EMBEDDINGS}' installed (ollama pull <name>)?",
            pytrace=False,
        )
    return chunks, results


def print_report(pdf: Path, chunks: list[Chunk], results: list[Result]) -> None:
    print(f"\n\n{pdf.name}: {len(chunks)} chunks, top_k={TOP_K}\n")
    print(f"{'#':<3}{'score':<8}{'page':<6}question / top chunk")
    print("-" * 100)
    for number, result in enumerate(results, start=1):
        top = result.hits[0]
        print(f"{number:<3}{top.score:<8.4f}{top.chunk.page:<6}{result.question}")
        print(f"{'':<17}> {' '.join(top.chunk.text.split())[:80]}...")
    print("\nScores of all retrieved chunks:")
    for number, result in enumerate(results, start=1):
        scores = ", ".join(f"{h.score:.4f} (page {h.chunk.page})" for h in result.hits)
        print(f"{number:<3}{scores}")
    print(f"\nAnswers from {LLM} (not asserted):")
    for number, result in enumerate(results, start=1):
        print(f"{number:<3}{result.question}\n   {' '.join(result.answer.split())}")


def answer_rank(hits: list[SearchHit], marker: str) -> int | None:
    """1-based position of the first hit containing the marker, or None."""
    for rank, hit in enumerate(hits, start=1):
        if marker.casefold() in " ".join(hit.chunk.text.split()).casefold():
            return rank
    return None


def test_semantic_search_finds_the_answers() -> None:
    chunks, results = run_flow(SMOKE_PDF, QUESTIONS)
    print_report(SMOKE_PDF, chunks, results)
    ranks = [
        answer_rank(result.hits, marker)
        for result, (_, marker) in zip(results, IN_DOCUMENT, strict=False)
    ]
    print(f"\nRank of the answer chunk for questions 1-4: {ranks}")

    # With top_k chunks or fewer, every search would trivially contain the answer.
    assert len(chunks) > TOP_K
    missed = [q for (q, _), rank in zip(IN_DOCUMENT, ranks, strict=True) if rank is None]
    assert not missed, f"answer chunk not in the top {TOP_K}: {missed}"
    *inside, outside = [result.hits[0].score for result in results]
    assert outside < min(inside), f"off-document {outside:.4f} >= in-document {min(inside):.4f}"


def test_own_pdf() -> None:
    path = os.environ.get("SMOKE_PDF")
    if not path:
        pytest.skip("set SMOKE_PDF to try your own PDF")
    questions = QUESTIONS
    if questions_file := os.environ.get("SMOKE_QUESTIONS"):
        lines = Path(questions_file).read_text(encoding="utf-8").splitlines()
        questions = [line.strip() for line in lines if line.strip()]

    chunks, results = run_flow(Path(path), questions)
    print_report(Path(path), chunks, results)
