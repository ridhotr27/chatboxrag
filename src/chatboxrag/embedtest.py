"""The embedding test of ``recommend(test_embeddings=True)``.

The chat model writes one question for each of a few passages of the stored text. Every
embedding model then searches the same small index (the passages and other chunks) for
the same questions, and is scored by how often each question finds its own passage.
Nothing of the user's index, settings or models is changed.
"""

import logging
import random
import re
import sys
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langsmith import tracing_context

from chatboxrag.chunking import Chunk
from chatboxrag.evaluate import content_words, normalize
from chatboxrag.graph import candidate_count
from chatboxrag.ingest import ProgressCallback, embed_chunks
from chatboxrag.prompts import is_refusal
from chatboxrag.recommend import (
    COPIED_MIN_WORDS,
    COPIED_RUN_WORDS,
    COPIED_SHARE,
    EMBED_TEST_DISTRACTORS,
    EMBED_TEST_MIN_CHARS,
    EMBED_TEST_SEED,
    MIN_TEST_QUESTIONS,
    QUESTION_MAX_WORDS,
    close_margin,
    embed_test_seconds,
    page_language,
)
from chatboxrag.store import ChromaStore, VectorStore
from chatboxrag.types import EmbeddingScore, EmbeddingTest

logger = logging.getLogger(__name__)

QUESTION_RULE = (
    "Write one question that a reader can answer from the passage below. Write it in "
    "{language}. You may use its key terms (names, technical terms, numbers), but do not "
    "copy whole sentences. Reply with the question only."
)
# Without a named language some models (qwen2.5) answer English text in Chinese.
_LANGUAGE_NAMES = {"en": "English", "id": "Indonesian"}
DROP_REASONS = ("empty", "too long", "refusal", "copied", "wrong language")
_PASSAGE_TAG = re.compile(r"<(/?)(passage)>", re.IGNORECASE)
_LABEL = re.compile(r"^\s*(question|q)\s*[:.)-]\s*", re.IGNORECASE)
_QUOTES = "\"'\u201c\u201d\u2018\u2019`"
_WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class Unit:
    """What one search result counts as: a chunk, or a parent with its children.

    Attributes:
        id: The chunk ID, or the parent ID.
        file_hash: Its document.
        file: Its file name.
        page: Its first page.
        text: The text a question is written from (the parent's for ``parent_child``).
        chunks: What is embedded for it.
    """

    id: str
    file_hash: str
    file: str
    page: int
    text: str
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class TestQuestion:
    """A kept question and the unit it was written for."""

    question: str
    unit: Unit
    overlap: float


@dataclass(frozen=True)
class Candidate:
    """An embedding model to test.

    Attributes:
        label: How it is shown, such as ``"ollama:bge-m3"``.
        name: The model name in Ollama; ``None`` for a ready-made object.
        embeddings: The model.
        in_use: Whether it is the one that is set now.
    """

    label: str
    name: str | None
    embeddings: Embeddings
    in_use: bool


def units_of(groups: Sequence[Sequence[Chunk]]) -> list[list[Unit]]:
    """The units of each document, in order. Children of one parent form one unit."""
    out = []
    for chunks in groups:
        units: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            units.setdefault(chunk.id if chunk.parent is None else chunk.parent.id, []).append(
                chunk
            )
        doc = []
        for key, members in units.items():
            first, parent = members[0], members[0].parent
            doc.append(
                Unit(
                    id=key,
                    file_hash=first.file_hash,
                    file=first.file,
                    page=first.page if parent is None else parent.page,
                    text=first.text if parent is None else parent.text,
                    chunks=tuple(members),
                )
            )
        out.append(doc)
    return out


def sample_units(
    documents: Sequence[Sequence[Unit]],
    sample: int,
    *,
    seed: int = EMBED_TEST_SEED,
    min_chars: int = EMBED_TEST_MIN_CHARS,
) -> list[Unit]:
    """Pick ``sample`` units of at least ``min_chars`` characters, spread over the documents.

    The documents are visited in a shuffled order, one unit from each in turn, so a large
    document does not take every place. The same seed gives the same units.
    """
    rng = random.Random(seed)
    pools = [[unit for unit in units if len(unit.text) >= min_chars] for units in documents]
    for pool in pools:
        rng.shuffle(pool)
    order = list(range(len(pools)))
    rng.shuffle(order)
    picked: list[Unit] = []
    while len(picked) < sample and any(pools):
        for number in order:
            if pools[number] and len(picked) < sample:
                picked.append(pools[number].pop())
    return picked


def distractors(
    documents: Sequence[Sequence[Unit]],
    picked: Sequence[Unit],
    count: int = EMBED_TEST_DISTRACTORS,
    *,
    seed: int = EMBED_TEST_SEED,
) -> list[Unit]:
    """Other units searched with the picked ones: their own documents first, then the rest."""
    rng = random.Random(seed + 1)
    chosen = {unit.id for unit in picked}
    near = {unit.file_hash for unit in picked}
    same: list[Unit] = []
    other: list[Unit] = []
    for units in documents:
        for unit in units:
            if unit.id not in chosen:
                (same if unit.file_hash in near else other).append(unit)
    rng.shuffle(same)
    rng.shuffle(other)
    return (same + other)[:count]


def question_prompt(passage: str) -> str:
    """The prompt that asks for one question; the passage cannot close its tags.

    The language is named when the passage is clearly English or Indonesian.
    """
    language = _LANGUAGE_NAMES.get(page_language(passage) or "", "the language of the passage")
    text = _PASSAGE_TAG.sub(r"[\1\2]", passage)
    rule = QUESTION_RULE.format(language=language)
    return f"{rule}\n\n<passage>\n{text}\n</passage>\n\nQuestion:"


def main_script(text: str) -> str | None:
    """The writing system of most letters (``"LATIN"``, ``"CJK"``, ...); ``None`` without any."""
    counts: dict[str, int] = {}
    for char in text:
        if char.isalpha():
            name = unicodedata.name(char, "")
            script = (
                "CJK" if name.startswith(("CJK", "HIRAGANA", "KATAKANA")) else name.split(" ")[0]
            )
            counts[script] = counts.get(script, 0) + 1
    return max(counts, key=counts.__getitem__) if counts else None


def clean_question(reply: str) -> str:
    """The question in a reply: without thinking, a "Question:" label or quotes."""
    text = reply.rpartition("</think>")[2]
    text = " ".join(text.split())
    text = _LABEL.sub("", text).strip()
    if len(text) >= 2 and text[0] in _QUOTES and text[-1] in _QUOTES:
        text = text[1:-1].strip()
    return text


def word_overlap(question: str, passage: str) -> float:
    """Share of the question's content words that are in the passage."""
    asked = content_words(normalize(question))
    if not asked:
        return 0.0
    return len(asked & set(_WORD.findall(normalize(passage)))) / len(asked)


def drop_reason(question: str, passage: str) -> str | None:
    """Why a question is not used, or ``None`` when it is fine."""
    words = _WORD.findall(normalize(question))
    if not words:
        return "empty"
    if len(words) > QUESTION_MAX_WORDS:
        return "too long"
    if is_refusal(question):
        return "refusal"
    if main_script(question) != main_script(passage):
        return "wrong language"
    text = _WORD.findall(normalize(passage))
    runs = {tuple(text[i : i + COPIED_RUN_WORDS]) for i in range(len(text) - COPIED_RUN_WORDS + 1)}
    if any(
        tuple(words[i : i + COPIED_RUN_WORDS]) in runs
        for i in range(len(words) - COPIED_RUN_WORDS + 1)
    ):
        return "copied"
    asked = content_words(normalize(question))
    if len(asked) >= COPIED_MIN_WORDS and word_overlap(question, passage) >= COPIED_SHARE:
        return "copied"
    return None


def write_questions(
    units: Sequence[Unit],
    llm: BaseChatModel,
    *,
    step: Callable[[], None] | None = None,
) -> tuple[list[TestQuestion], dict[str, int]]:
    """Ask the chat model for one question per unit; keep the good ones."""
    kept = []
    dropped = dict.fromkeys(DROP_REASONS, 0)
    for unit in units:
        with tracing_context(enabled=False):
            reply = llm.invoke(question_prompt(unit.text))
        question = clean_question(str(reply.text))
        reason = drop_reason(question, unit.text)
        if reason is None:
            kept.append(TestQuestion(question, unit, word_overlap(question, unit.text)))
        else:
            dropped[reason] += 1
        if step is not None:
            step()
    return kept, dropped


def ranked_ids(store: VectorStore, embeddings: Embeddings, question: str, k: int) -> list[str]:
    """The IDs of the ``k`` best units for a question; parents are grouped as in search."""
    vector = embeddings.embed_query(question)
    if not store.has_parents():
        return [hit.chunk.id for hit in store.search(vector, k=k)]
    best: dict[str, None] = {}
    for hit in store.search(vector, k=candidate_count(k)):
        best.setdefault(hit.chunk.id if hit.chunk.parent is None else hit.chunk.parent.id)
    return list(best)[:k]


def score_model(
    candidate: Candidate,
    units: Sequence[Unit],
    questions: Sequence[TestQuestion],
    k: int,
    *,
    progress: ProgressCallback | None = None,
) -> EmbeddingScore:
    """Build a temporary index of ``units`` with one model, search every question, delete it."""
    started = time.perf_counter()
    store = ChromaStore()
    try:
        chunks = [chunk for unit in units for chunk in unit.chunks]
        vectors = embed_chunks(candidate.embeddings, [chunks], progress=progress)[0]
        store.add(chunks, vectors)
        first = within = 0
        for item in questions:
            found = ranked_ids(store, candidate.embeddings, item.question, k)
            first += bool(found) and found[0] == item.unit.id
            within += item.unit.id in found
    finally:
        store.close()
    return EmbeddingScore(
        model=candidate.label,
        in_use=candidate.in_use,
        hit_at_1=first,
        hit_at_k=within,
        k=k,
        questions=len(questions),
        seconds=time.perf_counter() - started,
    )


def rank_scores(scores: Sequence[EmbeddingScore]) -> list[EmbeddingScore]:
    """Best first: hit@k, then hit@1, then the faster model.

    A model is marked close to the one above when both gaps are at most about 10% of the
    questions (``close_margin``): the synthetic questions exaggerate differences.
    """
    ordered = sorted(scores, key=lambda s: (-s.hit_at_k, -s.hit_at_1, s.seconds))
    out = []
    for rank, score in enumerate(ordered):
        above = ordered[rank - 1] if rank else None
        margin = close_margin(score.questions)
        close = above is not None and (
            above.hit_at_k - score.hit_at_k <= margin
            and abs(above.hit_at_1 - score.hit_at_1) <= margin
        )
        out.append(replace(score, close_to=rank if close else None))
    return out


class StderrTestProgress:
    """Progress of the embedding test on stderr: the plan, then every tenth part."""

    def __init__(self) -> None:
        """Nothing shown yet."""
        self._last = -1

    def start(self, text: str) -> None:
        """Show the plan and the estimate."""
        sys.stderr.write(text + "\n")
        sys.stderr.flush()

    def __call__(self, done: int, total: int) -> None:
        """Show ``done`` of ``total`` steps (questions to write, then chunks to embed)."""
        if total <= 0:
            return
        percent = 100 * done // total
        if done >= total or percent // 10 > self._last:
            self._last = percent // 10
            sys.stderr.write(f"embedding test {done}/{total} steps ({percent}%)\n")
            sys.stderr.flush()


def run_embedding_test(
    groups: Sequence[Sequence[Chunk]],
    candidates: Sequence[Candidate],
    llm: BaseChatModel,
    *,
    chat_model: str,
    chunking: str,
    sample: int,
    k: int,
    progress: ProgressCallback | None = None,
    printer: StderrTestProgress | None = None,
) -> EmbeddingTest:
    """Write questions from the text, then score every candidate on the same index.

    ``progress(0, total)`` comes before any work; if it raises, the test stops and every
    temporary index is deleted.
    """
    documents = units_of(groups)
    picked = sample_units(documents, sample)
    units = picked + distractors(documents, picked)
    chunks = sum(len(unit.chunks) for unit in units)
    total = len(picked) + chunks * len(candidates)
    seconds = embed_test_seconds([c.name for c in candidates], chunks, len(picked))
    plan = (
        f"embedding test: {len(picked)} questions to write with {chat_model}, then "
        f"{len(candidates)} model(s) x {chunks} chunks; about {_minutes(seconds)} on a GPU "
        "(rough; a CPU is several times slower)"
    )
    logger.info(plan)
    if printer is not None:
        printer.start(plan)
    done = 0

    def advance(steps: int = 1) -> None:
        nonlocal done
        done += steps
        if progress is not None:
            progress(done, total)

    if progress is not None:
        progress(0, total)  # raising here cancels before any work
    questions, dropped = write_questions(picked, llm, step=advance)
    scores = []
    for candidate in candidates:
        offset = done

        def report(embedded: int, _total: int, offset: int = offset) -> None:
            if progress is not None:
                progress(offset + embedded, total)

        scores.append(score_model(candidate, units, questions, k, progress=report))
        done = offset + chunks
    ranked = len(questions) >= MIN_TEST_QUESTIONS
    overlap = sum(q.overlap for q in questions) / len(questions) if questions else 0.0
    return EmbeddingTest(
        scores=rank_scores(scores) if ranked else list(scores),
        questions=[(q.question, q.unit.file, q.unit.page) for q in questions],
        passages=len(picked),
        dropped=dropped,
        word_overlap=overlap,
        index_chunks=len(units),
        chat_model=chat_model,
        chunking=chunking,
        ranked=ranked,
        close_margin=close_margin(len(questions)),
    )


def _minutes(seconds: float) -> str:
    return "1 min" if seconds < 90 else f"{seconds / 60:.0f} min"
