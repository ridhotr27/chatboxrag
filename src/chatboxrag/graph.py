"""LangGraph query flow: retrieve, route, generate, no_answer.

The models are passed in through the LangChain interfaces, so this module knows
nothing about Ollama. Run the graph only through ``answer_question`` or
``stream_answer``, which keep LangSmith tracing off.
"""

import warnings
from collections.abc import Generator, Sequence
from typing import Any, Literal, TypedDict, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from chatboxrag.prompts import build_prompt
from chatboxrag.store import SearchHit, VectorStore
from chatboxrag.types import Answer, AnswerStream, Source

NO_ANSWER_TEXT = "I don't know based on the document."
# Upper limit on children searched per question with parent_child.
MAX_CANDIDATES = 100


class _State(TypedDict):
    question: str
    files: list[str] | None
    rules: list[str]
    template: str | None
    sources: list[Source]
    answer: Answer


QueryGraph = CompiledStateGraph[_State, None, _State, _State]


EMPTY_ANSWER_WARNING = (
    "the model returned an empty answer. A thinking model may have used all of max_tokens "
    "on thinking: raise max_tokens, or turn thinking off (for a ChatOllama object: "
    "reasoning=False)."
)


def warn_empty_answer() -> None:
    """Warn that the model wrote no answer text."""
    warnings.warn(EMPTY_ANSWER_WARNING, UserWarning, stacklevel=2)


def candidate_count(k: int) -> int:
    """Children searched for ``k`` parents: enough for several hits per parent."""
    return min(max(3 * k, 10), MAX_CANDIDATES)


def retrieve_sources(
    store: VectorStore,
    embeddings: Embeddings,
    question: str,
    *,
    k: int,
    files: Sequence[str] | None = None,
) -> list[Source]:
    """Embed the question and return the closest chunks, best first.

    With ``parent_child``, children are searched and grouped by parent: ``k`` counts
    parents, and each parent has the score of its best child.
    """
    vector = embeddings.embed_query(question)
    if not store.has_parents():
        return [
            Source(hit.chunk.file, hit.chunk.page, hit.chunk.text, hit.score, hit.chunk.page_end)
            for hit in store.search(vector, k=k, files=files)
        ]

    # Hits arrive best first, so the first hit of each parent is its best child.
    best: dict[str, SearchHit] = {}
    for hit in store.search(vector, k=candidate_count(k), files=files):
        key = hit.chunk.id if hit.chunk.parent is None else hit.chunk.parent.id
        best.setdefault(key, hit)
    sources = []
    for hit in list(best.values())[:k]:
        parent = hit.chunk.parent
        page, page_end = (
            (hit.chunk.page, hit.chunk.page_end)
            if parent is None
            else (parent.page, parent.page_end)
        )
        sources.append(
            Source(
                file=hit.chunk.file,
                page=page,
                text=hit.chunk.text,
                score=hit.score,
                page_end=page_end,
                matched_text=None if parent is None else hit.chunk.embed_text,
            )
        )
    return sources


def select_sources(
    store: VectorStore,
    embeddings: Embeddings,
    question: str,
    *,
    k: int,
    files: Sequence[str] | None = None,
    min_score: float | None = None,
) -> list[Source]:
    """The chunks the model is given; empty when the best score is below ``min_score``."""
    sources = retrieve_sources(store, embeddings, question, k=k, files=files)
    # Decided by counts and scores only, never by what a model says.
    if sources and min_score is not None and sources[0].score < min_score:
        return []
    return sources


def build_graph(
    store: VectorStore,
    embeddings: Embeddings,
    llm: BaseChatModel,
    *,
    top_k: int = 4,
    min_score: float | None = None,
) -> QueryGraph:
    """Build the query graph for one set of models and settings.

    Args:
        store: Where the chunks are searched.
        embeddings: Must be the model that embedded the stored chunks.
        llm: Chat model that writes the answer.
        top_k: Number of chunks to retrieve.
        min_score: If set and the best score is below it, the model is not called.

    The prompt rules and template come with each question, in the graph state.
    """

    def retrieve(state: _State) -> dict[str, list[Source]]:
        sources = select_sources(
            store, embeddings, state["question"], k=top_k, files=state["files"], min_score=min_score
        )
        return {"sources": sources}

    def route(state: _State) -> Literal["generate", "no_answer"]:
        return "generate" if state["sources"] else "no_answer"

    def generate(state: _State) -> dict[str, Answer]:
        sources = state["sources"]
        prompt = build_prompt(state["question"], sources, state["rules"], state["template"])
        reply = llm.invoke(prompt)
        text = str(reply.text).strip()
        if not text:
            warn_empty_answer()
        return {"answer": Answer(text=text, sources=sources)}

    def no_answer(state: _State) -> dict[str, Answer]:
        return {"answer": Answer(text=NO_ANSWER_TEXT, sources=[])}

    builder = StateGraph(_State)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("no_answer", no_answer)
    builder.add_edge(START, "retrieve")
    builder.add_conditional_edges("retrieve", route)
    builder.add_edge("generate", END)
    builder.add_edge("no_answer", END)
    return builder.compile()


def answer_question(
    graph: QueryGraph,
    question: str,
    files: Sequence[str] | None = None,
    *,
    rules: Sequence[str] = (),
    template: str | None = None,
) -> Answer:
    """Run the graph for one question, with LangSmith tracing disabled.

    Args:
        graph: A graph from ``build_graph``.
        question: The user's question.
        files: Only search these file names; ``None`` searches everything.
        rules: Validated prompt rules, in order.
        template: A checked custom template; ``None`` uses the built-in prompt.
    """
    # Applies to this call only; the user's environment and own tracing are untouched.
    with tracing_context(enabled=False):
        result = graph.invoke(_initial_state(question, files, rules, template))
    answer: Answer = result["answer"]
    return answer


def stream_answer(
    graph: QueryGraph,
    question: str,
    files: Sequence[str] | None = None,
    *,
    rules: Sequence[str] = (),
    template: str | None = None,
) -> AnswerStream:
    """Like ``answer_question``, but return the answer text piece by piece.

    Retrieval happens during this call, so its errors are raised here and the
    sources are known immediately. The model runs while the stream is iterated.
    """
    events = cast(
        "Generator[tuple[str, Any]]",
        graph.stream(
            _initial_state(question, files, rules, template), stream_mode=["messages", "updates"]
        ),
    )
    with tracing_context(enabled=False):
        # The first event is always the update from the retrieve node.
        _, update = next(events)
    return AnswerStream(update["retrieve"]["sources"], _text_pieces(events))


def _initial_state(
    question: str, files: Sequence[str] | None, rules: Sequence[str], template: str | None
) -> _State:
    return {
        "question": question,
        "files": None if files is None else list(files),
        "rules": list(rules),
        "template": template,
        "sources": [],
        "answer": Answer(text="", sources=[]),
    }


def _text_pieces(events: Generator[tuple[str, Any]]) -> Generator[str]:
    """Turn graph events into answer text, trimmed the same way as ``ask``."""
    started = False
    held_back = ""  # trailing whitespace, only emitted if more text follows
    try:
        while True:
            # Enter the context for each step only. A ``with`` around ``yield``
            # would leave tracing switched off in the caller's code.
            with tracing_context(enabled=False):
                event = next(events, None)
            if event is None:
                return

            mode, payload = event
            if mode == "messages":
                message, metadata = payload
                if metadata.get("langgraph_node") != "generate":
                    continue
                piece = str(message.text)
            elif "no_answer" in payload:
                piece = payload["no_answer"]["answer"].text
            else:
                continue

            piece = held_back + piece if started else piece.lstrip()
            text = piece.rstrip()
            held_back = piece[len(text) :]
            if text:
                started = True
                yield text
    finally:
        with tracing_context(enabled=False):
            events.close()
