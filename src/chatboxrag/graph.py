"""LangGraph query flow: retrieve, route, generate, no_answer.

The models are passed in through the LangChain interfaces, so this module knows
nothing about Ollama. Run the graph only through ``answer_question`` or
``stream_answer``, which keep LangSmith tracing off.
"""

import string
from collections.abc import Generator, Sequence
from typing import Any, Literal, TypedDict, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from chatboxrag.config import DEFAULT_PROMPT
from chatboxrag.errors import ConfigError
from chatboxrag.store import VectorStore
from chatboxrag.types import Answer, AnswerStream, Source

NO_ANSWER_TEXT = "I don't know based on the document."

# Task prefix that nomic-embed-text expects in front of questions.
DEFAULT_QUERY_PREFIX = "search_query: "


class _State(TypedDict):
    question: str
    files: list[str] | None
    sources: list[Source]
    answer: Answer


QueryGraph = CompiledStateGraph[_State, None, _State, _State]


def retrieve_sources(
    store: VectorStore,
    embeddings: Embeddings,
    question: str,
    *,
    k: int,
    files: Sequence[str] | None = None,
    query_prefix: str = DEFAULT_QUERY_PREFIX,
) -> list[Source]:
    """Embed the question and return the closest chunks, best first."""
    vector = embeddings.embed_query(query_prefix + question)
    return [
        Source(hit.chunk.file, hit.chunk.page, hit.chunk.text, hit.score)
        for hit in store.search(vector, k=k, files=files)
    ]


def build_graph(
    store: VectorStore,
    embeddings: Embeddings,
    llm: BaseChatModel,
    *,
    top_k: int = 3,
    min_score: float | None = None,
    prompt_template: str = DEFAULT_PROMPT,
    query_prefix: str = DEFAULT_QUERY_PREFIX,
) -> QueryGraph:
    """Build the query graph for one set of models and settings.

    Args:
        store: Where the chunks are searched.
        embeddings: Must be the model that embedded the stored chunks.
        llm: Chat model that writes the answer.
        top_k: Number of chunks to retrieve.
        min_score: If set and the best score is below it, the model is not called.
        prompt_template: Must use exactly the ``{context}`` and ``{question}`` fields.
        query_prefix: Text put in front of the question before embedding it.

    Raises:
        ConfigError: The prompt template is invalid.
    """
    _check_template(prompt_template)

    def retrieve(state: _State) -> dict[str, list[Source]]:
        sources = retrieve_sources(
            store,
            embeddings,
            state["question"],
            k=top_k,
            files=state["files"],
            query_prefix=query_prefix,
        )
        # Decided by counts and scores only, never by what a model says.
        if sources and min_score is not None and sources[0].score < min_score:
            sources = []
        return {"sources": sources}

    def route(state: _State) -> Literal["generate", "no_answer"]:
        return "generate" if state["sources"] else "no_answer"

    def generate(state: _State) -> dict[str, Answer]:
        sources = state["sources"]
        # Values passed to format() are not re-parsed, so braces in PDF text are inert.
        prompt = prompt_template.format(
            context="\n\n".join(source.text for source in sources),
            question=state["question"],
        )
        reply = llm.invoke(prompt)
        return {"answer": Answer(text=str(reply.text).strip(), sources=sources)}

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


def answer_question(graph: QueryGraph, question: str, files: Sequence[str] | None = None) -> Answer:
    """Run the graph for one question, with LangSmith tracing disabled.

    Args:
        graph: A graph from ``build_graph``.
        question: The user's question.
        files: Only search these file names; ``None`` searches everything.
    """
    # Applies to this call only; the user's environment and own tracing are untouched.
    with tracing_context(enabled=False):
        result = graph.invoke(_initial_state(question, files))
    answer: Answer = result["answer"]
    return answer


def stream_answer(
    graph: QueryGraph, question: str, files: Sequence[str] | None = None
) -> AnswerStream:
    """Like ``answer_question``, but return the answer text piece by piece.

    Retrieval happens during this call, so its errors are raised here and the
    sources are known immediately. The model runs while the stream is iterated.
    """
    events = cast(
        "Generator[tuple[str, Any]]",
        graph.stream(_initial_state(question, files), stream_mode=["messages", "updates"]),
    )
    with tracing_context(enabled=False):
        # The first event is always the update from the retrieve node.
        _, update = next(events)
    return AnswerStream(update["retrieve"]["sources"], _text_pieces(events))


def _initial_state(question: str, files: Sequence[str] | None) -> _State:
    return {
        "question": question,
        "files": None if files is None else list(files),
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


def _check_template(template: str) -> None:
    """Require the two plain fields ``{context}`` and ``{question}`` and no others."""
    message = "prompt_template must use the {context} and {question} fields and no others"
    try:
        parts = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ConfigError(f"{message}; write literal braces as {{{{ and }}}}.") from exc

    fields = [(name, spec, conversion) for _, name, spec, conversion in parts if name is not None]
    names = {name for name, _, _ in fields}
    if names != {"context", "question"} or any(spec or conv for _, spec, conv in fields):
        raise ConfigError(f"{message}; write literal braces as {{{{ and }}}}.")
