"""LangGraph query flow: rewrite (follow-ups only), retrieve, route, generate, no_answer.

A table question takes query_table and table_answer instead of retrieve and what follows it.
When the source is still open, route_source chooses it, after the rewrite.

The models are passed in through the LangChain interfaces, so this module knows
nothing about Ollama. Run the graph only through ``answer_question`` or
``stream_answer``, which keep LangSmith tracing off.
"""

import logging
import warnings
from collections.abc import Callable, Generator, Sequence
from typing import Any, Literal, TypedDict, cast

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context

from chatboxrag.errors import ModelNotInstalledError, OllamaUnreachableError
from chatboxrag.prompts import (
    NO_ANSWER_TEXT,
    build_prompt,
    check_rewrite,
    fallback_search,
    rewrite_prompt,
    same_question,
)
from chatboxrag.sql import TableReply
from chatboxrag.store import SearchHit, VectorStore
from chatboxrag.types import Answer, AnswerStream, Route, Source

logger = logging.getLogger(__name__)

# Upper limit on children searched per question with parent_child.
MAX_CANDIDATES = 100


# Writes and runs the SQL for a question.
AskTables = Callable[[str], TableReply]
# Chooses documents or tables for a text; ``Route.guessed`` means it could not decide.
ChooseRoute = Callable[[str], Route]
# Asks the model about a text the rules are unsure about.
JudgeRoute = Callable[[str], Route]


class _State(TypedDict):
    question: str
    files: list[str] | None
    rules: list[str]
    template: str | None
    history: list[tuple[str, str]]
    search_question: str | None
    # What became of a follow-up question; only "changed" stands on its own.
    rewrite: Literal["changed", "unchanged", "failed"] | None
    sources: list[Source]
    route: Route | None
    choose_route: ChooseRoute | None
    judge_route: JudgeRoute | None
    ask_tables: AskTables | None
    table_reply: TableReply | None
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
    rewrite_followups: bool = True,
) -> QueryGraph:
    """Build the query graph for one set of models and settings.

    Args:
        store: Where the chunks are searched.
        embeddings: Must be the model that embedded the stored chunks.
        llm: Chat model that writes the answer.
        top_k: Number of chunks to retrieve.
        min_score: If set and the best score is below it, the model is not called.
        rewrite_followups: Let the model rewrite a question that has earlier turns.

    The prompt rules, the template and the earlier turns come with each question, in the
    graph state.
    """

    def start(
        state: _State,
    ) -> Literal["rewrite", "route_source", "retrieve", "query_table"]:
        return "rewrite" if state["history"] else after_rewrite(state)

    def after_rewrite(state: _State) -> Literal["route_source", "retrieve", "query_table"]:
        return "route_source" if state["choose_route"] else find(state)

    def find(state: _State) -> Literal["retrieve", "query_table"]:
        return "query_table" if _from_tables(state["route"]) else "retrieve"

    def rewrite(state: _State) -> dict[str, str]:
        question, history = state["question"], state["history"]
        text, result = None, "failed"
        if rewrite_followups:
            try:
                reply = llm.invoke(rewrite_prompt(question, history))
                text = check_rewrite(str(reply.text), question)
                if text:
                    result = "unchanged" if same_question(text, question) else "changed"
                if result == "unchanged" and not _from_tables(state["route"]):
                    # The earlier question has the words that search needs. SQL is better off
                    # with the question alone: the earlier one would add a second task.
                    text = None
            except (OllamaUnreachableError, ModelNotInstalledError):
                raise  # the answer would fail in the same way
            except Exception as error:  # noqa: BLE001  # a ready model object can raise anything
                logger.info("rewriting the question failed (%s)", type(error).__name__)
            if text is None:
                logger.info("no usable rewrite: using the previous question plus this one")
        return {"search_question": text or fallback_search(question, history), "rewrite": result}

    def route_source(state: _State) -> dict[str, Any]:
        choose, judge = state["choose_route"], state["judge_route"]
        assert choose is not None
        question, searched = state["question"], state["search_question"]
        if searched is None or state["rewrite"] == "changed":
            text = searched or question
        else:
            # The search text also holds the previous question, which can be about something
            # else. It only counts when the question itself says nothing: "and for Bandung?".
            route = choose(question)
            if _from_tables(route) and state["rewrite"] == "unchanged":
                return {"route": route, "search_question": None}
            if not route.guessed:
                return {"route": route}
            text = searched
        route = choose(text)
        return {"route": judge(text) if route.guessed and judge else route}

    def retrieve(state: _State) -> dict[str, list[Source]]:
        question = state["search_question"] or state["question"]
        sources = select_sources(
            store, embeddings, question, k=top_k, files=state["files"], min_score=min_score
        )
        return {"sources": sources}

    def route(state: _State) -> Literal["generate", "no_answer"]:
        return "generate" if state["sources"] else "no_answer"

    def generate(state: _State) -> dict[str, Answer]:
        sources = state["sources"]
        prompt = build_prompt(
            state["question"], sources, state["rules"], state["template"], state["history"]
        )
        reply = llm.invoke(prompt)
        text = str(reply.text).strip()
        if not text:
            warn_empty_answer()
        return {
            "answer": Answer(
                text, sources, search_question=state["search_question"], route=state["route"]
            )
        }

    def no_answer(state: _State) -> dict[str, Answer]:
        return {
            "answer": Answer(
                NO_ANSWER_TEXT,
                [],
                search_question=state["search_question"],
                route=state["route"],
            )
        }

    def query_table(state: _State) -> dict[str, TableReply]:
        ask_tables = state["ask_tables"]
        assert ask_tables is not None
        return {"table_reply": ask_tables(state["search_question"] or state["question"])}

    def table_answer(state: _State) -> dict[str, Answer]:
        reply = state["table_reply"]
        assert reply is not None
        text = reply.text
        if text is None:
            text = str(llm.invoke(reply.prompt(state["rules"])).text).strip()
            if not text:
                warn_empty_answer()
        return {
            "answer": Answer(
                text,
                [],
                search_question=state["search_question"],
                route=state["route"],
                table=reply.result,
            )
        }

    builder = StateGraph(_State)
    builder.add_node("rewrite", rewrite)
    builder.add_node("route_source", route_source)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("no_answer", no_answer)
    builder.add_node("query_table", query_table)
    builder.add_node("table_answer", table_answer)
    builder.add_conditional_edges(START, start)
    builder.add_conditional_edges("rewrite", after_rewrite)
    builder.add_conditional_edges("route_source", find)
    builder.add_edge("query_table", "table_answer")
    builder.add_edge("table_answer", END)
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
    history: Sequence[tuple[str, str]] = (),
    route: Route | None = None,
    choose_route: ChooseRoute | None = None,
    judge_route: JudgeRoute | None = None,
    ask_tables: AskTables | None = None,
) -> Answer:
    """Run the graph for one question, with LangSmith tracing disabled.

    Args:
        graph: A graph from ``build_graph``.
        question: The user's question.
        files: Only search these file names; ``None`` searches everything.
        rules: Validated prompt rules, in order.
        template: A checked custom template; ``None`` uses the built-in prompt.
        history: Earlier questions and answers, oldest first (``prompts.history_pairs``).
        route: Where the answer comes from, if that is known; ``None`` means the documents.
        choose_route: Decides it from the question instead, after a follow-up was rewritten.
        judge_route: Decides when ``choose_route`` cannot; called at most once.
        ask_tables: Answers a table question; ``files`` and ``template`` are then not used.
    """
    # Applies to this call only; the user's environment and own tracing are untouched.
    with tracing_context(enabled=False):
        result = graph.invoke(
            _initial_state(
                question,
                files,
                rules,
                template,
                history,
                route,
                choose_route,
                judge_route,
                ask_tables,
            )
        )
    answer: Answer = result["answer"]
    return answer


def stream_answer(
    graph: QueryGraph,
    question: str,
    files: Sequence[str] | None = None,
    *,
    rules: Sequence[str] = (),
    template: str | None = None,
    history: Sequence[tuple[str, str]] = (),
    route: Route | None = None,
    choose_route: ChooseRoute | None = None,
    judge_route: JudgeRoute | None = None,
    ask_tables: AskTables | None = None,
) -> AnswerStream:
    """Like ``answer_question``, but return the answer text piece by piece.

    The rewrite, routing, retrieval and SQL happen during this call, so their errors are raised
    here and the sources or the table result are known immediately. The model runs while the
    stream is iterated.
    """
    events = cast(
        "Generator[tuple[str, Any]]",
        graph.stream(
            _initial_state(
                question,
                files,
                rules,
                template,
                history,
                route,
                choose_route,
                judge_route,
                ask_tables,
            ),
            stream_mode=["messages", "updates"],
        ),
    )
    with tracing_context(enabled=False):
        # Events of the rewrite and of writing the SQL come first (their text is not for the user).
        search_question = None
        while True:
            mode, update = next(events)
            if mode != "updates":
                continue
            if "query_table" in update or "retrieve" in update:
                break
            for changes in update.values():  # of rewrite and route_source
                search_question = changes.get("search_question", search_question)
                route = changes.get("route", route)
    if "query_table" in update:
        reply: TableReply = update["query_table"]["table_reply"]
        pieces = _text_pieces(events, reply.text)
        return AnswerStream([], pieces, search_question, route, reply.result)
    return AnswerStream(update["retrieve"]["sources"], _text_pieces(events), search_question, route)


def _from_tables(route: Route | None) -> bool:
    return route is not None and route.source == "table"


def _initial_state(
    question: str,
    files: Sequence[str] | None,
    rules: Sequence[str],
    template: str | None,
    history: Sequence[tuple[str, str]],
    route: Route | None,
    choose_route: ChooseRoute | None,
    judge_route: JudgeRoute | None,
    ask_tables: AskTables | None,
) -> _State:
    return {
        "question": question,
        "files": None if files is None else list(files),
        "rules": list(rules),
        "template": template,
        "history": list(history),
        "search_question": None,
        "rewrite": None,
        "sources": [],
        "route": route,
        "choose_route": choose_route,
        "judge_route": judge_route,
        "ask_tables": ask_tables,
        "table_reply": None,
        "answer": Answer(text="", sources=[]),
    }


def _text_pieces(events: Generator[tuple[str, Any]], fixed: str | None = None) -> Generator[str]:
    """Turn graph events into answer text, trimmed the same way as ``ask``.

    ``fixed``: the text of a table answer that no model writes.
    """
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
                if metadata.get("langgraph_node") not in ("generate", "table_answer"):
                    continue
                piece = str(message.text)
            elif "no_answer" in payload:
                piece = payload["no_answer"]["answer"].text
            elif "table_answer" in payload and fixed is not None:
                piece = fixed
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
