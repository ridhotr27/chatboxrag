"""Prompt assembly from plain-text rules. Pure functions, no models.

Users write rules, never placeholders. Retrieved text always sits inside
``<context></context>``, and braces in rules, questions or PDF text are never
treated as fields.
"""

import math
import re
import string
import unicodedata
import warnings
from collections.abc import Sequence

from chatboxrag.errors import ConfigError
from chatboxrag.recommend import HISTORY_QUESTION_CHARS
from chatboxrag.types import Source, Turn

BASE_RULE = "Use only the context below. If the answer is not there, say you don't know."
MAX_RULES = 5
NO_ANSWER_TEXT = "I don't know based on the document."
HISTORY_RULE = "The earlier conversation is below. Use it only to understand the question."
REWRITE_RULE = (
    "Rewrite the last question so it can be understood without the conversation. "
    "Return only the question."
)
REWRITE_EXAMPLE = "How much does a hotel room in Paris with breakfast cost?"
_REWRITE_SAMPLE = (
    "Example:\nEarlier question: How much does a hotel room in Paris cost?\n"
    f"Last question: and with breakfast?\nQuestion: {REWRITE_EXAMPLE}"
)
# A rewrite may be this much longer than the question, but short follow-ups ("and in 2023?")
# need room to be spelled out.
REWRITE_GROWTH = 4
REWRITE_MIN_LIMIT = 200
REWRITE_MAX_CHARS = 500

PROMPT_PRESETS: dict[str, list[str]] = {
    "strict": [
        "Answer only from the context; do not use outside knowledge.",
        "If the context does not contain the answer, reply exactly: "
        "I don't know based on the document.",
    ],
    "concise": ["Keep the answer short: one to three sentences."],
    "same_language": ["Answer in the same language as the question."],
    "quote_first": [
        "First quote the sentence from the context that supports the answer, then give the answer."
    ],
    "extract": [
        "Reply only with the requested value (a name, number or date), with no extra words."
    ],
}

_TAG = re.compile(r"<(/?)context>", re.IGNORECASE)
_ANY_TAG = re.compile(r"<(/?)(context|history)>", re.IGNORECASE)
_END_MARKS = re.compile(r"[^\w)\]%+#]+$")  # keeps the end of "C++", "C#", "50%" and "(x)"
_QUOTES = {'"': '"', "'": "'", "\u201c": "\u201d"}

# Phrases that mean the reply says it does not know (looked for in its first sentence).
_REFUSALS = (
    "i don't know",
    "i do not know",
    "not mentioned",
    "does not mention",
    "doesn't mention",
    "not provided",
    "does not provide",
    "doesn't provide",
    "no information",
    "not specified",
    "does not specify",
    "doesn't specify",
    "cannot find",
    "can't find",
    "could not find",
    "cannot answer",
    "can't answer",
    "cannot be determined",
    "not stated",
    "does not state",
    "doesn't state",
    "does not contain",
    "doesn't contain",
    "not contain",
    "unable to",
    "not enough information",
    "no mention",
    "not explicitly",  # "does not explicitly state ..."
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def validate_rule(rule: object) -> str:
    """Return the rule without surrounding whitespace.

    Raises:
        ConfigError: The rule is not text, is empty, or contains a context tag.
    """
    if not isinstance(rule, str):
        raise ConfigError(f"a prompt rule must be text, got {type(rule).__name__}.")
    text = rule.strip()
    if not text:
        raise ConfigError("a prompt rule must not be empty.")
    if _TAG.search(text):
        raise ConfigError("a prompt rule must not contain <context> or </context>.")
    return text


def normalize_rules(prompts: str | Sequence[str] | None) -> list[str]:
    """Validate a ``prompts`` argument; a single string is one rule."""
    if prompts is None:
        return []
    items: Sequence[object] = [prompts] if isinstance(prompts, str) else prompts
    if not isinstance(items, Sequence):
        raise ConfigError("prompts must be a rule or a list of rules.")
    return [validate_rule(rule) for rule in items]


def preset_rules(name: str) -> list[str]:
    """The validated rules of a preset.

    Raises:
        ConfigError: No preset has this name.
    """
    if name not in PROMPT_PRESETS:
        raise ConfigError(
            f"unknown prompt preset {name!r}; choose from: {', '.join(sorted(PROMPT_PRESETS))}."
        )
    return normalize_rules(PROMPT_PRESETS[name])


def check_template(template: str) -> None:
    """Require the two plain fields ``{context}`` and ``{question}`` and no others.

    Raises:
        ConfigError: The template is not text or has other or missing fields.
    """
    message = "prompt_template must use the {context} and {question} fields and no others"
    if not isinstance(template, str):
        raise ConfigError(f"{message}; got {type(template).__name__}.")
    try:
        parts = list(string.Formatter().parse(template))
    except ValueError as exc:
        raise ConfigError(f"{message}; write literal braces as {{{{ and }}}}.") from exc

    fields = [(name, spec, conversion) for _, name, spec, conversion in parts if name is not None]
    names = {name for name, _, _ in fields}
    if names != {"context", "question"} or any(spec or conv for _, spec, conv in fields):
        raise ConfigError(f"{message}; write literal braces as {{{{ and }}}}.")


def fence(sources: Sequence[Source], *, with_history: bool = False) -> str:
    """Chunks, best first, inside ``<context>`` tags that the text cannot close.

    ``with_history``: the prompt also has a ``<history>`` block, which the text must not fake.
    """
    texts = [source.text for source in sources]
    cleaned = [_escape(t) if with_history else _TAG.sub(r"[\1context]", t) for t in texts]
    body = "\n\n".join(cleaned)
    return f"<context>\n{body}\n</context>"


def _escape(text: str) -> str:
    return _ANY_TAG.sub(r"[\1\2]", text)


def history_pairs(turns: Sequence[Turn], max_tokens: int) -> list[tuple[str, str]]:
    """Earlier questions and answers for the prompt, long ones shortened.

    The limits keep one long (or imported) turn from filling the context. An answer of
    ``max_tokens`` is about 4 characters per token, so normal answers stay whole.
    """

    def short(text: str, limit: int) -> str:
        return text if len(text) <= limit else text[: limit - 3] + "..."

    return [
        (short(turn.question, HISTORY_QUESTION_CHARS), short(turn.answer, max(4 * max_tokens, 4)))
        for turn in turns
    ]


def fence_history(history: Sequence[tuple[str, str]]) -> str:
    """Earlier turns, oldest first, inside ``<history>`` tags that the text cannot close."""
    body = "\n".join(f"Q: {_escape(asked)}\nA: {_escape(answer)}" for asked, answer in history)
    return f"<history>\n{body}\n</history>"


def rewrite_prompt(question: str, history: Sequence[tuple[str, str]]) -> str:
    """Ask for the question in a form that search can use without the conversation."""
    return (
        f"{REWRITE_RULE}\n\n{_REWRITE_SAMPLE}\n\n{fence_history(history)}\n\n"
        f"Last question: {question}\nQuestion:"
    )


def check_rewrite(reply: str, question: str) -> str | None:
    """The rewritten question, or ``None`` if the reply cannot be one."""
    text = reply.strip()
    if len(text) > 1 and _QUOTES.get(text[0]) == text[-1]:
        text = text[1:-1].strip()
    limit = min(REWRITE_MAX_CHARS, max(REWRITE_MIN_LIMIT, REWRITE_GROWTH * len(question)))
    if not text or len(text.splitlines()) > 1 or len(text) > limit or is_refusal(text):
        return None
    if same_question(text, REWRITE_EXAMPLE):  # small models sometimes repeat the example
        return None
    return text


def same_question(one: str, two: str) -> bool:
    """Whether two questions differ only in case, whitespace and punctuation at the end."""

    def plain(text: str) -> str:
        return _END_MARKS.sub("", " ".join(text.split())).casefold()

    return plain(one) == plain(two)


def fallback_search(question: str, history: Sequence[tuple[str, str]]) -> str:
    """Search text without a rewrite: the previous question and this one."""
    return f"{history[-1][0]} {question}"


def build_prompt(
    question: str,
    sources: Sequence[Source],
    rules: Sequence[str],
    template: str | None = None,
    history: Sequence[tuple[str, str]] = (),
) -> str:
    """Assemble the exact prompt sent to the model.

    Args:
        question: The user's question.
        sources: Retrieved chunks, best first.
        rules: Validated user rules, in order.
        template: A checked custom template; ``None`` uses the built-in layout.
        history: Earlier questions and answers from ``history_pairs``, oldest first. Without
            them the prompt is the same as when there is no history at all.
    """
    numbered = "\n".join(f"{number}. {rule}" for number, rule in enumerate(rules, 1))
    context = fence(sources, with_history=bool(history))
    if template is not None:
        # format() does not re-parse the values, so braces in them stay literal.
        body = template.format(context=context, question=question)
        if rules:
            body = f"Follow these rules:\n{numbered}\n\n{body}"
        return f"{fence_history(history)}\n\n{body}" if history else body

    parts = [BASE_RULE]
    if rules:
        parts.append(f"Also follow these rules:\n{numbered}")
    if history:
        parts.append(f"{HISTORY_RULE}\n{fence_history(history)}")
    parts += [context, f"Question: {question}\nAnswer:"]
    return "\n\n".join(parts)


def is_refusal(reply: str) -> bool:
    """Whether a reply says it does not know.

    The package's own sentence matches exactly; other replies match when their first
    sentence holds a phrase such as "not mentioned" or "I don't know".
    """
    text = " ".join(reply.split())
    if not text or text == NO_ANSWER_TEXT:
        return True
    first = _SENTENCE_END.split(text, maxsplit=1)[0]
    first = unicodedata.normalize("NFKC", first).lower().replace("\u2019", "'")
    return any(phrase in first for phrase in _REFUSALS)


def estimate_tokens(text: str) -> int:
    """Cautious token estimate: 3 characters per token."""
    return math.ceil(len(text) / 3)


def warn_if_large(
    rules: Sequence[str], template: str | None, num_ctx: int, stacklevel: int = 3
) -> None:
    """Warn about many rules, or instructions that fill half the context window."""
    if len(rules) > MAX_RULES:
        warnings.warn(
            f"{len(rules)} prompt rules; small models follow {MAX_RULES} or fewer more reliably.",
            UserWarning,
            stacklevel=stacklevel,
        )
    tokens = estimate_tokens(build_prompt("", [], rules, template))
    if tokens > num_ctx / 2:
        warnings.warn(
            f"the prompt without context uses about {tokens} of {num_ctx} context tokens, "
            "leaving little room for the retrieved chunks; shorten the rules or template.",
            UserWarning,
            stacklevel=stacklevel,
        )
