"""Prompt assembly from plain-text rules. Pure functions, no models.

Users write rules, never placeholders. Retrieved text always sits inside
``<context></context>``, and braces in rules, questions or PDF text are never
treated as fields.
"""

import math
import re
import string
import warnings
from collections.abc import Sequence

from chatboxrag.errors import ConfigError
from chatboxrag.types import Source

BASE_RULE = "Use only the context below. If the answer is not there, say you don't know."
MAX_RULES = 5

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


def fence(sources: Sequence[Source]) -> str:
    """Chunks, best first, inside ``<context>`` tags that the text cannot close."""
    body = "\n\n".join(_TAG.sub(r"[\1context]", source.text) for source in sources)
    return f"<context>\n{body}\n</context>"


def build_prompt(
    question: str,
    sources: Sequence[Source],
    rules: Sequence[str],
    template: str | None = None,
) -> str:
    """Assemble the exact prompt sent to the model.

    Args:
        question: The user's question.
        sources: Retrieved chunks, best first.
        rules: Validated user rules, in order.
        template: A checked custom template; ``None`` uses the built-in layout.
    """
    numbered = "\n".join(f"{number}. {rule}" for number, rule in enumerate(rules, 1))
    context = fence(sources)
    if template is not None:
        # format() does not re-parse the values, so braces in them stay literal.
        body = template.format(context=context, question=question)
        return f"Follow these rules:\n{numbered}\n\n{body}" if rules else body

    parts = [BASE_RULE]
    if rules:
        parts.append(f"Also follow these rules:\n{numbered}")
    parts += [context, f"Question: {question}\nAnswer:"]
    return "\n\n".join(parts)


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
