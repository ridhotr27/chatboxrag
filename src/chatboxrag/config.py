"""Configuration dataclass and settings."""

import math
from dataclasses import dataclass
from typing import get_args

from chatboxrag.chunking import (
    CHUNK_SIZE,
    CHUNKING,
    GROUP_SIZE,
    JOIN_PAGES,
    METHOD_DEFAULTS,
    OVERLAP_PARAGRAPHS,
    OVERLAP_SENTENCES,
    PARENT_CHUNKING,
    Chunker,
    ChunkSettings,
    check_chunking,
    check_parent_child,
    default_child_overlap,
    default_child_size,
    default_min_chunk_chars,
    default_overlap,
)
from chatboxrag.errors import ConfigError
from chatboxrag.prompts import check_template
from chatboxrag.types import SizeClass

# Hard-coded fallbacks (SPEC §6). Chunking fallbacks live in chunking.py.
TOP_K = 4
TEMPERATURE = 0.0
NUM_CTX = 4096
MAX_TOKENS = 256
KEEP_ALIVE = 1800  # seconds
# Tokens kept for the prompt's own text in the context budget (SPEC §7).
PROMPT_OVERHEAD = 150


@dataclass(frozen=True)
class RAGConfig:
    """Settings chosen by the user. ``None`` means "not set": the fallback is used.

    Attributes:
        chunk_size: Maximum chunk length in characters, in every chunking method.
        chunk_overlap: Characters shared by neighbouring chunks (``recursive``).
        chunking: ``"recursive"``, ``"paragraph"``, ``"paragraph_group"``, another
            registered name, or a ``Chunker`` object.
        join_pages: Join pages before splitting, so a chunk may span pages.
        min_chunk_chars: Paragraphs shorter than this are joined to a neighbour.
        group_size: Paragraphs per chunk for ``paragraph_group``.
        overlap_paragraphs: Paragraphs repeated in the next group.
        overlap_sentences: Sentences repeated when a long paragraph is split.
        child_size: Maximum child length for ``parent_child``.
        child_overlap: Characters shared by neighbouring children (``parent_child``).
        parent_chunking: How ``parent_child`` builds parents: ``"recursive"`` or
            ``"paragraph"``.
        top_k: Number of chunks (for ``parent_child``: parents) given to the model.
        min_score: Minimum similarity (-1 to 1) needed to answer; ``None`` is off.
        temperature: Randomness of the model.
        num_ctx: Context window sent to Ollama.
        max_tokens: Maximum answer length.
        seed: Seed for repeatable output.
        prompt_template: Optional custom template with exactly the ``{context}`` and
            ``{question}`` fields; ``None`` uses the built-in prompt.
        keep_alive: Seconds a model stays loaded after a request; -1 keeps it loaded.
        llm_size_class: Overrides the detected size class of the language model.
    """

    chunk_size: int | None = None
    chunk_overlap: int | None = None
    chunking: str | Chunker | None = None
    join_pages: bool | None = None
    min_chunk_chars: int | None = None
    group_size: int | None = None
    overlap_paragraphs: int | None = None
    overlap_sentences: int | None = None
    child_size: int | None = None
    child_overlap: int | None = None
    parent_chunking: str | None = None
    top_k: int | None = None
    min_score: float | None = None
    temperature: float | None = None
    num_ctx: int | None = None
    max_tokens: int | None = None
    seed: int | None = None
    prompt_template: str | None = None
    keep_alive: int | None = None
    llm_size_class: SizeClass | None = None

    def __post_init__(self) -> None:
        """Reject values that can never work.

        Raises:
            ConfigError: A setting is out of range.
        """
        for name in ("top_k", "num_ctx", "max_tokens"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ConfigError(f"{name} must be positive, got {value}.")
        if self.temperature is not None and self.temperature < 0:
            raise ConfigError(f"temperature must not be negative, got {self.temperature}.")
        if self.min_score is not None and not -1 <= self.min_score <= 1:
            raise ConfigError(f"min_score must be between -1 and 1, got {self.min_score}.")
        if self.keep_alive is not None and (
            not isinstance(self.keep_alive, int) or self.keep_alive < -1
        ):
            raise ConfigError(
                f"keep_alive must be whole seconds, 0 or more, or -1; got {self.keep_alive!r}."
            )
        if self.llm_size_class is not None and self.llm_size_class not in get_args(SizeClass):
            raise ConfigError(
                f"llm_size_class must be one of {', '.join(get_args(SizeClass))}; "
                f"got {self.llm_size_class!r}."
            )
        if self.prompt_template is not None:
            check_template(self.prompt_template)
        if self.chunking is not None:
            check_chunking(self.chunking)
        chunk_settings(self)  # validates the chunking values together


def _method_default(config: RAGConfig, name: str, fallback: int) -> int:
    """A fallback that depends on the chosen method (SPEC §6), else the global one."""
    method = config.chunking if isinstance(config.chunking, str) else None
    return METHOD_DEFAULTS.get(method or "", {}).get(name, fallback)


def chunk_settings(config: RAGConfig) -> ChunkSettings:
    """Resolve the chunking values; unset ones get fallbacks that fit ``chunk_size``.

    Raises:
        ConfigError: A value or combination is invalid.
    """
    size = config.chunk_size
    if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
        raise ConfigError(f"chunk_size must be positive, got {size}.")
    size = _method_default(config, "chunk_size", CHUNK_SIZE) if size is None else size
    c = config
    child = c.child_size
    if child is None:
        child = default_child_size(size)
    child_overlap = c.child_overlap
    if child_overlap is None:
        # A wrong child_size type is reported by ChunkSettings, not here.
        valid = isinstance(child, int) and not isinstance(child, bool)
        child_overlap = default_child_overlap(child) if valid else 0
    # Values are passed on unchanged, so ChunkSettings rejects wrong types.
    settings = ChunkSettings(
        chunk_size=size,
        chunk_overlap=default_overlap(size) if c.chunk_overlap is None else c.chunk_overlap,
        join_pages=JOIN_PAGES if c.join_pages is None else c.join_pages,
        min_chunk_chars=(
            default_min_chunk_chars(size) if c.min_chunk_chars is None else c.min_chunk_chars
        ),
        group_size=GROUP_SIZE if c.group_size is None else c.group_size,
        overlap_paragraphs=(
            OVERLAP_PARAGRAPHS if c.overlap_paragraphs is None else c.overlap_paragraphs
        ),
        overlap_sentences=OVERLAP_SENTENCES if c.overlap_sentences is None else c.overlap_sentences,
        child_size=child,
        child_overlap=child_overlap,
        parent_chunking=PARENT_CHUNKING if c.parent_chunking is None else c.parent_chunking,
    )
    if c.chunking == "parent_child":
        check_parent_child(settings)
    return settings


@dataclass(frozen=True)
class Settings:
    """The values actually in effect."""

    chunk_size: int
    chunk_overlap: int
    chunking: str | Chunker
    chunk: ChunkSettings
    top_k: int
    min_score: float | None
    temperature: float
    num_ctx: int
    max_tokens: int
    seed: int | None
    prompt_template: str | None
    keep_alive: int
    llm_size_class: SizeClass | None


def resolve(config: RAGConfig) -> Settings:
    """Fill every unset value with its fallback."""
    chunk = chunk_settings(config)
    return Settings(
        chunk_size=chunk.chunk_size,
        chunk_overlap=chunk.chunk_overlap,
        chunking=CHUNKING if config.chunking is None else config.chunking,
        chunk=chunk,
        top_k=_method_default(config, "top_k", TOP_K) if config.top_k is None else config.top_k,
        min_score=config.min_score,
        temperature=TEMPERATURE if config.temperature is None else config.temperature,
        num_ctx=NUM_CTX if config.num_ctx is None else config.num_ctx,
        max_tokens=MAX_TOKENS if config.max_tokens is None else config.max_tokens,
        seed=config.seed,
        keep_alive=KEEP_ALIVE if config.keep_alive is None else config.keep_alive,
        llm_size_class=config.llm_size_class,
        prompt_template=config.prompt_template,
    )


def context_budget_problem(settings: Settings) -> str | None:
    """Explain why the retrieved text may not fit ``num_ctx``, or ``None`` if it fits.

    Estimate: ``top_k`` chunks of ``chunk_size`` characters at 3 characters per token,
    against ``num_ctx`` minus the prompt overhead and ``max_tokens``.
    """
    needed = math.ceil(settings.top_k * settings.chunk_size / 3)
    usable = settings.num_ctx - PROMPT_OVERHEAD - settings.max_tokens
    if needed <= usable:
        return None
    return (
        f"top_k ({settings.top_k}) x chunk_size ({settings.chunk_size}) is about {needed} "
        f"tokens, more than the {usable} left in num_ctx ({settings.num_ctx}) after the "
        f"prompt and max_tokens; lower top_k or chunk_size, or raise num_ctx."
    )
