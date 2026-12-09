"""Configuration dataclass and settings."""

from dataclasses import dataclass
from typing import get_args

from chatboxrag.errors import ConfigError
from chatboxrag.prompts import check_template
from chatboxrag.types import SizeClass

# Hard-coded fallbacks (SPEC §6).
CHUNK_SIZE = 1400
CHUNK_OVERLAP = 170
TOP_K = 3
TEMPERATURE = 0.0
NUM_CTX = 4096
MAX_TOKENS = 256
KEEP_ALIVE = 1800  # seconds


@dataclass(frozen=True)
class RAGConfig:
    """Settings chosen by the user. ``None`` means "not set": the fallback is used.

    Attributes:
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Maximum overlap between chunks in characters.
        top_k: Number of chunks given to the model.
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
        for name in ("chunk_size", "top_k", "num_ctx", "max_tokens"):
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
        size = CHUNK_SIZE if self.chunk_size is None else self.chunk_size
        if self.chunk_overlap is not None and not 0 <= self.chunk_overlap < size:
            raise ConfigError(
                f"chunk_overlap must be at least 0 and smaller than chunk_size ({size}), "
                f"got {self.chunk_overlap}."
            )


@dataclass(frozen=True)
class Settings:
    """The values actually in effect."""

    chunk_size: int
    chunk_overlap: int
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
    chunk_size = CHUNK_SIZE if config.chunk_size is None else config.chunk_size
    # An unset overlap shrinks with a small chunk_size so the pair stays valid.
    overlap = config.chunk_overlap
    if overlap is None:
        overlap = min(CHUNK_OVERLAP, chunk_size // 8)
    return Settings(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        top_k=TOP_K if config.top_k is None else config.top_k,
        min_score=config.min_score,
        temperature=TEMPERATURE if config.temperature is None else config.temperature,
        num_ctx=NUM_CTX if config.num_ctx is None else config.num_ctx,
        max_tokens=MAX_TOKENS if config.max_tokens is None else config.max_tokens,
        seed=config.seed,
        keep_alive=KEEP_ALIVE if config.keep_alive is None else config.keep_alive,
        llm_size_class=config.llm_size_class,
        prompt_template=config.prompt_template,
    )
