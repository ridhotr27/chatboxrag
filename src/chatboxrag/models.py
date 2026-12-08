"""Model name parsing and Ollama model checks.

For now this holds only the minimal default that turns ``ollama:<model>`` names
into LangChain objects. Checks against the installed models come later.
"""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama, OllamaEmbeddings

from chatboxrag.errors import ConfigError

DEFAULT_LLM = "ollama:qwen2:0.5b"
DEFAULT_EMBEDDINGS = "ollama:nomic-embed-text"


def build_chat_model(
    name: str,
    *,
    temperature: float,
    num_ctx: int,
    max_tokens: int,
    seed: int | None,
) -> BaseChatModel:
    """Create a chat model from an ``ollama:<model>`` name, without contacting Ollama."""
    return ChatOllama(
        model=_ollama_model(name),
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=max_tokens,
        seed=seed,
    )


def build_embeddings(name: str) -> Embeddings:
    """Create an embedding model from an ``ollama:<model>`` name."""
    return OllamaEmbeddings(model=_ollama_model(name))


def embedding_prefixes(embeddings: str | Embeddings) -> tuple[str, str]:
    """Return the (document, query) task prefixes for an embedding model.

    ``nomic-embed-text`` needs them. An injected object is assumed to behave like
    that default model; other model names get no prefix.
    """
    if isinstance(embeddings, str):
        model = _ollama_model(embeddings)
        if model.split(":")[0] != "nomic-embed-text":
            return "", ""
    return "search_document: ", "search_query: "


def _ollama_model(name: str) -> str:
    """Return the model part of ``ollama:<model>``; the model part may contain colons."""
    provider, separator, model = name.partition(":")
    if provider != "ollama" or not separator or not model or model != model.strip():
        raise ConfigError(
            f"invalid model name {name!r}: use 'ollama:<model>' (supported providers: ollama)."
        )
    return model
