"""Everything about Ollama models: names, server address, checks and errors.

This is the only module that talks to Ollama. It never downloads a model.
"""

import difflib
import ipaddress
import logging
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import ollama
from langchain_core.embeddings import Embeddings
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_ollama import ChatOllama

from chatboxrag.errors import (
    ChatboxRAGError,
    ConfigError,
    ModelError,
    ModelNotInstalledError,
    OllamaUnreachableError,
    did_you_mean,
)
from chatboxrag.recommend import GPU_TIMEOUT, ModelSize, class_of
from chatboxrag.types import CheckResult, ModelInfo, ModelStatus, SizeClass

logger = logging.getLogger(__name__)

DEFAULT_LLM = "ollama:qwen2.5:7b"
DEFAULT_EMBEDDINGS = "ollama:nomic-embed-text"
DEFAULT_URL = "http://127.0.0.1:11434"

# Listing models must not hang. Generating and embedding have no time limit.
CHECK_TIMEOUT = 5.0


@dataclass(frozen=True)
class EmbeddingModelDef:
    """What is known about an embedding model family.

    Attributes:
        document_prefix: Task prefix the model expects in front of chunks.
        query_prefix: Task prefix the model expects in front of questions.
        max_tokens: Context length, used only if Ollama cannot report it.
    """

    document_prefix: str = ""
    query_prefix: str = ""
    max_tokens: int | None = None


# qwen3-embedding wants an instruction in front of queries only (its model card);
# this wording was measured on the pdfQA test.
QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a question about a document, retrieve passages that answer the question\n"
    "Query: "
)

# Only the nomic-embed-text context length has been verified against Ollama.
_EMBEDDING_MODELS = {
    "nomic-embed-text": EmbeddingModelDef("search_document: ", "search_query: ", 2048),
    "bge-m3": EmbeddingModelDef(max_tokens=8192),
    "mxbai-embed-large": EmbeddingModelDef(max_tokens=512),
    "all-minilm": EmbeddingModelDef(max_tokens=256),
    "qwen3-embedding": EmbeddingModelDef(query_prefix=QWEN3_QUERY_INSTRUCTION, max_tokens=32768),
}


# Embedding models trained on many languages, by their model cards.
_MULTILINGUAL = frozenset(
    {
        *("bge-m3", "qwen3-embedding", "nomic-embed-text-v2-moe"),
        *("snowflake-arctic-embed2", "embeddinggemma"),
    }
)


def is_multilingual(model: str) -> bool:
    """Whether an embedding model is known to read many languages, by its name."""
    name = _split_tag(model)[0].rsplit("/", 1)[-1].lower()
    return name in _MULTILINGUAL or "multilingual" in name


def embedding_definition(model: str) -> EmbeddingModelDef:
    """Return the definition for a model name, ignoring its tag."""
    return _EMBEDDING_MODELS.get(_split_tag(model)[0], EmbeddingModelDef())


# --- names -----------------------------------------------------------------


def parse_model_name(name: str) -> str:
    """Return the model part of ``ollama:<model>[:tag]``.

    Raises:
        ConfigError: The name is malformed, uses another provider or is a cloud model.
    """
    provider, separator, model = name.partition(":")
    malformed = (
        f"invalid model name {name!r}: use 'ollama:<model>' or 'ollama:<model>:<tag>' "
        f"(supported providers: ollama).{did_you_mean(provider, ['ollama'])}"
    )
    if provider != "ollama" or not separator or not model or re.search(r"\s", model):
        raise ConfigError(malformed)

    # A colon before the last "/" is a registry port, not a tag.
    parts = model.rsplit("/", 1)[-1].split(":")
    if not all(parts):
        raise ConfigError(malformed)
    if len(parts) > 2:
        suggestion = model.rsplit(":", len(parts) - 2)[0]
        raise ConfigError(
            f"invalid model name {name!r}: a model has one tag. Did you mean 'ollama:{suggestion}'?"
        )
    tag = parts[1].lower() if len(parts) == 2 else ""
    if tag == "cloud" or tag.endswith("-cloud"):
        raise ConfigError(
            f"{name!r} is a cloud model: it would send your documents to ollama.com. "
            "Only models that run in your own Ollama are supported."
        )
    return model


def normalize(model: str) -> str:
    """Make names comparable: a missing tag means ``:latest``."""
    base, tag = _split_tag(model)
    return f"{base}:{tag or 'latest'}".lower()


def suggest(model: str, installed: Sequence[str]) -> str | None:
    """Return the installed name closest to a probably mistyped one."""
    names = {normalize(name): name for name in installed}
    wanted = normalize(model)
    close = difflib.get_close_matches(wanted, names, n=1)
    if close:
        return names[close[0]]
    # A wrong tag can hide a nearly right model name, so compare without tags too.
    bases = {_split_tag(key)[0]: value for key, value in names.items()}
    close = difflib.get_close_matches(_split_tag(wanted)[0], bases, n=1)
    return bases[close[0]] if close else None


def _split_tag(model: str) -> tuple[str, str]:
    head, slash, last = model.rpartition("/")
    base, _, tag = last.partition(":")
    return head + slash + base, tag


# --- size ------------------------------------------------------------------


def parse_parameter_size(text: str | None) -> float | None:
    """Turn Ollama's ``"494.03M"`` or ``"7.6B"`` into billions of parameters."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMBT])\s*", text or "", re.IGNORECASE)
    if not match:
        return None
    scale = {"K": 1e-6, "M": 1e-3, "B": 1.0, "T": 1e3}[match.group(2).upper()]
    return float(match.group(1)) * scale


def _tag_size(model: str) -> str | None:
    """The size in a ``:7b`` style tag, such as ``"7B"``."""
    tag = re.match(r"(\d+(?:\.\d+)?)([bm])(?![a-z])", _split_tag(model)[1], re.IGNORECASE)
    return "".join(tag.groups()).upper() if tag else None


def known_size(
    model: str | None, parameter_size: str | None, override: SizeClass | None
) -> ModelSize:
    """The size of a chat model for advice about memory; unlike ``size_class`` it never guesses.

    Ollama's parameter count comes first, because it decides how much memory is needed. Then
    the class the user set, then the tag in the name.
    """
    billions = parse_parameter_size(parameter_size)
    if billions is not None:
        return ModelSize(str(parameter_size).strip(), billions, class_of(billions))
    if override:
        return ModelSize(f"size class {override}", None, override)
    tag = _tag_size(model) if model else None
    billions = parse_parameter_size(tag)
    if billions is None:
        return ModelSize()
    return ModelSize(f"{tag} (from its name)", billions, class_of(billions))


def size_class(
    model: str, parameter_size: str | None = None, override: SizeClass | None = None
) -> SizeClass:
    """Classify a language model. The thresholds are unverified heuristics.

    The override wins, then Ollama's parameter size, then a ``:7b`` style tag.
    Unknown models count as ``small``.
    """
    if override:
        return override
    billions = parse_parameter_size(parameter_size)
    if billions is None:
        billions = parse_parameter_size(_tag_size(model))
    return "small" if billions is None else class_of(billions)


# --- server ----------------------------------------------------------------


def resolve_url(base_url: str | None = None) -> str:
    """Pick the server address: argument, then ``OLLAMA_HOST``, then the default.

    Raises:
        ConfigError: The address cannot be understood.
    """
    raw = base_url if base_url is not None else os.environ.get("OLLAMA_HOST") or DEFAULT_URL
    text = raw.strip()
    has_scheme = "://" in text
    try:
        parts = urlsplit(text if has_scheme else f"http://{text}")
        port = parts.port
    except ValueError as exc:
        raise ConfigError(f"invalid Ollama address {_redact(raw)!r}.") from exc
    if not text or parts.scheme not in ("http", "https") or parts.query or parts.fragment:
        raise ConfigError(f"invalid Ollama address {_redact(raw)!r}.")

    host = parts.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if port is None:
        port = {"http": 80, "https": 443}[parts.scheme] if has_scheme else 11434
    user, at, _ = parts.netloc.rpartition("@")
    netloc = f"{user}{at}{f'[{host}]' if ':' in host else host}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def is_local(url: str) -> bool:
    """Whether the address points at this machine."""
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def warn_if_remote(url: str) -> None:
    """Say clearly that documents leave this machine."""
    if not is_local(url):
        logger.warning(
            "Ollama server %s is not on this machine: document text and questions are sent to it",
            _redact(url),
        )


def make_client(url: str, timeout: float | None = None) -> ollama.Client:
    """Create an Ollama client; local connections never go through a proxy."""
    return ollama.Client(host=url, timeout=timeout, trust_env=not is_local(url))


def redact_url(url: str) -> str:
    """The address without ``user:password@``, safe to show."""
    return _redact(url)


def _redact(url: str) -> str:
    """Remove ``user:password@`` before an address appears in a message."""
    return re.sub(r"(^|//)[^/@]*@", r"\1", url)


def list_models(url: str) -> list[ModelInfo]:
    """Return the models installed on a server.

    Raises:
        OllamaUnreachableError: The server cannot be reached.
        ModelError: The server answered with something unexpected.
    """
    try:
        with closing(make_client(url, CHECK_TIMEOUT)) as client:
            response = client.list()
        models = []
        for entry in response.models:
            details = entry.details
            parameter_size = details.parameter_size if details else None
            name = str(entry.model)
            models.append(
                ModelInfo(
                    name=name,
                    size_bytes=int(entry.size or 0),
                    family=details.family if details else None,
                    parameter_size=parameter_size,
                    size_class=size_class(name, parameter_size),
                )
            )
    except (ConnectionError, httpx.TransportError) as exc:
        raise OllamaUnreachableError(
            f"cannot reach Ollama at {_redact(url)}. Is it running? "
            "Set base_url or OLLAMA_HOST if it is elsewhere."
        ) from exc
    except Exception as exc:  # wrong server, bad reply, HTTP error
        raise ModelError(f"unexpected reply from {_redact(url)}: {exc}") from exc
    return sorted(models, key=lambda model: model.name)


def gpu_share(url: str, model: str) -> float | None:
    """The share (0 to 1) of a loaded model that is in GPU memory; it never loads the model.

    ``None`` when the model is not loaded or the server does not say.
    """
    try:
        with closing(make_client(url, GPU_TIMEOUT)) as client:
            loaded = client.ps().models
        for entry in loaded:
            if normalize(str(entry.model or entry.name)) == normalize(model):
                if not entry.size or entry.size_vram is None:
                    return None
                return min(max(int(entry.size_vram) / int(entry.size), 0.0), 1.0)
    except Exception as exc:  # only a detail of the advice depends on it
        logger.debug("GPU use could not be read: %s", type(exc).__name__)
    return None


def model_context(url: str, model: str) -> int | None:
    """The longest context a model supports, or ``None`` if the server does not say."""
    try:
        with closing(make_client(url, GPU_TIMEOUT)) as client:
            return _context_length(client.show(model))
    except Exception as exc:  # only a hint depends on it
        logger.debug("the context length could not be read: %s", type(exc).__name__)
    return None


def _context_length(shown: ollama.ShowResponse) -> int | None:
    info = shown.modelinfo or {}
    lengths = [value for key, value in info.items() if key.endswith(".context_length")]
    return int(lengths[0]) if lengths else None


def installed_models(base_url: str | None = None) -> list[ModelInfo]:
    """List the models installed in Ollama.

    Args:
        base_url: Server address; defaults to ``OLLAMA_HOST``, then localhost.

    Raises:
        ConfigError: The address is invalid.
        OllamaUnreachableError: The server cannot be reached.
        ModelError: The server answered with something unexpected.
    """
    url = resolve_url(base_url)
    warn_if_remote(url)
    return list_models(url)


# --- errors ----------------------------------------------------------------


def missing_message(model: str, installed: Sequence[str]) -> str:
    """Explain that a model is not installed and how to get it."""
    parts = [f"model '{model}' is not installed in Ollama."]
    parts.append(f"Installed: {', '.join(installed) or 'none'}.")
    if close := suggest(model, installed):
        parts.append(f"Did you mean 'ollama:{close}'?")
    parts.append(f"To install it, run: ollama pull {model}")
    return " ".join(parts)


def unreachable_message(model: str, url: str) -> str:
    """Explain that nothing could be verified, without claiming the model is missing."""
    return (
        f"cannot reach Ollama at {_redact(url)}, so model '{model}' could not be checked. "
        "Is Ollama running? Set base_url or OLLAMA_HOST if it is elsewhere. "
        f"If the model is not installed yet, run: ollama pull {model}"
    )


@contextmanager
def translate_errors(model: str, url: str) -> Iterator[None]:
    """Turn Ollama client errors into ChatboxRAG errors."""
    try:
        yield
    except (ConnectionError, httpx.TransportError) as exc:
        raise OllamaUnreachableError(unreachable_message(model, url)) from exc
    except ollama.ResponseError as exc:
        raise _from_response(exc, model, url) from exc


def _from_response(error: ollama.ResponseError, model: str, url: str) -> ChatboxRAGError:
    text = str(error.error)
    if error.status_code == 404 and "model" in text.lower():
        try:
            installed = [info.name for info in list_models(url)]
        except ChatboxRAGError:
            installed = []
        return ModelNotInstalledError(missing_message(model, installed))
    if "exceeds the context length" in text:
        return ConfigError(
            f"a text is too long for embedding model '{model}'. Use a smaller chunk_size "
            "(or a shorter question)."
        )
    return ModelError(f"Ollama reported an error for model '{model}': {text}")


# --- models ----------------------------------------------------------------


class LocalChatOllama(ChatOllama):
    """``ChatOllama`` that raises ChatboxRAG errors, also in the middle of a stream."""

    def close(self) -> None:
        """Close the connections to Ollama. The async client is never used, so it has none."""
        self._client.close()  # type: ignore[no-untyped-call]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        with translate_errors(self.model, str(self.base_url)):
            return super()._generate(messages, stop, run_manager, **kwargs)

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        with translate_errors(self.model, str(self.base_url)):
            yield from super()._stream(messages, stop, run_manager, **kwargs)


def build_chat_model(
    model: str,
    url: str,
    *,
    temperature: float,
    num_ctx: int,
    max_tokens: int,
    seed: int | None,
    keep_alive: int,
) -> LocalChatOllama:
    """Create a chat model for a parsed model name, without contacting Ollama.

    Thinking is turned off: a thinking model would otherwise spend ``max_tokens``
    on thinking and return an empty answer. Models without thinking ignore it.
    """
    return LocalChatOllama(
        model=model,
        base_url=url,
        client_kwargs={"trust_env": not is_local(url)},
        reasoning=False,
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=max_tokens,
        seed=seed,
        keep_alive=keep_alive,
    )


class OllamaEmbedder(Embeddings):
    """Embeddings from Ollama that never silently cut off text.

    It adds the model's own task prefixes, sends the model's real context length
    as ``num_ctx`` and asks the server to reject longer input.
    """

    def __init__(self, model: str, url: str, keep_alive: int) -> None:
        """Prepare the embedder; Ollama is not contacted yet."""
        self.model = model
        self.url = url
        self.keep_alive = keep_alive
        self.definition = embedding_definition(model)
        self._client = make_client(url)
        self._context: int | None = None
        self._context_read = False

    def close(self) -> None:
        """Close the connections to Ollama."""
        self._client.close()  # type: ignore[no-untyped-call]

    def context_length(self) -> int | None:
        """The context length Ollama reports for the model, if it reports one."""
        if not self._context_read:
            with translate_errors(self.model, self.url):
                self._context = _context_length(self._client.show(self.model))
            self._context_read = True
        return self._context

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks."""
        return self._embed([self.definition.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embed a question."""
        return self._embed([self.definition.query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        if not inputs:
            return []
        context = self.context_length()
        with translate_errors(self.model, self.url):
            response = self._client.embed(
                self.model,
                inputs,
                truncate=False,
                options=None if context is None else {"num_ctx": context},
                keep_alive=self.keep_alive,
            )
        return [list(vector) for vector in response.embeddings]


# --- checks ----------------------------------------------------------------


class ModelChecker:
    """Reports on the two models and blocks calls while one of them is unusable.

    A name of ``None`` stands for a ready-made model object, which is not checked.
    """

    def __init__(
        self,
        url: str,
        llm: str | None,
        embeddings: str | None,
        size_override: SizeClass | None = None,
    ) -> None:
        """Remember which models to check."""
        self.url = url
        self._names = {"llm": llm, "embeddings": embeddings}
        self._size_override = size_override
        # Billions of parameters of the chat model, as the server said at the last check.
        self.llm_billions: float | None = None
        # Names of the installed models at the last check; ``None`` if the server did not say.
        self.installed: list[str] | None = None
        # Roles not yet confirmed as usable.
        self._unconfirmed = {role for role, name in self._names.items() if name is not None}

    def set_model(self, role: str, name: str | None) -> None:
        """Check another model from now on (``None`` for a ready-made object).

        A named model counts as not yet confirmed, so the next call that needs it checks.
        """
        self._names[role] = name
        if role == "llm":
            self.llm_billions = None
        if name is None:
            self._unconfirmed.discard(role)
        else:
            self._unconfirmed.add(role)

    def set_size_override(self, override: SizeClass | None) -> None:
        """Use another size class override for the language model."""
        self._size_override = override

    def check(self) -> CheckResult:
        """Ask the server about both models."""
        reachable: bool | None = None
        installed: list[ModelInfo] = []
        failure = ""
        if any(self._names.values()):
            try:
                installed = list_models(self.url)
                reachable = True
            except ChatboxRAGError as exc:
                reachable = False
                failure = str(exc)

        statuses = {role: self._status(role, reachable, installed) for role in self._names}
        for role, status in statuses.items():
            if status.installed:
                self._unconfirmed.discard(role)
            elif self._names[role] is not None:
                self._unconfirmed.add(role)
        llm, embeddings = statuses["llm"], statuses["embeddings"]
        self.llm_billions = parse_parameter_size(llm.parameter_size)
        self.installed = [model.name for model in installed] if reachable else None
        ok = reachable is not False and False not in (llm.installed, embeddings.installed)
        if failure:
            logger.debug("model check failed: %s", failure)
        return CheckResult(_redact(self.url), reachable, llm, embeddings, ok)

    def warn_problems(self) -> None:
        """Check once and log what is wrong, without raising."""
        if not self._unconfirmed:
            return
        result = self.check()
        for status in (result.llm, result.embeddings):
            if status.name and status.installed is not True and status.message:
                logger.warning("%s", status.message)

    def require(self, *roles: str) -> None:
        """Raise if a needed model is unusable.

        Once a model has been seen as installed it is not checked again; later
        failures are reported by the call itself.

        Raises:
            OllamaUnreachableError: The server cannot be checked.
            ModelNotInstalledError: A needed model is not installed.
        """
        if not self._unconfirmed.intersection(roles):
            return
        result = self.check()
        for role in roles:
            status = result.embeddings if role == "embeddings" else result.llm
            if role not in self._unconfirmed:
                continue
            if status.installed is False:
                raise ModelNotInstalledError(status.message)
            raise OllamaUnreachableError(status.message)

    def _status(self, role: str, reachable: bool | None, installed: list[ModelInfo]) -> ModelStatus:
        model = self._names[role]
        if model is None:
            return ModelStatus("", None, None, None, "ready-made object, not checked")

        override = self._size_override if role == "llm" else None
        found = next((i for i in installed if normalize(i.name) == normalize(model)), None)
        parameter_size = found.parameter_size if found else None
        estimated = size_class(model, parameter_size, override) if role == "llm" else None
        if not reachable:
            message = unreachable_message(model, self.url)
            return ModelStatus(model, None, None, estimated, message)
        if found is None:
            message = missing_message(model, [info.name for info in installed])
            return ModelStatus(model, False, None, estimated, message)
        return ModelStatus(model, True, parameter_size, estimated, "installed")
