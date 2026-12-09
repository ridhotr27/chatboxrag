"""ChatboxRAG: ask questions about your PDFs with a local LLM and RAG."""

from chatboxrag.chat import ChatboxRAG
from chatboxrag.config import RAGConfig
from chatboxrag.errors import (
    ChatboxRAGError,
    ConfigError,
    EmbeddingMismatchError,
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    ModelError,
    ModelNotInstalledError,
    OllamaUnreachableError,
    PDFNotFoundError,
)
from chatboxrag.models import installed_models
from chatboxrag.prompts import PROMPT_PRESETS
from chatboxrag.types import (
    AddResult,
    Answer,
    AnswerStream,
    CheckResult,
    ModelInfo,
    ModelStatus,
    Source,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "AddResult",
    "Answer",
    "AnswerStream",
    "ChatboxRAG",
    "ChatboxRAGError",
    "CheckResult",
    "ConfigError",
    "EmbeddingMismatchError",
    "EmptyPDFError",
    "EncryptedPDFError",
    "InvalidPDFError",
    "ModelError",
    "ModelInfo",
    "ModelNotInstalledError",
    "ModelStatus",
    "OllamaUnreachableError",
    "PROMPT_PRESETS",
    "PDFNotFoundError",
    "RAGConfig",
    "Source",
    "__version__",
    "installed_models",
]
