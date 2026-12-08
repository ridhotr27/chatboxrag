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
    ModelNotInstalledError,
    OllamaUnreachableError,
    PDFNotFoundError,
)
from chatboxrag.types import AddResult, Answer, AnswerStream, Source

__version__ = "0.1.0.dev0"

__all__ = [
    "AddResult",
    "Answer",
    "AnswerStream",
    "ChatboxRAG",
    "ChatboxRAGError",
    "ConfigError",
    "EmbeddingMismatchError",
    "EmptyPDFError",
    "EncryptedPDFError",
    "InvalidPDFError",
    "ModelNotInstalledError",
    "OllamaUnreachableError",
    "PDFNotFoundError",
    "RAGConfig",
    "Source",
    "__version__",
]
