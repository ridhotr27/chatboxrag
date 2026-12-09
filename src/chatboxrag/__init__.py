"""ChatboxRAG: ask questions about your PDFs with a local LLM and RAG."""

from chatboxrag.chat import ChatboxRAG
from chatboxrag.chunking import CHUNKERS, Chunker, ChunkSettings, TextChunk, register_chunker
from chatboxrag.config import RAGConfig
from chatboxrag.errors import (
    ChatboxRAGError,
    ConfigError,
    EmbeddingMismatchError,
    EmptyPDFError,
    EncryptedPDFError,
    IndexExistsError,
    IndexFormatError,
    InvalidPDFError,
    ModelError,
    ModelNotInstalledError,
    OllamaUnreachableError,
    PDFNotFoundError,
)
from chatboxrag.loaders import Page
from chatboxrag.models import installed_models
from chatboxrag.persist import inspect_index
from chatboxrag.prompts import PROMPT_PRESETS
from chatboxrag.types import (
    AddResult,
    Answer,
    AnswerStream,
    CheckResult,
    ConfigChange,
    DocumentSummary,
    IndexSummary,
    ModelInfo,
    ModelStatus,
    Recommendation,
    SavedDocument,
    Source,
)

__version__ = "0.1.0.dev0"

__all__ = [
    "AddResult",
    "Answer",
    "AnswerStream",
    "CHUNKERS",
    "ChatboxRAG",
    "ChatboxRAGError",
    "CheckResult",
    "ChunkSettings",
    "Chunker",
    "ConfigChange",
    "ConfigError",
    "DocumentSummary",
    "IndexExistsError",
    "IndexFormatError",
    "IndexSummary",
    "EmbeddingMismatchError",
    "EmptyPDFError",
    "EncryptedPDFError",
    "InvalidPDFError",
    "ModelError",
    "ModelInfo",
    "ModelNotInstalledError",
    "ModelStatus",
    "OllamaUnreachableError",
    "Page",
    "PROMPT_PRESETS",
    "PDFNotFoundError",
    "RAGConfig",
    "Recommendation",
    "SavedDocument",
    "Source",
    "TextChunk",
    "__version__",
    "inspect_index",
    "installed_models",
    "register_chunker",
]
