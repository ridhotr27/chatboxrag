"""Exception types raised by the library."""


class ChatboxRAGError(Exception):
    """Base class for all ChatboxRAG errors."""


class ConfigError(ChatboxRAGError):
    """A setting or model name is invalid."""


class ModelNotInstalledError(ChatboxRAGError):
    """A required model is not installed in Ollama."""


class OllamaUnreachableError(ChatboxRAGError):
    """The Ollama server cannot be reached."""


class EmbeddingMismatchError(ChatboxRAGError):
    """Stored embeddings were made with a different embedding model."""


class PDFNotFoundError(ChatboxRAGError, FileNotFoundError):
    """The PDF path does not exist or is not a file."""


class InvalidPDFError(ChatboxRAGError):
    """The file is not a PDF, or it is damaged."""


class EmptyPDFError(ChatboxRAGError):
    """The PDF has no usable text, for example because it is scanned."""


class EncryptedPDFError(EmptyPDFError):
    """The PDF is encrypted, so its text is not read."""


class ModelError(ChatboxRAGError):
    """Ollama reported a failure other than the ones above."""
