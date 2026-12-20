"""Exception types raised by the library, and a helper for their messages."""

import difflib
from collections.abc import Iterable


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


class HistoryError(ChatboxRAGError):
    """The chat history is damaged, foreign, made by a newer version, or busy.

    The message names the file and the problem, never a question or an answer.
    """


class TableError(ChatboxRAGError):
    """A table file cannot be read, is too big, or a stored table file is damaged or hostile.

    The message names the file, table, column or line, never the value of a cell.
    """


class QueryError(ChatboxRAGError):
    """A table question gave no result: its SQL was refused, failed twice or took too long.

    Attributes:
        sql: The last SQL the model wrote. It can contain values from the tables.
        error: What was wrong with it; also the message. It never quotes a cell.
    """

    def __init__(self, error: str, *, sql: str = "") -> None:
        """Keep the SQL out of the message."""
        super().__init__(error)
        self.error = error
        self.sql = sql


class ExtraNotInstalledError(ChatboxRAGError, ImportError):
    """Tables need the optional ``[tables]`` extra, which is not installed."""


class IndexFormatError(ChatboxRAGError):
    """A saved index folder or ``.rag`` file is damaged, hostile, too big or not understood.

    The message names the member, line and field, never the text of a document.
    """


class IndexExistsError(ChatboxRAGError, FileExistsError):
    """The target of ``save()`` or ``export()`` exists and ``overwrite`` is false."""


class PDFNotFoundError(ChatboxRAGError, FileNotFoundError):
    """The PDF path does not exist or is not a file."""


class InvalidPDFError(ChatboxRAGError):
    """The file is not a PDF, or it is damaged."""


class EmptyPDFError(ChatboxRAGError):
    """The PDF has no usable text, for example because it is scanned."""


class EncryptedPDFError(EmptyPDFError):
    """The PDF needs a password to open, so its text is not read."""


class ModelError(ChatboxRAGError):
    """Ollama reported a failure other than the ones above."""


def did_you_mean(value: object, choices: Iterable[str]) -> str:
    """`` Did you mean 'x'?`` for the closest valid choice, or an empty string.

    Used in configuration errors so that a typo points at the right name or value.
    """
    if not isinstance(value, str):
        return ""
    close = difflib.get_close_matches(value, list(choices), n=1)
    return f" Did you mean {close[0]!r}?" if close else ""
