"""Text splitting with chunk metadata and deterministic IDs."""

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from chatboxrag.errors import ConfigError
from chatboxrag.loaders import LoadedPDF


@dataclass(frozen=True)
class Chunk:
    """A piece of one PDF page, with the metadata every stored chunk carries."""

    id: str
    text: str
    file: str
    file_hash: str
    page: int


def chunk_pdf(doc: LoadedPDF, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split a loaded PDF into chunks.

    Pages are split separately, so a chunk never spans two pages. IDs are
    ``{file_hash}:{chunk_index}`` with the index counted over the whole document.

    Args:
        doc: The loaded and cleaned PDF.
        chunk_size: Maximum chunk length in characters.
        chunk_overlap: Maximum number of characters shared by neighbouring chunks.

    Returns:
        The chunks in reading order.

    Raises:
        ConfigError: The size or overlap is out of range.
    """
    if chunk_size <= 0:
        raise ConfigError(f"chunk_size must be positive, got {chunk_size}.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ConfigError(
            f"chunk_overlap must be at least 0 and smaller than chunk_size "
            f"({chunk_size}), got {chunk_overlap}."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    pieces = [(page.number, text) for page in doc.pages for text in splitter.split_text(page.text)]
    return [
        Chunk(
            id=f"{doc.file_hash}:{index}",
            text=text,
            file=doc.file,
            file_hash=doc.file_hash,
            page=page,
        )
        for index, (page, text) in enumerate(pieces)
    ]
