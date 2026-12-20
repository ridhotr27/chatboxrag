"""PDF reading and text cleaning.

PDF text is untrusted input: it is only handled as a plain string here, never
evaluated, used as a format string or written to the log.
"""

import hashlib
import io
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pypdf import PasswordType, PdfReader
from pypdf.errors import DependencyError

from chatboxrag.catalog import describe
from chatboxrag.errors import (
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    PDFNotFoundError,
)
from chatboxrag.types import DescriptionSource

logger = logging.getLogger(__name__)

# A PDF is rejected when more than this share of its pages has no text.
MAX_EMPTY_PAGE_RATIO = 0.8
# Repeated headers and footers are only detected with at least this many pages.
MIN_PAGES_FOR_REPEATS = 3

_PAGE_NUMBER = re.compile(
    r"(?:[-–—]\s*\d{1,4}\s*[-–—]|(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Page:
    """Cleaned text of one PDF page; ``number`` is 1-based in the original file."""

    number: int
    text: str


@dataclass(frozen=True)
class LoadedPDF:
    """A PDF that was read and cleaned. ``pages`` holds only pages with text.

    The description is part of it, so it always goes where the document goes.
    """

    file: str
    file_hash: str
    page_count: int
    pages: list[Page]
    description: str = ""
    description_source: DescriptionSource = "auto"


def find_pdfs(path_or_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Expand a path, a list of paths or folders into the files to load.

    A folder contributes the PDFs directly inside it (not in subfolders), sorted by
    name. Other paths are returned as they are; ``load_pdf`` reports bad ones.
    """
    if isinstance(path_or_paths, str | Path):
        path_or_paths = [path_or_paths]

    found: list[Path] = []
    for path in map(Path, path_or_paths):
        if not path.is_dir():
            found.append(path)
            continue
        inside = sorted(p for p in path.iterdir() if p.suffix.lower() == ".pdf" and p.is_file())
        if not inside:
            logger.warning("no PDF files in folder %s", path)
        found.extend(inside)
    return found


def load_pdf(path: str | Path) -> LoadedPDF:
    """Read a PDF and return its cleaned text page by page.

    Args:
        path: Location of the PDF file.

    Returns:
        The file name, SHA-256 of the file bytes, page count and non-empty pages.

    Raises:
        PDFNotFoundError: The path does not exist or is not a file.
        InvalidPDFError: The file is not a PDF or is damaged.
        EncryptedPDFError: The PDF needs a password to open.
        EmptyPDFError: The PDF is empty or (mostly) has no extractable text.
    """
    path = Path(path)
    if not path.is_file():
        raise PDFNotFoundError(f"PDF file not found: {path}")

    data = path.read_bytes()
    raw_pages = _extract_pages(data, path.name)
    texts = clean_pages(raw_pages)
    pages = [Page(number, text) for number, text in enumerate(texts, start=1) if text]

    empty = len(texts) - len(pages)
    if not pages or empty / len(texts) > MAX_EMPTY_PAGE_RATIO:
        raise EmptyPDFError(
            f"{path.name}: {empty} of {len(texts)} pages have no extractable text. "
            "It may be a scanned document; OCR is not supported."
        )
    if empty:
        logger.warning("%s: skipped %d page(s) without text", path.name, empty)

    return LoadedPDF(
        file=path.name,
        file_hash=hashlib.sha256(data).hexdigest(),
        page_count=len(texts),
        pages=pages,
        description=describe([page.text for page in pages]),
    )


def _extract_pages(data: bytes, name: str) -> list[str]:
    """Return the raw text of every page, translating pypdf failures."""
    if not data:
        raise EmptyPDFError(f"{name}: the file is empty.")
    if b"%PDF-" not in data[:1024]:
        raise InvalidPDFError(f"{name}: not a PDF file.")

    encrypted = f"{name}: the PDF needs a password to open. Save an unprotected copy and try again."
    try:
        reader = PdfReader(io.BytesIO(data))
        # Many PDFs only restrict printing or editing (owner password) and open with an
        # empty password, as in any PDF viewer. Only a real open password is refused.
        if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
            raise EncryptedPDFError(encrypted)
        return [page.extract_text() for page in reader.pages]
    except EncryptedPDFError:
        raise
    except DependencyError as exc:
        # pypdf needs ``cryptography`` (a dependency of this package) for AES encryption.
        raise EncryptedPDFError(
            f"{name}: the PDF is encrypted and reading it needs the 'cryptography' package, "
            "which is missing. Reinstall chatboxrag."
        ) from exc
    except Exception as exc:  # damaged files can raise almost any error type
        raise InvalidPDFError(f"{name}: could not read the PDF; it may be damaged.") from exc


def clean_pages(raw_pages: Sequence[str]) -> list[str]:
    """Clean the text of all pages of one document, keeping one entry per page."""
    pages = [normalize_whitespace(text).split("\n") for text in raw_pages]
    pages = [_strip_page_numbers(lines) for lines in pages]
    pages = _strip_repeated_edges(pages)
    # A second pass catches numbers that sat above a footer or below a header.
    pages = [_strip_page_numbers(lines) for lines in pages]
    return [join_hyphenated("\n".join(lines).strip()) for lines in pages]


def normalize_whitespace(text: str) -> str:
    """Normalize newlines and spaces and remove invisible characters."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chars = []
    for char in text:
        if char == "\n":
            chars.append(char)
        elif char.isspace():
            chars.append(" ")
        elif unicodedata.category(char) not in ("Cc", "Cf", "Cs"):
            chars.append(char)
    text = re.sub(r" +", " ", "".join(chars))
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def join_hyphenated(text: str) -> str:
    """Join words split by a hyphen at a line end, if the next part is lowercase."""

    def join(match: re.Match[str]) -> str:
        before, after = match.group(1), match.group(2)
        return before + after if after.islower() else match.group(0)

    return re.sub(r"([^\W\d_])-\n([^\W\d_])", join, text)


def _strip_page_numbers(lines: list[str]) -> list[str]:
    """Drop a first or last line that is only a page number."""
    lines = _trim_blank(lines)
    if lines and _PAGE_NUMBER.fullmatch(lines[0]):
        lines = _trim_blank(lines[1:])
    if lines and _PAGE_NUMBER.fullmatch(lines[-1]):
        lines = _trim_blank(lines[:-1])
    return lines


def _strip_repeated_edges(pages: list[list[str]]) -> list[list[str]]:
    """Drop first/last lines that repeat on more than half of the pages with text."""
    pages = [_trim_blank(lines) for lines in pages]
    with_text = [lines for lines in pages if lines]
    if len(with_text) < MIN_PAGES_FOR_REPEATS:
        return pages

    for edge in (0, -1):
        counts = Counter(_edge_key(lines[edge]) for lines in pages if lines)
        repeated = {key for key, count in counts.items() if count > len(with_text) / 2}
        pages = [
            _trim_blank(lines[1:] if edge == 0 else lines[:-1])
            if lines and _edge_key(lines[edge]) in repeated
            else lines
            for lines in pages
        ]
    return pages


def _edge_key(line: str) -> str:
    """Compare header/footer lines ignoring digits, such as page counters."""
    return re.sub(r"\d+", "#", line.casefold())


def _trim_blank(lines: list[str]) -> list[str]:
    """Remove empty lines from the start and end."""
    start, end = 0, len(lines)
    while start < end and not lines[start]:
        start += 1
    while end > start and not lines[end - 1]:
        end -= 1
    return lines[start:end]
