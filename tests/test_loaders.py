import hashlib
import logging
import runpy
from collections.abc import Sequence
from pathlib import Path

import pytest

from chatboxrag import (
    EmptyPDFError,
    EncryptedPDFError,
    InvalidPDFError,
    PDFNotFoundError,
)
from chatboxrag.loaders import clean_pages, join_hyphenated, load_pdf, normalize_whitespace

DATA = Path(__file__).parent / "data"
SAMPLE = DATA / "sample.pdf"
make_pdf = runpy.run_path(str(DATA / "make_sample_pdf.py"))["make_pdf"]


def write_pdf(path: Path, pages: Sequence[Sequence[str]]) -> Path:
    make_pdf(pages).write(path)
    return path


def test_sample_pdf_pages_are_cleaned() -> None:
    doc = load_pdf(SAMPLE)

    assert doc.file == "sample.pdf"
    assert doc.page_count == 4
    assert [page.number for page in doc.pages] == [1, 2, 4]
    assert doc.pages[0].text == (
        "The Acorn Library is a fictional place used for testing.\n"
        "It opens at nine in the morning and lends books to members for three weeks."
    )
    for page in doc.pages:
        assert "Acorn Library Handbook" not in page.text
        assert not page.text.endswith(("1", "2", "4"))


def test_file_hash_is_sha256_of_bytes() -> None:
    expected = hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    assert load_pdf(str(SAMPLE)).file_hash == expected


def test_dropped_pages_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="chatboxrag"):
        load_pdf(SAMPLE)
    assert "skipped 1 page(s)" in caplog.text


def test_normalize_whitespace() -> None:
    raw = "  a \t b​­\x00c \r\n\r\n\r\n\r\n d  "
    assert normalize_whitespace(raw) == "a bc\n\nd"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("exam-\nple", "example"),
        ("North-\nSouth", "North-\nSouth"),
        ("pages 10-\n12", "pages 10-\n12"),
        ("well-known", "well-known"),
    ],
)
def test_join_hyphenated(raw: str, expected: str) -> None:
    assert join_hyphenated(raw) == expected


def test_repeated_footer_and_page_counter_are_removed() -> None:
    pages = [f"Body {word}\nPage {i} of 3\nExample Corp" for i, word in enumerate("abc", 1)]
    assert clean_pages(pages) == ["Body a", "Body b", "Body c"]


def test_edges_are_kept_with_fewer_than_three_pages() -> None:
    pages = ["Title\nfirst body", "Title\nsecond body"]
    assert clean_pages(pages) == pages


def test_numbers_inside_a_page_are_kept() -> None:
    assert clean_pages(["Total\n42\nitems"]) == ["Total\n42\nitems"]


@pytest.mark.parametrize("name", ["missing.pdf", "."])
def test_missing_file(tmp_path: Path, name: str) -> None:
    with pytest.raises(PDFNotFoundError):
        load_pdf(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / name)


@pytest.mark.parametrize("content", [b"just some text", b"%PDF-1.7\ndamaged"])
def test_not_a_pdf_or_damaged(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(InvalidPDFError):
        load_pdf(path)


def test_zero_byte_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    with pytest.raises(EmptyPDFError, match="empty"):
        load_pdf(path)


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-128", "AES-256"])
def test_pdf_with_a_password_is_refused(tmp_path: Path, algorithm: str) -> None:
    writer = make_pdf([["Hidden text"]])
    writer.encrypt("secret", owner_password="owner", algorithm=algorithm)
    path = tmp_path / "locked.pdf"
    writer.write(path)
    with pytest.raises(EncryptedPDFError, match="needs a password"):
        load_pdf(path)


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-128", "AES-256"])
def test_pdf_with_only_an_owner_password_is_read(tmp_path: Path, algorithm: str) -> None:
    # Restricts printing or editing only; opens with an empty password, as in a viewer.
    writer = make_pdf([["Hidden text"]])
    writer.encrypt("", owner_password="owner", algorithm=algorithm)
    path = tmp_path / "restricted.pdf"
    writer.write(path)
    doc = load_pdf(path)
    assert [page.text for page in doc.pages] == ["Hidden text"]
    assert doc.file_hash == hashlib.sha256(path.read_bytes()).hexdigest()


def test_missing_cryptography_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pypdf.errors import DependencyError

    writer = make_pdf([["Hidden text"]])
    writer.encrypt("", owner_password="owner", algorithm="AES-256")
    path = tmp_path / "restricted.pdf"
    writer.write(path)

    def no_crypto(self: object, password: str) -> None:
        raise DependencyError("cryptography is required for AES algorithm")

    monkeypatch.setattr("pypdf.PdfReader.decrypt", no_crypto)
    with pytest.raises(EncryptedPDFError, match="cryptography"):
        load_pdf(path)


@pytest.mark.parametrize("pages", [[], [[]], [[], [], []]], ids=["no-pages", "one", "three"])
def test_pdf_without_text(tmp_path: Path, pages: list[list[str]]) -> None:
    with pytest.raises(EmptyPDFError, match="OCR"):
        load_pdf(write_pdf(tmp_path / "scan.pdf", pages))


def test_empty_page_threshold(tmp_path: Path) -> None:
    at_limit = write_pdf(tmp_path / "ok.pdf", [["Some text"], [], [], [], []])
    assert len(load_pdf(at_limit).pages) == 1

    over_limit = write_pdf(tmp_path / "scan.pdf", [["Some text"], [], [], [], [], []])
    with pytest.raises(EmptyPDFError):
        load_pdf(over_limit)
