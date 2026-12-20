"""Generate tests/data/sample.pdf from invented text (safe to share).

Run: python tests/data/make_sample_pdf.py
"""

from collections.abc import Sequence
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

HEADER = "Acorn Library Handbook"

SAMPLE_PAGES: list[list[str]] = [
    [
        HEADER,
        "The Acorn Library is a fictional place used for testing.",
        "It opens at nine in the morning and lends books to mem-",
        "bers for three weeks.",
        "1",
    ],
    [
        HEADER,
        "Each member may borrow up to five books at a time.",
        "Late returns cost two acorns per day.",
        "2",
    ],
    [],  # intentionally blank
    [
        HEADER,
        "The reading room has twelve chairs and one very old globe.",
        "Quiet is requested after noon.",
        "4",
    ],
]


def make_pdf(pages: Sequence[Sequence[str]]) -> PdfWriter:
    """Build a PDF with one Helvetica text line per string; empty list = blank page."""
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        if not lines:
            continue
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        ops = ["BT", "/F1 12 Tf", "16 TL", "72 720 Td"]
        for line in lines:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({escaped}) Tj T*")
        ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    return writer


if __name__ == "__main__":
    make_pdf(SAMPLE_PAGES).write(Path(__file__).with_name("sample.pdf"))
