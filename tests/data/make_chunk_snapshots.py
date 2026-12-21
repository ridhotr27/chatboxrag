"""Chunk snapshots used by tests/test_chunking.py.

chunks_legacy_recursive_1400_170.json was written once from the chunker that existed
before the chunking slice. It must never be regenerated: it proves the recursive
method still gives the same chunks at the old settings.

chunks_baseline_recursive_800_80.json is the baseline for the new defaults. Regenerate
it only on purpose, after a deliberate change to chunking:
    python tests/data/make_chunk_snapshots.py

chunks_page.json holds the chunks of the page method, with whole and with split pages. The same
command writes it.
"""

import json
import runpy
from pathlib import Path
from typing import Any

from chatboxrag.chunking import Chunk, ChunkSettings, PageChunker, RecursiveChunker, chunk_pdf
from chatboxrag.loaders import LoadedPDF, Page, load_pdf

DATA = Path(__file__).parent
LEGACY = DATA / "chunks_legacy_recursive_1400_170.json"
BASELINE = DATA / "chunks_baseline_recursive_800_80.json"
PAGE = DATA / "chunks_page.json"


def snapshot_docs() -> dict[str, LoadedPDF]:
    """The documents in every snapshot: both sample PDFs and a longer text document."""
    pages = runpy.run_path(str(DATA / "make_smoke_pdf.py"), run_name="snapshots")["SMOKE_PAGES"]
    long_doc = LoadedPDF(
        file="long.txt.pdf",
        file_hash="longdoc",
        page_count=len(pages),
        pages=[Page(number, "\n\n".join(paras)) for number, paras in enumerate(pages, 1)],
    )
    return {
        "smoke.pdf": load_pdf(DATA / "smoke.pdf"),
        "sample.pdf": load_pdf(DATA / "sample.pdf"),
        "long_doc": long_doc,
    }


def as_records(chunks: list[Chunk], with_page_end: bool = True) -> list[dict[str, Any]]:
    """Chunks as plain JSON records."""
    records = []
    for c in chunks:
        record: dict[str, Any] = {
            "id": c.id,
            "text": c.text,
            "file": c.file,
            "file_hash": c.file_hash,
            "page": c.page,
        }
        if with_page_end:
            record["page_end"] = c.page_end
        records.append(record)
    return records


def baseline() -> dict[str, Any]:
    """Chunks of the snapshot documents with the default recursive settings (800/80)."""
    settings = ChunkSettings()
    chunker = RecursiveChunker(settings)
    return {
        "_note": "Baseline for the new defaults (recursive, chunk_size=800, chunk_overlap=80). "
        "Regenerate only after a deliberate chunking change.",
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "documents": {
            name: as_records(chunk_pdf(doc, chunker)) for name, doc in snapshot_docs().items()
        },
    }


def page_snapshot() -> dict[str, Any]:
    """Chunks of the page method: at 3600/80 every page is whole, at 1000/80 long ones are split."""
    return {
        f"{size}/80": {
            name: as_records(chunk_pdf(doc, PageChunker(ChunkSettings(chunk_size=size))))
            for name, doc in snapshot_docs().items()
        }
        for size in (3600, 1000)
    }


if __name__ == "__main__":
    for path, data in ((BASELINE, baseline()), (PAGE, page_snapshot())):
        path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path}")
