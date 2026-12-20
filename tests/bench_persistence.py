"""Timing of save, load and inspect (and export/import) for a synthetic index. Run by hand:

    python tests/bench_persistence.py [n_chunks] [dimension]

No Ollama and no real documents: random vectors and filler text. Not collected by pytest.
"""

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from chatboxrag import ChatboxRAG, inspect_index  # noqa: E402
from chatboxrag.chunking import Chunk  # noqa: E402
from chatboxrag.loaders import LoadedPDF, Page  # noqa: E402
from conftest import FakeChatModel, FakeEmbeddings  # noqa: E402


def build(n_chunks: int, dimension: int) -> ChatboxRAG:
    rng = np.random.default_rng(0)
    n_pages = max(n_chunks // 20, 1)
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]

    def text(n: int) -> str:
        return " ".join(words[int(i)] for i in rng.integers(0, len(words), n))

    pages = [Page(i + 1, text(120)) for i in range(n_pages)]
    doc = LoadedPDF("bench.pdf", "a" * 64, n_pages, pages)
    chunks = [
        Chunk(f"{'a' * 64}:{i}", t, "bench.pdf", "a" * 64, i % n_pages + 1, i % n_pages + 1, t)
        for i, t in ((i, text(130)) for i in range(n_chunks))
    ]
    vectors = rng.standard_normal((n_chunks, dimension)).astype(np.float32)
    chat = ChatboxRAG(FakeChatModel(), FakeEmbeddings())
    chat._store.add(chunks, vectors.tolist(), [doc])
    return chat


def timed(label: str, action, path: Path | None = None) -> object:  # type: ignore[no-untyped-def]
    start = time.perf_counter()
    result = action()
    seconds = time.perf_counter() - start
    size = ""
    if path is not None:
        total = (
            sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            if path.is_dir()
            else path.stat().st_size
        )
        size = f"  {total / 1e6:6.1f} MB"
    print(f"{label:<10} {seconds:6.2f} s{size}")
    return result


def main() -> None:
    n_chunks = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    dimension = int(sys.argv[2]) if len(sys.argv) > 2 else 768
    raw = n_chunks * dimension * 4 / 1e6
    print(f"{n_chunks} chunks x {dimension} numbers ({raw:.1f} MB raw vectors)")
    chat = timed("build", lambda: build(n_chunks, dimension))
    folder = Path(tempfile.mkdtemp()) / "save"
    try:
        timed("save", lambda: chat.save(folder), folder)  # type: ignore[attr-defined]
        timed("inspect", lambda: inspect_index(folder))
        timed(
            "load",
            lambda: ChatboxRAG.load(folder, llm=FakeChatModel(), embeddings=FakeEmbeddings()),
        )
        rag = folder.parent / "bench.rag"
        timed("export", lambda: chat.export(rag), rag)  # type: ignore[attr-defined]
        timed("inspect rag", lambda: inspect_index(rag))
        timed("import", lambda: ChatboxRAG(FakeChatModel(), FakeEmbeddings()).import_file(rag))
    finally:
        shutil.rmtree(folder.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
