from collections.abc import Callable

import numpy as np
import pytest

from chatboxrag import ConfigError
from chatboxrag.chunking import Chunk
from chatboxrag.store import ChromaStore, DocumentInfo

Embed = Callable[[str], list[float]]


def make_chunks(file_hash: str, *texts: str) -> list[Chunk]:
    return [
        Chunk(f"{file_hash}:{i}", text, f"{file_hash}.pdf", file_hash, i + 1, i + 1, text)
        for i, text in enumerate(texts)
    ]


def add(store: ChromaStore, embed: Embed, chunks: list[Chunk]) -> None:
    store.add(chunks, [embed(c.text) for c in chunks])


@pytest.fixture
def store(fake_embed: Embed) -> ChromaStore:
    store = ChromaStore()
    add(store, fake_embed, make_chunks("fruit", "apples and pears", "bananas are yellow"))
    add(store, fake_embed, make_chunks("space", "rockets fly to the moon"))
    return store


def test_adding_twice_makes_no_duplicates(store: ChromaStore, fake_embed: Embed) -> None:
    add(store, fake_embed, make_chunks("fruit", "apples and pears", "bananas are yellow"))
    assert store.count() == 3


def test_adding_again_with_fewer_chunks_drops_stale_ones(
    store: ChromaStore, fake_embed: Embed
) -> None:
    add(store, fake_embed, make_chunks("fruit", "apples, pears and yellow bananas"))
    assert store.count() == 2
    assert DocumentInfo("fruit.pdf", "fruit", 1) in store.documents()


def test_failed_add_keeps_old_data(store: ChromaStore) -> None:
    with pytest.raises(Exception, match="dimension"):
        store.add(make_chunks("fruit", "wrong size"), [[1.0, 2.0]])
    assert store.count() == 3


def test_most_similar_chunk_first_with_metadata(store: ChromaStore, fake_embed: Embed) -> None:
    hits = store.search(fake_embed("bananas are yellow"), k=3)

    assert hits[0].chunk == make_chunks("fruit", "apples and pears", "bananas are yellow")[1]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_score_is_cosine_similarity() -> None:
    store = ChromaStore()
    store.add(make_chunks("d", "same", "unrelated", "opposite"), [[1, 0], [0, 1], [-1, 0]])

    scores = [h.score for h in store.search([1, 0], k=10)]

    assert scores == pytest.approx([1.0, 0.0, -1.0], abs=1e-5)


def test_k_and_files_filter(store: ChromaStore, fake_embed: Embed) -> None:
    query = fake_embed("bananas")
    assert len(store.search(query, k=1)) == 1
    assert {h.chunk.file for h in store.search(query, k=5, files=["space.pdf"])} == {"space.pdf"}
    assert store.search(query, k=5, files=["missing.pdf"]) == []
    assert store.search(query, k=5, files=[]) == []


def test_documents_and_count(store: ChromaStore) -> None:
    assert store.documents() == [
        DocumentInfo("fruit.pdf", "fruit", 2),
        DocumentInfo("space.pdf", "space", 1),
    ]
    assert store.count() == 3


def test_remove_deletes_only_that_document(store: ChromaStore) -> None:
    store.remove("fruit")
    store.remove("unknown")

    assert store.documents() == [DocumentInfo("space.pdf", "space", 1)]


def test_stores_are_isolated(store: ChromaStore) -> None:
    other = ChromaStore()
    assert other.count() == 0
    assert other.documents() == []
    assert other.search([1.0] * 256, k=3) == []


def test_large_add_is_batched(monkeypatch: pytest.MonkeyPatch, fake_embed: Embed) -> None:
    store = ChromaStore()
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 2)
    add(store, fake_embed, make_chunks("many", "a", "b", "c", "d", "e"))
    assert store.count() == 5


def test_invalid_arguments(store: ChromaStore) -> None:
    with pytest.raises(ValueError, match="embeddings"):
        store.add(make_chunks("x", "one"), [])
    with pytest.raises(ConfigError):
        store.search([1.0] * 256, k=0)


# --- Chroma's in-memory index cache (store.memory_client) ---------------------------


def _vector_store(seed: int, n: int = 30) -> tuple[ChromaStore, np.ndarray]:
    vectors = np.random.default_rng(seed).random((n, 16), dtype=np.float32)
    store = ChromaStore()
    store.add(make_chunks(f"h{seed}", *[f"text {i}" for i in range(n)]), vectors.tolist())
    return store, vectors


def _right(store: ChromaStore, vectors: np.ndarray, seed: int) -> bool:
    snapshot_ok = len(store.snapshot()[0]) == len(vectors)
    hit = store.search(vectors[3].tolist(), k=1)[0].chunk.id
    return snapshot_ok and hit == f"h{seed}:3"


def test_an_old_store_stays_right_after_many_temporary_ones() -> None:
    # chromadb 1.5.9 with its own cache size broke the old store after about 40-60 others.
    old, old_vectors = _vector_store(0)
    for seed in range(1, 151):
        temporary, vectors = _vector_store(seed)
        assert _right(temporary, vectors, seed)
        temporary.close()
        if seed % 10 == 0:
            assert _right(old, old_vectors, 0), f"old store wrong after {seed} others"


def test_all_stores_share_one_client_with_the_large_cache() -> None:
    from chatboxrag.store import HNSW_CACHE_ENTRIES, memory_client

    assert ChromaStore()._client is ChromaStore()._client is memory_client()
    assert memory_client()._server.hnsw_cache_size == HNSW_CACHE_ENTRIES  # type: ignore[attr-defined]


def test_a_cache_that_cannot_be_enlarged_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from chromadb.api.shared_system_client import SharedSystemClient
    from chromadb.config import Settings

    from chatboxrag.store import _start_memory_system

    settings = Settings(anonymized_telemetry=False, is_persistent=False)
    small = SimpleNamespace(instance=lambda _cls: SimpleNamespace(hnsw_cache_size=100))
    monkeypatch.setattr(SharedSystemClient, "_identifier_to_system", {"ephemeral": small})
    with pytest.warns(RuntimeWarning, match="started before ChatboxRAG"):
        _start_memory_system(settings)

    def broken(_settings: Settings) -> None:
        raise AttributeError("changed inside chromadb")

    monkeypatch.setattr(SharedSystemClient, "_identifier_to_system", {})
    monkeypatch.setattr("chromadb.config.System", broken)
    with pytest.warns(RuntimeWarning, match="setting it failed"):
        _start_memory_system(settings)
