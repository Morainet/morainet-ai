"""One contract, every vector store backend.

Each backend is exercised through the same assertions, so "supports Qdrant" means
the same thing as "supports InMemory". Backends that need a server (Postgres +
pgvector, Milvus) are not started here; their *absence* is covered by the
install-hint test at the bottom, and their behaviour is validated by
``pytest -m live`` when a server is around.

Why this file exists: `FaissStore.upsert` and `QdrantStore.search` were both
marked ✅ in the docs while being broken against current libraries (FAISS wants a
positional float32 matrix, qdrant-client 1.10 removed `client.search()`). Neither
had ever been executed. One shared contract is what catches that class of rot.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from morainet.memory.base import VectorStore
from morainet.memory.stores import InMemoryVectorStore

DIM = 4
DIAG = 1.0 / math.sqrt(2.0)

# Unit vectors so inner product == cosine and ordering is backend-independent.
CORPUS: list[tuple[str, list[float], dict[str, Any]]] = [
    ("alpha document", [1.0, 0.0, 0.0, 0.0], {"kind": "doc", "n": 1}),
    ("gamma document", [DIAG, DIAG, 0.0, 0.0], {"kind": "doc", "n": 2}),
    ("beta document", [0.0, 1.0, 0.0, 0.0], {"kind": "note", "n": 3}),
]
QUERY = [1.0, 0.0, 0.0, 0.0]


def _faiss(tmp_path: Any) -> VectorStore:
    pytest.importorskip("faiss", reason="pip install faiss-cpu")
    from morainet.memory.vector_stores_extended import FaissStore

    return FaissStore(dimension=DIM)


def _qdrant(tmp_path: Any) -> VectorStore:
    pytest.importorskip("qdrant_client", reason="pip install qdrant-client")
    from morainet.memory.vector_stores_extended import QdrantStore

    return QdrantStore(path=str(tmp_path / "qdrant"), collection="conformance", dimension=DIM)


def _chroma(tmp_path: Any) -> VectorStore:
    pytest.importorskip("chromadb", reason="pip install chromadb")
    from morainet.memory.stores import ChromaStore

    return ChromaStore(collection_name="conformance", persist_directory=str(tmp_path / "chroma"))


BACKENDS: list[tuple[str, Callable[[Any], VectorStore]]] = [
    ("inmemory", lambda tmp_path: InMemoryVectorStore()),
    ("faiss", _faiss),
    ("qdrant-local", _qdrant),
    ("chroma", _chroma),
]


@pytest.fixture(params=BACKENDS, ids=[name for name, _ in BACKENDS])
def store(request: pytest.FixtureRequest, tmp_path: Any) -> VectorStore:
    make = request.param[1]
    return make(tmp_path)


async def _seed(store: VectorStore) -> list[str]:
    return [await store.upsert(text, vector, meta) for text, vector, meta in CORPUS]


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

async def test_upsert_returns_unique_ids(store: VectorStore) -> None:
    ids = await _seed(store)
    assert len(set(ids)) == len(ids), "ids must be unique"
    assert all(isinstance(item_id, str) and item_id for item_id in ids)


async def test_count_tracks_upserts(store: VectorStore) -> None:
    assert await store.count() == 0
    await _seed(store)
    assert await store.count() == 3


async def test_search_is_empty_before_any_upsert(store: VectorStore) -> None:
    assert await store.search(QUERY, top_k=3) == []


async def test_search_orders_by_similarity_with_payload(store: VectorStore) -> None:
    await _seed(store)
    hits = await store.search(QUERY, top_k=3)

    assert [h["text"] for h in hits] == ["alpha document", "gamma document", "beta document"]
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert hits[1]["score"] == pytest.approx(DIAG, abs=1e-5)
    assert hits[0]["meta"]["n"] == 1
    assert hits[2]["meta"]["kind"] == "note"
    assert all(h["id"] for h in hits)


async def test_search_respects_top_k(store: VectorStore) -> None:
    await _seed(store)
    hits = await store.search(QUERY, top_k=2)
    assert len(hits) == 2
    assert hits[0]["text"] == "alpha document"


async def test_search_of_unknown_vector_returns_nothing_new(store: VectorStore) -> None:
    await _seed(store)
    hits = await store.search([0.0, 0.0, 1.0, 0.0], top_k=3)
    assert len(hits) == 3
    assert {h["text"] for h in hits} == {text for text, _, _ in CORPUS}


async def test_delete_removes_from_search_and_count(store: VectorStore) -> None:
    ids = await _seed(store)
    gamma_id = ids[1]

    assert await store.delete(gamma_id) is True
    assert await store.count() == 2

    hits = await store.search(QUERY, top_k=3)
    assert "gamma document" not in [h["text"] for h in hits]
    assert len(hits) == 2


async def test_delete_of_missing_id_reports_false(store: VectorStore) -> None:
    await _seed(store)
    assert await store.delete("does-not-exist") is False
    assert await store.count() == 3


async def test_delete_twice_reports_false_second_time(store: VectorStore) -> None:
    ids = await _seed(store)
    assert await store.delete(ids[0]) is True
    assert await store.delete(ids[0]) is False


async def test_upsert_after_delete_keeps_the_rest_intact(store: VectorStore) -> None:
    ids = await _seed(store)
    await store.delete(ids[1])              # drop gamma
    await store.upsert("delta document", [0.0, 0.0, 0.0, 1.0], {"kind": "doc"})

    hits = await store.search(QUERY, top_k=3)
    texts = [h["text"] for h in hits]
    assert texts[0] == "alpha document"
    assert "delta document" in texts
    assert "gamma document" not in texts
    assert await store.count() == 3


# ---------------------------------------------------------------------------
# Backend-specific behaviour worth pinning
# ---------------------------------------------------------------------------

async def test_faiss_persists_index_and_metadata(tmp_path: Any) -> None:
    """A reloaded FAISS index must still map ids back to documents."""
    pytest.importorskip("faiss", reason="pip install faiss-cpu")
    from morainet.memory.vector_stores_extended import FaissStore

    index_path = str(tmp_path / "index.faiss")
    first = FaissStore(dimension=DIM, index_path=index_path)
    await _seed(first)
    first.save()

    reopened = FaissStore(dimension=DIM, index_path=index_path)
    assert await reopened.count() == 3
    hits = await reopened.search(QUERY, top_k=1)
    assert hits[0]["text"] == "alpha document"
    assert hits[0]["meta"]["n"] == 1


async def test_faiss_delete_keeps_ids_aligned_with_index(tmp_path: Any) -> None:
    """Deleting the first vector must not shift every later result's text.

    The old implementation left the FAISS index untouched, so positions drifted
    and searches returned the wrong document — silent data corruption.
    """
    pytest.importorskip("faiss", reason="pip install faiss-cpu")
    from morainet.memory.vector_stores_extended import FaissStore

    store = FaissStore(dimension=DIM)
    ids = await _seed(store)
    await store.delete(ids[0])

    hits = await store.search(QUERY, top_k=2)
    assert [h["text"] for h in hits] == ["gamma document", "beta document"]


# ---------------------------------------------------------------------------
# Optional backends: absence must be explained, not silently wrong
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("module", "store_name"),
    [
        ("psycopg2", "PgVectorStore"),
        ("pgvector", "PgVectorStore"),
        ("pymilvus", "MilvusStore"),
    ],
)
def test_missing_dependency_raises_with_install_hint(
    module: str, store_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from morainet.exceptions import MemoryStoreError

    monkeypatch.setitem(__import__("sys").modules, module, None)
    module_attr = __import__("morainet.memory.vector_stores_extended", fromlist=[store_name])
    store_cls = getattr(module_attr, store_name)

    with pytest.raises(MemoryStoreError, match="Install with"):
        store_cls()
