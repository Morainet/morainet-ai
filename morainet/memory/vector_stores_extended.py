"""Extended vector store backends: pgvector, Qdrant, FAISS, Milvus.

All backends are optional — the underlying library is lazy-imported and raises
``MemoryStoreError`` with an install hint when missing.
"""

from __future__ import annotations

import uuid
from typing import Any

from morainet.exceptions import MemoryStoreError
from morainet.identifiers import sql_with_identifier, validate_sql_identifier
from morainet.memory.base import VectorStore

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------------------
# PgVectorStore
# ---------------------------------------------------------------------------


class PgVectorStore(VectorStore):
    """Store vectors in PostgreSQL via the ``pgvector`` extension.

    Requires ``pip install morainet-ai[pgvector]`` and a running Postgres
    instance with the ``vector`` extension enabled.
    """

    def __init__(
        self,
        connection_string: str = "postgresql://localhost:5432/morainet",
        table_name: str = "morainet_vectors",
        dimension: int = 1536,
    ) -> None:
        try:
            import psycopg2
            from pgvector.psycopg2 import register_vector
        except ImportError as exc:
            raise MemoryStoreError(
                "PgVectorStore requires pgvector + psycopg2. "
                "Install with: pip install morainet-ai[pgvector]"
            ) from exc

        self._conn_string = connection_string
        # Interpolated into every statement, so it must be a plain identifier.
        try:
            self._table_name = validate_sql_identifier(table_name, what="table name")
        except ValueError as exc:
            raise MemoryStoreError(str(exc)) from exc
        if not isinstance(dimension, int) or dimension <= 0:
            raise MemoryStoreError(f"dimension must be a positive int, got {dimension!r}")
        self._dimension = dimension

        # Create table if not exists (synchronous init is fine here)
        conn = psycopg2.connect(connection_string)
        register_vector(conn)
        cur = conn.cursor()
        # `DIMENSION` is a validated positive int; `{table}` goes through
        # sql_with_identifier, which re-validates it.
        ddl = """
            CREATE TABLE IF NOT EXISTS {table} (
                id TEXT PRIMARY KEY,
                text TEXT NOT NULL,
                embedding vector(DIMENSION),
                meta JSONB DEFAULT '{{}}'
            )
            """.replace("DIMENSION", str(self._dimension))
        cur.execute(sql_with_identifier(ddl, table=self._table_name))
        # Create index if not exists
        cur.execute(
            sql_with_identifier(
                """
            CREATE INDEX IF NOT EXISTS {index} ON {table}
            USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)
            """,
                index=f"{self._table_name}_embedding_idx",
                table=self._table_name,
            )
        )
        conn.commit()
        cur.close()
        conn.close()

    def _connect(self) -> Any:
        import psycopg2
        from pgvector.psycopg2 import register_vector

        conn = psycopg2.connect(self._conn_string)
        register_vector(conn)
        return conn

    async def upsert(self, text: str, embedding: list[float], meta: dict[str, Any]) -> str:
        import json

        item_id = _make_id()
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            sql_with_identifier(
                "INSERT INTO {table} (id, text, embedding, meta) VALUES (%s, %s, %s, %s)",
                table=self._table_name,
            ),
            (item_id, text, embedding, json.dumps(meta or {})),
        )
        conn.commit()
        cur.close()
        conn.close()
        return item_id

    async def search(self, embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            sql_with_identifier(
                """
            SELECT id, text, meta, 1.0 - (embedding <=> %s::vector) AS score
            FROM {table}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
                table=self._table_name,
            ),
            (embedding, embedding, top_k),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [
            {"id": str(r[0]), "text": str(r[1]), "meta": r[2] if isinstance(r[2], dict) else {}, "score": float(r[3])}
            for r in rows
        ]

    async def delete(self, item_id: str) -> bool:
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            sql_with_identifier("DELETE FROM {table} WHERE id = %s", table=self._table_name),
            (item_id,),
        )
        deleted: bool = cur.rowcount > 0
        conn.commit()
        cur.close()
        conn.close()
        return deleted

    async def count(self) -> int:
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            sql_with_identifier("SELECT COUNT(*) FROM {table}", table=self._table_name)
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# QdrantStore
# ---------------------------------------------------------------------------


class QdrantStore(VectorStore):
    """Store vectors in Qdrant, local or cloud.

    Requires ``pip install morainet-ai[qdrant]``.
    """

    def __init__(
        self,
        url: str | None = None,
        path: str | None = None,
        collection: str = "morainet",
        dimension: int = 1536,
    ) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise MemoryStoreError(
                "QdrantStore requires qdrant-client. "
                "Install with: pip install morainet-ai[qdrant]"
            ) from exc

        if path:
            self._client = QdrantClient(path=path)
        else:
            self._client = QdrantClient(url=url or "http://localhost:6333")

        self._collection = collection
        self._dimension = dimension
        # Ensure collection
        collections = [c.name for c in self._client.get_collections().collections]
        if collection not in collections:
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
            )

    async def upsert(self, text: str, embedding: list[float], meta: dict[str, Any]) -> str:
        from qdrant_client.models import PointStruct

        item_id = _make_id()
        self._client.upsert(
            collection_name=self._collection,
            points=[
                PointStruct(
                    id=item_id,
                    vector=embedding,
                    payload={"text": text, "meta": meta or {}},
                )
            ],
        )
        return item_id

    async def search(self, embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        # `client.search()` was removed in qdrant-client 1.10; `query_points()` is
        # the supported call. Keep both so older installs keep working.
        if hasattr(self._client, "query_points"):
            response = self._client.query_points(
                collection_name=self._collection,
                query=embedding,
                limit=top_k,
            )
            points = response.points
        else:  # pragma: no cover - legacy client keeps the old method
            points = self._client.search(  # type: ignore[attr-defined]
                collection_name=self._collection,
                query_vector=embedding,
                limit=top_k,
            )
        return [
            {
                "id": str(r.id),
                "text": (r.payload or {}).get("text", ""),
                "meta": (r.payload or {}).get("meta", {}),
                "score": float(r.score),
            }
            for r in points
        ]

    async def delete(self, item_id: str) -> bool:
        # Qdrant reports "completed" even when nothing matched, so check first:
        # the VectorStore contract is "True if it existed".
        found = self._client.retrieve(collection_name=self._collection, ids=[item_id])
        if not found:
            return False
        try:
            response = self._client.delete(
                collection_name=self._collection,
                points_selector=[item_id],
            )
        except TypeError:  # pragma: no cover - legacy client wants PointIdsList
            from qdrant_client.models import PointIdsList

            response = self._client.delete(
                collection_name=self._collection,
                points_selector=PointIdsList(points=[item_id]),
            )
        return "completed" in str(getattr(response, "status", "")).lower()

    async def count(self) -> int:
        info = self._client.count(collection_name=self._collection)
        return int(info.count)

    def __len__(self) -> int:
        return int(self._client.count(collection_name=self._collection).count)


# ---------------------------------------------------------------------------
# FaissStore
# ---------------------------------------------------------------------------


class FaissStore(VectorStore):
    """Store vectors locally using FAISS for fast similarity search.

    Requires ``pip install morainet-ai[faiss]``.

    FAISS indexes are append-only and positional, so this store keeps the raw
    vectors and rebuilds the index when something is deleted — otherwise index
    positions stop matching ``_ids`` and searches return the wrong text. Metadata
    is persisted to a JSON sidecar next to the index (``<index_path>.meta.json``),
    without which a reloaded index cannot map ids back to documents.
    """

    def __init__(
        self,
        dimension: int = 1536,
        index_path: str | None = None,
    ) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise MemoryStoreError(
                "FaissStore requires faiss-cpu (or faiss-gpu). "
                "Install with: pip install morainet-ai[faiss]"
            ) from exc

        self._dimension = dimension
        self._index_path = index_path
        self._ids: list[str] = []
        self._metas: list[dict[str, Any]] = []
        self._texts: list[str] = []
        self._vectors: list[list[float]] = []
        self._index = faiss.IndexFlatIP(dimension)

        if index_path:
            self._load()

    def _as_matrix(self, embedding: list[float]) -> Any:
        import numpy as np

        return np.asarray([embedding], dtype="float32")

    def _rebuild(self) -> None:
        """Recreate the index from the vectors still held (deletes drop one)."""
        import faiss

        index = faiss.IndexFlatIP(self._dimension)
        if self._vectors:
            import numpy as np

            index.add(np.asarray(self._vectors, dtype="float32"))
        self._index = index

    def _meta_path(self) -> str:
        return f"{self._index_path}.meta.json"

    def _load(self) -> None:
        import json
        from pathlib import Path

        if not self._index_path:
            return
        meta_file = Path(self._meta_path())
        if not meta_file.exists():
            return
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
        self._ids = list(payload.get("ids", []))
        self._texts = list(payload.get("texts", []))
        self._metas = list(payload.get("metas", []))
        self._vectors = list(payload.get("vectors", []))
        # The sidecar carries the vectors, so rebuilding is cheaper and safer
        # than trusting the binary index to agree with it.
        self._rebuild()

    async def upsert(self, text: str, embedding: list[float], meta: dict[str, Any]) -> str:
        item_id = _make_id()
        self._ids.append(item_id)
        self._texts.append(text)
        self._metas.append(meta or {})
        self._vectors.append(list(embedding))
        # FAISS wants a positional float32 matrix, not a keyword list.
        self._index.add(self._as_matrix(embedding))
        return item_id

    async def search(self, embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        if not self._ids:
            return []
        k = min(top_k, len(self._ids))
        distances, indices = self._index.search(self._as_matrix(embedding), k)
        return [
            {
                "id": self._ids[idx],
                "text": self._texts[idx],
                "meta": self._metas[idx],
                "score": float(distances[0][i]),
            }
            for i, idx in enumerate(indices[0])
            if 0 <= idx < len(self._ids)
        ]

    async def delete(self, item_id: str) -> bool:
        try:
            position = self._ids.index(item_id)
        except ValueError:
            return False
        for column in (self._ids, self._texts, self._metas, self._vectors):
            column.pop(position)
        self._rebuild()
        return True

    async def count(self) -> int:
        return len(self._ids)

    def __len__(self) -> int:
        return len(self._ids)

    def save(self) -> None:
        """Persist the index and its metadata sidecar to disk.

        The index is serialized to bytes and written through Python's file API:
        ``faiss.write_index`` goes straight to C++ ``fopen``, which cannot open a
        path containing non-ASCII characters on Windows — i.e. every user whose
        home directory has a Chinese name.
        """
        if not self._index_path:
            return
        import json
        from pathlib import Path

        import faiss

        blob = faiss.serialize_index(self._index)
        Path(self._index_path).write_bytes(blob.tobytes())
        Path(self._meta_path()).write_text(
            json.dumps(
                {
                    "dimension": self._dimension,
                    "ids": self._ids,
                    "texts": self._texts,
                    "metas": self._metas,
                    "vectors": self._vectors,
                }
            ),
            encoding="utf-8",
        )

    def rebuild(self) -> None:
        """Drop tombstones by rebuilding the index from live vectors."""
        self._rebuild()


# ---------------------------------------------------------------------------
# MilvusStore
# ---------------------------------------------------------------------------


class MilvusStore(VectorStore):
    """Store vectors in Milvus / Zilliz Cloud.

    Requires ``pip install morainet-ai[milvus]``.
    """

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        token: str | None = None,
        collection: str = "morainet",
        dimension: int = 1536,
    ) -> None:
        try:
            from pymilvus import (
                Collection,
                CollectionSchema,
                DataType,
                FieldSchema,
                connections,
                utility,
            )
        except ImportError as exc:
            raise MemoryStoreError(
                "MilvusStore requires pymilvus. "
                "Install with: pip install morainet-ai[milvus]"
            ) from exc

        self._uri = uri
        self._token = token
        self._collection_name = collection
        self._dimension = dimension

        # Connect
        conn_kwargs: dict[str, Any] = {"alias": "default", "uri": uri}
        if token:
            conn_kwargs["token"] = token
        connections.connect(**conn_kwargs)

        # Create collection if not exists
        if not utility.has_collection(collection):
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=dimension),
                FieldSchema(name="meta", dtype=DataType.JSON),
            ]
            schema = CollectionSchema(fields, description="Morainet vector store")
            coll = Collection(collection, schema)
            # Create index
            index_params = {
                "metric_type": "IP",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128},
            }
            coll.create_index("embedding", index_params)
        else:
            coll = Collection(collection)

        self._collection = coll

    async def upsert(self, text: str, embedding: list[float], meta: dict[str, Any]) -> str:
        item_id = _make_id()
        self._collection.insert(
            [
                [item_id],
                [text],
                [embedding],
                [meta or {}],
            ]
        )
        self._collection.flush()
        return item_id

    async def search(self, embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        self._collection.load()
        results = self._collection.search(
            data=[embedding],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"nprobe": 10}},
            limit=top_k,
            output_fields=["id", "text", "meta"],
        )
        out: list[dict[str, Any]] = []
        for hits in results:
            for hit in hits:
                entity = hit.entity
                out.append(
                    {
                        "id": str(entity.get("id", "")),
                        "text": str(entity.get("text", "")),
                        "meta": entity.get("meta", {}) if isinstance(entity.get("meta"), dict) else {},
                        "score": float(hit.distance),
                    }
                )
        return out

    async def delete(self, item_id: str) -> bool:
        self._collection.delete(f'id == "{item_id}"')
        self._collection.flush()
        return True

    async def count(self) -> int:
        self._collection.flush()
        return int(self._collection.num_entities)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_STORE_REGISTRY: dict[str, type[VectorStore]] = {
    "pgvector": PgVectorStore,
    "qdrant": QdrantStore,
    "faiss": FaissStore,
    "milvus": MilvusStore,
}


def create_vector_store(backend: str, **kwargs: Any) -> VectorStore:
    """Create a vector store by name.

    Args:
        backend: One of ``inmemory``, ``chroma``, ``pgvector``, ``qdrant``, ``faiss``, ``milvus``.
        **kwargs: Passed through to the store constructor.

    Returns:
        A :class:`VectorStore` instance.

    Raises:
        ValueError: If *backend* is not recognised.
    """
    from morainet.memory.stores import ChromaStore, InMemoryVectorStore

    merged: dict[str, type[VectorStore]] = {
        "inmemory": InMemoryVectorStore,
        "chroma": ChromaStore,
        **_STORE_REGISTRY,
    }

    store_cls = merged.get(backend.lower())
    if store_cls is None:
        available = ", ".join(sorted(merged))
        raise ValueError(f"Unknown vector store backend '{backend}'. Available: {available}")
    return store_cls(**kwargs)


def list_vector_store_backends() -> list[str]:
    """Return the names of all registered vector store backends."""
    from morainet.memory.stores import ChromaStore, InMemoryVectorStore

    merged: dict[str, type[VectorStore]] = {
        "inmemory": InMemoryVectorStore,
        "chroma": ChromaStore,
        **_STORE_REGISTRY,
    }
    return sorted(merged)
