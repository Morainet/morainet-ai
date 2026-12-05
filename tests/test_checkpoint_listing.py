"""Tests for ``CheckpointStore.list_trace_ids`` across the local stores.

The method is an optional capability: it must be implemented by the built-in
stores (so the CLI can export from a store) and must fail loudly — not
silently return an empty list — on stores that cannot enumerate.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from morainet.persistence.checkpoint import (
    Checkpoint,
    CheckpointStore,
    FileCheckpointStore,
    InMemoryCheckpointStore,
    SQLiteCheckpointStore,
)


def _checkpoint(trace_id: str) -> Checkpoint:
    return Checkpoint(trace_id=trace_id, query=f"query for {trace_id}")


class _OpaqueStore(CheckpointStore):
    """A minimal store that does not implement enumeration."""

    async def save(self, checkpoint: Checkpoint) -> None:
        return None

    async def load(self, trace_id: str) -> Checkpoint | None:
        return None


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

async def test_base_store_rejects_listing():
    with pytest.raises(NotImplementedError, match="does not support listing"):
        await _OpaqueStore().list_trace_ids()


# ---------------------------------------------------------------------------
# InMemory
# ---------------------------------------------------------------------------

async def test_inmemory_lists_newest_first():
    store = InMemoryCheckpointStore()
    for name in ("a", "b", "c"):
        await store.save(_checkpoint(name))
    assert await store.list_trace_ids() == ["c", "b", "a"]


async def test_inmemory_paging():
    store = InMemoryCheckpointStore()
    for name in ("a", "b", "c"):
        await store.save(_checkpoint(name))
    assert await store.list_trace_ids(limit=2) == ["c", "b"]
    assert await store.list_trace_ids(limit=2, offset=2) == ["a"]
    assert await store.list_trace_ids(limit=None, offset=1) == ["b", "a"]


async def test_inmemory_empty():
    assert await InMemoryCheckpointStore().list_trace_ids() == []


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------

async def test_file_lists_by_recency(tmp_path: Path):
    store = FileCheckpointStore(str(tmp_path))
    for idx, name in enumerate(["old", "mid", "new"]):
        await store.save(_checkpoint(name))
        # Distinct mtimes so ordering is deterministic on coarse filesystems.
        stamp = time.time() + idx
        os.utime(tmp_path / f"{name}.json", (stamp, stamp))

    assert await store.list_trace_ids() == ["new", "mid", "old"]
    assert await store.list_trace_ids(limit=1) == ["new"]
    assert await store.list_trace_ids(limit=1, offset=1) == ["mid"]


async def test_file_empty_directory(tmp_path: Path):
    assert await FileCheckpointStore(str(tmp_path)).list_trace_ids() == []


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------

async def test_sqlite_lists_newest_first(tmp_path: Path):
    store = SQLiteCheckpointStore(str(tmp_path / "cp.db"))
    try:
        for name in ("a", "b", "c"):
            await store.save(_checkpoint(name))
        assert await store.list_trace_ids() == ["c", "b", "a"]
    finally:
        store.close()


async def test_sqlite_paging(tmp_path: Path):
    store = SQLiteCheckpointStore(str(tmp_path / "cp.db"))
    try:
        for name in ("a", "b", "c"):
            await store.save(_checkpoint(name))
        assert await store.list_trace_ids(limit=2, offset=1) == ["b", "a"]
        assert await store.list_trace_ids(limit=None) == ["c", "b", "a"]
    finally:
        store.close()


async def test_sqlite_overwrite_does_not_duplicate(tmp_path: Path):
    store = SQLiteCheckpointStore(str(tmp_path / "cp.db"))
    try:
        await store.save(_checkpoint("a"))
        await store.save(_checkpoint("a"))
        assert await store.list_trace_ids() == ["a"]
    finally:
        store.close()
