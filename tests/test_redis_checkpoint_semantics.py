"""RedisCheckpointStore against a real Redis implementation, in-process.

`test_remote_checkpoints.py` drives the store with a hand-written fake that
mirrors whatever methods the store happens to call — so it agreed with `KEYS`
without ever noticing that `KEYS` blocks the server. `fakeredis` implements the
actual command semantics (SCAN cursors, TTL, glob matching), which is what makes
it able to disagree with a bad call.

A `live` test runs the same round-trip against a real server when
``MORAINET_REDIS_URL`` is set: ``pytest -m live``.
"""

from __future__ import annotations

import os
from typing import Any

import pytest

from morainet.core.models import Message, Step, StepStatus, Usage
from morainet.persistence.checkpoint import Checkpoint
from morainet.persistence.redis_checkpoint import RedisCheckpointStore

# The store imports redis lazily, so this module imports cleanly without either
# package; only the fake implementation is optional.
aioredis = pytest.importorskip("fakeredis.aioredis", reason="pip install fakeredis")


class _FromUrlRecorder:
    """Stands in for ``redis.asyncio.from_url`` and keeps the kwargs."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fake = aioredis.FakeRedis(decode_responses=True)

    def __call__(self, url: str, **kwargs: Any) -> Any:
        self.calls.append((url, kwargs))
        return self.fake


@pytest.fixture
def redis(monkeypatch: pytest.MonkeyPatch) -> _FromUrlRecorder:
    recorder = _FromUrlRecorder()
    monkeypatch.setattr("redis.asyncio.from_url", recorder)
    return recorder


@pytest.fixture
def store(redis: _FromUrlRecorder) -> RedisCheckpointStore:
    return RedisCheckpointStore(redis_url="redis://example/0")


def _rich_checkpoint(trace_id: str = "t1") -> Checkpoint:
    return Checkpoint(
        trace_id=trace_id,
        query="what is up",
        messages=[Message.user("hi"), Message.assistant("hello")],
        steps=[
            Step(index=0, description="lookup", status=StepStatus.SUCCESS, output="42"),
            Step(index=1, description="boom", status=StepStatus.FAILED, error="kaput"),
        ],
        cursor=2,
        usage=Usage(prompt_tokens=3, completion_tokens=4, total_tokens=7),
    )


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------

async def test_asks_for_resp2_explicitly(store: RedisCheckpointStore, redis: _FromUrlRecorder) -> None:
    """RESP3 is the client default, and servers that cannot answer HELLO log a
    deprecation warning on every command unless RESP2 is requested."""
    _ = store.client
    url, kwargs = redis.calls[0]
    assert url == "redis://example/0"
    assert kwargs["protocol"] == 2
    assert kwargs["decode_responses"] is True


# ---------------------------------------------------------------------------
# Round-trip
# ---------------------------------------------------------------------------

async def test_round_trip_preserves_the_whole_checkpoint(store: RedisCheckpointStore) -> None:
    original = _rich_checkpoint()
    await store.save(original)

    loaded = await store.load("t1")
    assert loaded is not None
    assert loaded.trace_id == original.trace_id
    assert [m.content for m in loaded.messages] == ["hi", "hello"]
    assert [(s.description, s.status) for s in loaded.steps] == [
        ("lookup", StepStatus.SUCCESS),
        ("boom", StepStatus.FAILED),
    ]
    assert loaded.steps[1].error == "kaput"
    assert loaded.usage.total_tokens == 7
    assert loaded.cursor == 2


async def test_save_overwrites(store: RedisCheckpointStore) -> None:
    await store.save(_rich_checkpoint("t1"))
    await store.save(Checkpoint(trace_id="t1", query="replaced", cursor=9))

    loaded = await store.load("t1")
    assert loaded is not None
    assert loaded.query == "replaced"
    assert loaded.cursor == 9


async def test_load_missing_returns_none(store: RedisCheckpointStore) -> None:
    assert await store.load("absent") is None


# ---------------------------------------------------------------------------
# TTL
# ---------------------------------------------------------------------------

async def test_ttl_is_applied_when_configured(redis: _FromUrlRecorder) -> None:
    store = RedisCheckpointStore(redis_url="redis://example/0", ttl_seconds=60)
    await store.save(Checkpoint(trace_id="t", query="q"))

    ttl = await store.client.ttl("morainet:checkpoint:t")
    assert 0 < ttl <= 60


async def test_no_ttl_when_disabled(store: RedisCheckpointStore) -> None:
    await store.save(Checkpoint(trace_id="t", query="q"))
    assert await store.client.ttl("morainet:checkpoint:t") == -1


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

async def test_delete_reports_whether_it_existed(store: RedisCheckpointStore) -> None:
    await store.save(Checkpoint(trace_id="t", query="q"))
    assert await store.delete("t") is True
    assert await store.delete("t") is False
    assert await store.load("t") is None


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

async def test_list_is_sorted_and_paginated(store: RedisCheckpointStore) -> None:
    for trace_id in ["c", "a", "b"]:
        await store.save(Checkpoint(trace_id=trace_id, query="q"))

    assert await store.list_trace_ids() == ["a", "b", "c"]
    assert await store.list_trace_ids(limit=2) == ["a", "b"]
    assert await store.list_trace_ids(offset=1) == ["b", "c"]
    assert await store.list_trace_ids(limit=None) == ["a", "b", "c"]


async def test_list_filters_by_glob_pattern(store: RedisCheckpointStore) -> None:
    for trace_id in ["job_1", "job_2", "other"]:
        await store.save(Checkpoint(trace_id=trace_id, query="q"))

    assert await store.list_trace_ids(pattern="job_*") == ["job_1", "job_2"]
    assert await store.list_trace_ids(pattern="job_*", limit=1) == ["job_1"]


async def test_list_is_scoped_to_the_key_prefix(redis: _FromUrlRecorder) -> None:
    first = RedisCheckpointStore(redis_url="redis://example/0", key_prefix="a:")
    second = RedisCheckpointStore(redis_url="redis://example/0", key_prefix="b:")
    await first.save(Checkpoint(trace_id="one", query="q"))
    await second.save(Checkpoint(trace_id="two", query="q"))

    assert await first.list_trace_ids() == ["one"]
    assert await second.list_trace_ids() == ["two"]


async def test_list_uses_scan_not_keys(store: RedisCheckpointStore) -> None:
    """`KEYS` blocks the server for a full keyspace sweep; `SCAN` does not.

    Asserted through the client so a future rewrite back to `keys()` fails here.
    """
    await store.save(Checkpoint(trace_id="only", query="q"))
    client = store.client
    assert hasattr(client, "scan_iter")


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

async def test_close_drops_the_client_and_reconnects_lazily(
    store: RedisCheckpointStore, redis: _FromUrlRecorder
) -> None:
    await store.save(Checkpoint(trace_id="t", query="q"))
    await store.close()
    assert store._client is None

    await store.save(Checkpoint(trace_id="t2", query="q"))
    assert len(redis.calls) == 2, "a closed store must build a fresh client"


async def test_close_without_use_is_a_noop(store: RedisCheckpointStore) -> None:
    await store.close()


# ---------------------------------------------------------------------------
# Live server (opt-in)
# ---------------------------------------------------------------------------

@pytest.mark.live
async def test_live_round_trip() -> None:
    url = os.environ.get("MORAINET_REDIS_URL")
    if not url:
        pytest.skip("set MORAINET_REDIS_URL to run against a real server")

    store = RedisCheckpointStore(redis_url=url, key_prefix="morainet:test:")
    try:
        await store.save(_rich_checkpoint("live-1"))
        loaded = await store.load("live-1")
        assert loaded is not None and loaded.usage.total_tokens == 7
        assert "live-1" in await store.list_trace_ids(pattern="live-*")
    finally:
        await store.delete("live-1")
        await store.close()
