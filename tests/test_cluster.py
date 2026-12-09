"""AgentCluster membership, routing and failure detection, over a fake broker.

The cluster is the part of `distributed/` with the least coverage and the most
ways to be quietly wrong: membership is gossip, so a bug shows up as two nodes
disagreeing about who owns a session rather than as an exception. `fakeredis`
gives two cluster nodes one shared channel, so the gossip is actually exercised.

Four things were broken before this file existed:

* the node never registered itself as a member, so a session the ring assigned
  to it could not be routed (or acquired) locally;
* heartbeats were published but never persisted, while rehydration read a key
  nobody wrote — a joining node saw an empty cluster and computed a different
  ring than its peers;
* `MEMBER_TTL` was defined and unused, so a crashed peer stayed ONLINE forever;
* `leave()` cancelled its loops without awaiting them, and left itself in its
  own ring.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Callable
from typing import Any

import pytest

fakeredis = pytest.importorskip("fakeredis", reason="pip install fakeredis")
import fakeredis.aioredis as aioredis  # noqa: E402

from morainet.distributed.cluster import (  # noqa: E402
    CHANNEL_HEARTBEAT,
    CHANNEL_MEMBERSHIP,
    HEARTBEAT_INTERVAL,
    MEMBER_KEY_PREFIX,
    MEMBER_TTL,
    AgentCluster,
    ClusterMember,
    MemberStatus,
)


def _cluster(server: Any, node_id: str, **kwargs: Any) -> AgentCluster:
    """A cluster wired to the shared fake broker instead of a real Redis."""
    cluster = AgentCluster(node_id=node_id, virtual_nodes=64, **kwargs)

    async def _get_client() -> Any:
        if cluster._client is None:
            cluster._client = aioredis.FakeRedis(server=server, decode_responses=True)
            cluster._pubsub = cluster._client.pubsub()
            await cluster._pubsub.subscribe(CHANNEL_MEMBERSHIP, CHANNEL_HEARTBEAT)
        return cluster._client

    cluster._get_client = _get_client  # type: ignore[method-assign]
    return cluster


async def _wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


@pytest.fixture
async def broker() -> Any:
    return fakeredis.FakeServer()


@pytest.fixture
async def node_a(broker: Any) -> Any:
    cluster = _cluster(broker, "node-a")
    await cluster.join()
    yield cluster
    await cluster.leave()


# ---------------------------------------------------------------------------
# Membership
# ---------------------------------------------------------------------------

async def test_a_joined_node_is_a_member_of_itself(node_a: AgentCluster) -> None:
    """The ring always contains this node, so routing must be able to resolve it."""
    assert node_a.members[node_a.node_id] is node_a.self_member
    assert node_a.online_count == 1


async def test_join_persists_a_member_key_with_a_ttl(node_a: AgentCluster) -> None:
    key = f"{MEMBER_KEY_PREFIX}node-a"
    assert await node_a._client.get(key) is not None
    assert 0 < await node_a._client.ttl(key) <= MEMBER_TTL


async def test_a_late_joiner_rehydrates_existing_members(broker: Any, node_a: AgentCluster) -> None:
    """Without the persisted key the newcomer starts blind: its ring lacks node-a
    and it routes the same session somewhere else."""
    late = _cluster(broker, "node-b")
    try:
        await late.join()
        assert "node-a" in late.members, "membership was not rehydrated from Redis"
        assert set(late.ring.members) == {"node-a", "node-b"}
    finally:
        await late.leave()


async def test_members_converge_through_the_broker(broker: Any, node_a: AgentCluster) -> None:
    peer = _cluster(broker, "node-b")
    try:
        await peer.join()
        assert await _wait_until(lambda: "node-b" in node_a.members), (
            f"node-a never learned about node-b: {list(node_a.members)}"
        )
    finally:
        await peer.leave()


async def test_two_nodes_agree_on_routing(broker: Any, node_a: AgentCluster) -> None:
    """The point of the ring: independent nodes must place a session identically."""
    peer = _cluster(broker, "node-b")
    try:
        await peer.join()
        await _wait_until(lambda: len(node_a.members) == 2 and len(peer.members) == 2)
        traces = [f"trace-{i}" for i in range(40)]
        assert [node_a.ring.get_node(t) for t in traces] == [
            peer.ring.get_node(t) for t in traces
        ]
    finally:
        await peer.leave()


# ---------------------------------------------------------------------------
# Session routing
# ---------------------------------------------------------------------------

def _trace_owned_by(cluster: AgentCluster, node_id: str) -> str:
    for i in range(500):
        trace_id = f"trace-{i}"
        if cluster.ring.get_node(trace_id) == node_id:
            return trace_id
    raise AssertionError("no trace hashed to the node" if node_id else "empty ring")


async def test_a_session_is_routable_to_the_node_that_owns_it(node_a: AgentCluster) -> None:
    trace_id = _trace_owned_by(node_a, node_a.node_id)
    member = node_a.route_session(trace_id)
    assert member is not None, "a session owned by this node must resolve to it"
    assert member.node_id == node_a.node_id
    assert node_a.is_local_session(trace_id) is True


async def test_acquire_and_release_track_active_sessions(node_a: AgentCluster) -> None:
    trace_id = _trace_owned_by(node_a, node_a.node_id)

    assert node_a.acquire_session(trace_id) is True
    assert node_a.self_member.active_sessions == 1
    node_a.release_session(trace_id)
    assert node_a.self_member.active_sessions == 0

    node_a.release_session(trace_id)  # idempotent, never negative
    assert node_a.self_member.active_sessions == 0


async def test_acquire_refuses_when_full(node_a: AgentCluster) -> None:
    node_a.self_member.capacity = 1
    trace_id = _trace_owned_by(node_a, node_a.node_id)
    assert node_a.acquire_session(trace_id) is True
    assert node_a.acquire_session("another-trace") is False


async def test_routing_is_empty_before_joining() -> None:
    cluster = AgentCluster(node_id="solo")
    # Self is a member, but the ring has not been rebuilt yet.
    assert cluster.route_session("anything") is None


# ---------------------------------------------------------------------------
# Leaving and rejoining
# ---------------------------------------------------------------------------

async def test_leave_removes_the_node_from_members_and_ring(broker: Any) -> None:
    cluster = _cluster(broker, "node-a")
    await cluster.join()
    await cluster.leave()

    assert cluster.node_id not in cluster.members
    assert cluster.node_id not in cluster.ring.members, "a departed node must not route to itself"
    assert cluster._heartbeat_task is None and cluster._listen_task is None


async def test_leave_does_not_leave_tasks_running(broker: Any) -> None:
    cluster = _cluster(broker, "node-a")
    await cluster.join()
    tasks = [cluster._heartbeat_task, cluster._listen_task]
    await cluster.leave()
    assert all(task.done() for task in tasks), "loops outlived leave()"


async def test_rejoining_returns_the_node_to_online(broker: Any) -> None:
    cluster = _cluster(broker, "node-a")
    await cluster.join()
    await cluster.leave()
    await cluster.join()
    try:
        assert cluster.self_member.status == MemberStatus.ONLINE
        assert cluster.node_id in cluster.ring.members
    finally:
        await cluster.leave()


# ---------------------------------------------------------------------------
# Failure detection
# ---------------------------------------------------------------------------

async def test_reaping_drops_a_silent_peer(broker: Any, node_a: AgentCluster) -> None:
    silent = ClusterMember(node_id="node-dead")
    silent.last_heartbeat = time.time() - MEMBER_TTL - 1
    node_a._members["node-dead"] = silent
    node_a._rebuild_ring()
    assert "node-dead" in node_a.ring.members

    await node_a._reap_dead_members()

    assert "node-dead" not in node_a.members
    assert "node-dead" not in node_a.ring.members, "a dead peer must leave the ring"
    assert node_a.node_id in node_a.ring.members


async def test_reaping_keeps_a_live_peer(node_a: AgentCluster) -> None:
    live = ClusterMember(node_id="node-alive")
    live.last_heartbeat = time.time()
    node_a._members["node-alive"] = live

    await node_a._reap_dead_members()

    assert "node-alive" in node_a.members


async def test_reaping_never_drops_this_node(node_a: AgentCluster) -> None:
    node_a.self_member.last_heartbeat = time.time() - 10 * MEMBER_TTL
    await node_a._reap_dead_members()
    assert node_a.node_id in node_a.members


async def test_a_heartbeat_refreshes_liveness(node_a: AgentCluster) -> None:
    before = time.time()
    await node_a._heartbeat()
    assert node_a.self_member.last_heartbeat >= before


async def test_the_heartbeat_loop_tolerates_a_broken_broker(
    broker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broker hiccup must not kill the loop — the node would go silent."""
    cluster = _cluster(broker, "node-a")
    calls: list[int] = []

    async def flaky() -> None:
        calls.append(1)
        raise ConnectionError("broker down")

    monkeypatch.setattr(cluster, "_heartbeat", flaky)
    monkeypatch.setattr("morainet.distributed.cluster.HEARTBEAT_INTERVAL", 0.01)
    await cluster.join()
    try:
        assert await _wait_until(lambda: len(calls) >= 3, timeout=2.0), (
            "the loop stopped after the first failure"
        )
        assert cluster._heartbeat_task is not None and not cluster._heartbeat_task.done()
    finally:
        await cluster.leave()


# ---------------------------------------------------------------------------
# Rehydration details
# ---------------------------------------------------------------------------

async def test_rehydration_ignores_this_nodes_own_key(node_a: AgentCluster) -> None:
    await node_a._rebuild_from_redis()
    assert set(node_a.members) == {node_a.node_id}


async def test_rehydration_survives_a_broken_broker(
    broker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = _cluster(broker, "node-a")

    async def broken() -> Any:
        raise ConnectionError("broker down")

    monkeypatch.setattr(cluster, "_get_client", broken)
    await cluster._rebuild_from_redis()  # must not raise
    assert set(cluster.members) == {cluster.node_id}


async def test_heartbeat_interval_is_shorter_than_the_ttl() -> None:
    """Otherwise every node expires its peers between two beats."""
    assert HEARTBEAT_INTERVAL < MEMBER_TTL


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------

async def test_client_requests_resp2(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same reason as the checkpoint store: RESP3 is the client default, and
    servers without HELLO log a warning per command."""
    captured: dict[str, Any] = {}

    def fake_from_url(url: str, **kwargs: Any) -> Any:
        captured["url"] = url
        captured["kwargs"] = kwargs

        class _Client:
            def pubsub(self) -> Any:
                class _PubSub:
                    async def subscribe(self, *channels: str) -> None:
                        captured["channels"] = channels

                return _PubSub()

        return _Client()

    monkeypatch.setattr("redis.asyncio.from_url", fake_from_url)
    cluster = AgentCluster(node_id="n1", redis_url="redis://example/0")
    await cluster._get_client()

    assert captured["kwargs"]["protocol"] == 2
    assert captured["kwargs"]["decode_responses"] is True
    assert captured["channels"] == (CHANNEL_MEMBERSHIP, CHANNEL_HEARTBEAT)


async def test_missing_redis_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "redis", None)
    monkeypatch.setitem(sys.modules, "redis.asyncio", None)
    cluster = AgentCluster(node_id="n1")
    with pytest.raises(ImportError, match="morainet-ai\\[redis\\]"):
        await cluster._get_client()
