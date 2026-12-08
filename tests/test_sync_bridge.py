"""Sync wrappers must fail loudly when called from async code.

`Agent.run` / `Workflow.run` are thin `asyncio.run` wrappers. Called from inside
a loop they used to raise a generic RuntimeError *and* leave the coroutine
unawaited — a confusing pair, and silent if warnings are filtered.
"""

from __future__ import annotations

import warnings

import pytest

from morainet import Agent
from morainet.exceptions import MorainetError
from morainet.providers import MockProvider
from morainet.sync_bridge import run_sync
from morainet.workflow import Workflow


async def test_agent_run_points_at_arun() -> None:
    agent = Agent(provider=MockProvider([]), max_steps=2)
    with pytest.raises(MorainetError, match=r"await agent\.arun"):
        agent.run("hi")


async def test_workflow_run_points_at_arun() -> None:
    wf = Workflow()
    wf.add_node("a", lambda ctx: 1)
    with pytest.raises(MorainetError, match=r"await workflow\.arun"):
        wf.run()


async def test_rejected_call_does_not_leak_an_unawaited_coroutine() -> None:
    """The helper takes a factory for exactly this reason."""
    wf = Workflow()
    wf.add_node("a", lambda ctx: 1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(MorainetError):
            wf.run()

    leaked = [w for w in caught if "never awaited" in str(w.message)]
    assert not leaked, f"a coroutine was created and abandoned: {leaked}"


def test_run_sync_works_without_a_loop() -> None:
    async def coro() -> int:
        return 7

    assert run_sync(coro, sync_name="x", async_name="y") == 7
