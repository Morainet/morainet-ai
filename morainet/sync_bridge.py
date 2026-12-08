"""Calling async APIs from sync code without the ``asyncio.run`` trap.

Every sync entry point in the framework (``Agent.run``, ``Chat.run``,
``Workflow.run`` …) is a thin wrapper over its async counterpart. When one of
those wrappers is called from inside a running event loop, ``asyncio.run`` raises
a generic ``RuntimeError`` *and* leaves the coroutine it was handed unawaited, so
the caller gets a confusing message plus a stray ``RuntimeWarning`` — and if the
warning is filtered, a silently dead call.

``run_sync`` checks first and fails with one actionable sentence instead.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from morainet.exceptions import MorainetError

T = TypeVar("T")


def run_sync(
    factory: Callable[[], Coroutine[Any, Any, T]],
    *,
    sync_name: str,
    async_name: str,
) -> T:
    """Run ``factory()`` on a fresh loop, refusing to nest inside a running one.

    ``factory`` is called only after the check, so no coroutine is created when
    the call is rejected.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())
    raise MorainetError(
        f"{sync_name}() was called from a running event loop; "
        f"use `await {async_name}(...)` instead"
    )
