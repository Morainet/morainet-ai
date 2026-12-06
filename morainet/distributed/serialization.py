"""Restoring node callables from a queue payload.

A distributed DAG ships the node function to the worker, so an envelope is a
program by design. That makes the queue a **privileged** component: whoever can
write to it can run code. Nothing in this module changes that — a restricted
unpickler raises the bar, it does not sandbox.

What it does do is refuse the payloads that turn a careless deployment into
immediate remote code execution: ``find_class`` rejects the globals that lead to
command execution, and nodes whose function is importable never touch pickle at
all (import path is tried first).

Deployment guidance:

* Treat broker access as equivalent to shell access on the workers.
* Prefer registering node functions in an importable module — those restore
  without deserialising anything.
* ``MORAINET_DISTRIBUTED_STRICT=1`` disables the pickle fallback entirely, so a
  queue writer can only invoke functions that already exist on the worker.
"""

from __future__ import annotations

import base64
import os
import pickle
from typing import Any

from morainet.exceptions import MorainetError

#: Modules whose globals are never needed to rebuild a workflow node and are the
#: usual route from a sneaky pickle to a shell.
_DENIED_MODULES = frozenset({
    "subprocess",
    "pty",
    "ctypes",
    "runpy",
    "socket",
    "multiprocessing",
    "webbrowser",
})

#: Individual callables that give away execution or the filesystem even when the
#: module itself is legitimate.
_DENIED_GLOBALS = frozenset({
    ("os", "system"),
    ("os", "popen"),
    ("os", "spawnl"),
    ("os", "spawnle"),
    ("os", "spawnv"),
    ("os", "spawnve"),
    ("os", "execv"),
    ("os", "execve"),
    ("os", "execvp"),
    ("os", "execvpe"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("os", "removedirs"),
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "compile"),
    ("builtins", "__import__"),
    ("builtins", "breakpoint"),
    ("builtins", "open"),
    ("io", "open"),
    ("shutil", "rmtree"),
})


class UnsafePayloadError(MorainetError):
    """The payload tried to touch a global we refuse to load."""


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        root = module.split(".", 1)[0]
        if root in _DENIED_MODULES:
            raise UnsafePayloadError(
                f"refusing to load '{module}.{name}' from a task payload: "
                f"module '{root}' is not allowed in distributed functions"
            )
        if (module, name) in _DENIED_GLOBALS:
            raise UnsafePayloadError(
                f"refusing to load '{module}.{name}' from a task payload"
            )
        return super().find_class(module, name)


def strict_mode() -> bool:
    """True when the deployment forbids shipping code through the queue."""
    return os.environ.get("MORAINET_DISTRIBUTED_STRICT", "").strip() in {"1", "true", "yes"}


def encode_callable(func: Any) -> str:
    """Serialize a callable to base64 for transport, or ``""`` if unavailable."""
    try:
        import cloudpickle
    except ImportError:  # pragma: no cover - cloudpickle is a core dependency
        return ""
    return base64.b64encode(cloudpickle.dumps(func)).decode()


def decode_callable(payload: str) -> Any:
    """Restore a callable, refusing globals that enable command execution."""
    if strict_mode():
        raise UnsafePayloadError(
            "MORAINET_DISTRIBUTED_STRICT is set, so a task may only reference "
            "importable functions; refusing to deserialise a code payload"
        )
    try:
        raw = base64.b64decode(payload, validate=True)
    except (ValueError, TypeError) as exc:
        raise UnsafePayloadError(f"task payload is not valid base64: {exc}") from exc
    import io

    return _RestrictedUnpickler(io.BytesIO(raw)).load()
