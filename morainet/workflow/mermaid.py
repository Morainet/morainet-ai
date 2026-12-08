"""Mermaid node identifiers.

Mermaid node ids must match ``[A-Za-z_][A-Za-z0-9_]*``. Workflow node names are
arbitrary strings — spaces, dots, dashes, CJK — and emitting ``fetch data --> x``
produces a diagram Mermaid refuses to parse, with no error on our side. The
translation lives here so every exporter agrees on it.
"""

from __future__ import annotations

import re

_SAFE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNSAFE = re.compile(r"[^A-Za-z0-9_]")


def _escape_label(name: str) -> str:
    # Mermaid uses #quot; for a double quote inside a quoted label.
    return name.replace('"', "#quot;")


class MermaidNames:
    """Maps node names to unique Mermaid ids, keeping the original as a label."""

    def __init__(self, names: list[str] | tuple[str, ...]) -> None:
        self._ids: dict[str, str] = {}
        used: set[str] = set()
        for name in names:
            self._ids[name] = self._assign(name, used)

    @staticmethod
    def _assign(name: str, used: set[str]) -> str:
        if _SAFE.fullmatch(name) and name not in used:
            used.add(name)
            return name
        base = _UNSAFE.sub("_", name)
        if not base or not _SAFE.match(base):
            base = f"n_{base}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        return candidate

    def id(self, name: str) -> str:
        """The bare id — for ``class`` / ``click`` statements."""
        return self._ids[name]

    def ref(self, name: str) -> str:
        """Node reference for edge/statement position, with a label if needed."""
        node_id = self._ids[name]
        return node_id if node_id == name else f'{node_id}["{_escape_label(name)}"]'
