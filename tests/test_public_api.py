"""Guard tests for the top-level public API surface.

``morainet/__init__.py`` re-exports a few hundred names. Listing a name in
``__all__`` without actually importing it produces a module that imports fine
but raises ``ImportError`` the moment a user writes ``from morainet import X``
— and ``from morainet import *`` silently skips it. These tests pin the
contract so that kind of drift fails in CI instead of in user code.

Regression case: ``SummarizingMemory`` and ``Tier`` were listed in ``__all__``
while never being imported at the top level.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import morainet

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_all_names_are_bound():
    missing = [name for name in morainet.__all__ if not hasattr(morainet, name)]
    assert missing == [], f"listed in __all__ but not importable from morainet: {missing}"


def test_all_has_no_duplicates():
    duplicates = sorted({n for n in morainet.__all__ if morainet.__all__.count(n) > 1})
    assert duplicates == [], f"duplicate entries in __all__: {duplicates}"


def test_all_contains_no_private_names():
    private = [n for n in morainet.__all__ if n.startswith("_") and n != "__version__"]
    assert private == [], f"private names in __all__: {private}"


def test_star_import_exposes_every_listed_name():
    namespace: dict[str, object] = {}
    exec("from morainet import *", namespace)
    missing = [name for name in morainet.__all__ if name not in namespace]
    assert missing == [], f"names skipped by `from morainet import *`: {missing}"


def test_version_matches_pyproject():
    metadata = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    assert morainet.__version__ == metadata["version"]


def test_documented_core_names_are_exported():
    """Names the README advertises must be reachable from the top level."""
    for name in (
        "Agent",
        "tool",
        "Message",
        "Role",
        "Step",
        "StepStatus",
        "ToolCall",
        "Usage",
        "Workflow",
        "ShortMemory",
        "LongMemory",
        "SummarizingMemory",
        "HierarchicalMemory",
        "TemporalMemory",
        "RAGPipeline",
        "KnowledgeBase",
        "Tier",
        "LoadBalancer",
        "ModelRouter",
    ):
        assert hasattr(morainet, name), f"documented name missing from top level: {name}"
