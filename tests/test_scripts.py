"""Tests for the operational scripts.

`scripts/` sits outside the package, so nothing covered it: the eval runner could
drift from the CLI flags `overnight_eval.sh` passes, and `sync_wiki.sh` could stop
working, with no signal. These are the assertions that were missing.

The shell scripts are exercised for real — the wiki one against a local bare
repository, the overnight one against a stub `python` that records its argv.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
BASH = shutil.which("bash")
GIT = shutil.which("git")

needs_bash = pytest.mark.skipif(BASH is None, reason="bash not available")
needs_git = pytest.mark.skipif(GIT is None, reason="git not available")


def _load_soak_probe() -> Any:
    """scripts/ is not a package; load the module by path."""
    spec = importlib.util.spec_from_file_location("soak_probe", SCRIPTS / "soak_probe.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


soak = _load_soak_probe()


# ---------------------------------------------------------------------------
# soak_probe: growth accounting
# ---------------------------------------------------------------------------

def test_growth_skips_the_first_cycle() -> None:
    """Cycle 1 pays for imports and lazy singletons; measuring from it reports
    startup cost as a leak."""
    marks = [
        (30, 1000, 500),   # warm-up: object count is high because caches fill
        (60, 1100, 600),
        (90, 1150, 610),
    ]
    objects, rss = soak.growth(marks)
    assert objects == 10, "should measure 600 -> 610, not 500 -> 610"
    assert rss == 50


def test_growth_of_a_single_cycle_is_zero() -> None:
    objects, rss = soak.growth([(30, 1000, 500)])
    assert (objects, rss) == (0, 0)


def test_growth_without_psutil_reports_no_rss() -> None:
    marks = [(1, None, 90), (2, None, 100), (3, None, 105)]
    objects, rss = soak.growth(marks)
    assert objects == 5
    assert rss is None, "RSS growth must be absent, not zero, when unmeasured"


def test_growth_rejects_an_empty_sample() -> None:
    with pytest.raises(ValueError):
        soak.growth([])


def test_growth_reports_negative_delta() -> None:
    """Objects freed between cycles is the interesting good-news case."""
    assert soak.growth([(1, 100, 10), (2, 100, 20), (3, 100, 15)])[0] == -5


def test_rss_kb_returns_none_without_psutil(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "psutil", None)
    assert soak._rss_kb() is None


def test_probe_runs_one_cycle_and_prints_growth(capsys: pytest.CaptureFixture[str]) -> None:
    asyncio.run(soak.probe(repeat=1, cycles=1, task_id="tools/single-call"))
    out = capsys.readouterr().out
    assert "runs" in out and "objects" in out
    assert "object growth:" in out
    assert "100.0%" in out, f"a green single-task cycle should report 100%: {out}"


# ---------------------------------------------------------------------------
# overnight_eval.sh
# ---------------------------------------------------------------------------

def _run_overnight(tmp_path: Path, hours: str) -> subprocess.CompletedProcess[str]:
    """Run the script with a stub interpreter that records the argv it receives."""
    stub = tmp_path / "python-stub.sh"
    stub.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            printf '%s\\n' "$@" > "$ARGV_OUT"
            """
        ),
        encoding="utf-8",
    )
    stub.chmod(0o755)

    capture = tmp_path / "argv.txt"
    env = {
        **os.environ,
        "PYTHON": str(stub),
        "ARGV_OUT": str(capture),
        "OUT": str(tmp_path / "reports"),
        "HISTORY": str(tmp_path / "history.jsonl"),
        "LOG": str(tmp_path / "overnight.log"),
    }
    completed = subprocess.run(
        [BASH, str(SCRIPTS / "overnight_eval.sh"), hours],
        capture_output=True, text=True, env=env, timeout=60,
    )
    completed.argv = capture.read_text(encoding="utf-8").split("\n") if capture.exists() else []  # type: ignore[attr-defined]
    return completed


@needs_bash
@pytest.mark.parametrize(("hours", "minutes"), [("1", "60"), ("2", "120"), ("0.5", "30")])
def test_overnight_converts_hours_to_minutes(tmp_path: Path, hours: str, minutes: str) -> None:
    completed = _run_overnight(tmp_path, hours)
    assert completed.returncode == 0, completed.stderr
    argv = completed.argv  # type: ignore[attr-defined]
    assert "--minutes" in argv
    assert argv[argv.index("--minutes") + 1] == minutes
    assert "--repeat" in argv and "--history" in argv


@needs_bash
def test_overnight_passes_the_provider_through(tmp_path: Path) -> None:
    completed = _run_overnight(tmp_path, "1")
    argv = completed.argv  # type: ignore[attr-defined]
    assert argv[argv.index("--provider") + 1] == "scripted"


@needs_bash
@pytest.mark.parametrize("bad", ["abc", "1; system('touch pwned')", "-1", "1h"])
def test_overnight_rejects_non_numeric_hours(tmp_path: Path, bad: str) -> None:
    """The value used to be interpolated into an awk program — code execution
    from an argument, and garbage silently became a zero-minute run."""
    completed = _run_overnight(tmp_path, bad)
    assert completed.returncode == 2
    assert "non-negative number" in completed.stderr
    assert not (tmp_path / "reports").exists(), "must fail before doing any work"


@needs_bash
def test_overnight_rejects_zero_hours(tmp_path: Path) -> None:
    completed = _run_overnight(tmp_path, "0")
    assert completed.returncode == 2
    assert "minute" in completed.stderr


# ---------------------------------------------------------------------------
# sync_wiki.sh
# ---------------------------------------------------------------------------

def _git(*args: str, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(
        [GIT or "git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True
    )


@needs_bash
@needs_git
def test_sync_wiki_pushes_pages_and_is_idempotent(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki.git"
    _git("init", "--bare", "--initial-branch=main", str(wiki))

    env = {
        **os.environ,
        "WIKI_URL": str(wiki),
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }

    first = subprocess.run(
        [BASH, str(SCRIPTS / "sync_wiki.sh")],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert first.returncode == 0, first.stderr
    assert "已同步" in first.stdout

    # The page really landed in the remote.
    clone = tmp_path / "verify"
    _git("clone", "--quiet", str(wiki), str(clone))
    assert (clone / "Home.md").exists()

    # Running again changes nothing and says so.
    second = subprocess.run(
        [BASH, str(SCRIPTS / "sync_wiki.sh")],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert second.returncode == 0, second.stderr
    assert "无变更" in second.stdout


@needs_bash
def test_sync_wiki_fails_clearly_without_a_source_directory(tmp_path: Path) -> None:
    """Copies the script into a tree with no docs/wiki and checks the message."""
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPTS / "sync_wiki.sh", project / "scripts" / "sync_wiki.sh")

    completed = subprocess.run(
        [BASH, str(project / "scripts" / "sync_wiki.sh")],
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 1
    assert "找不到" in completed.stderr


@needs_bash
@needs_git
def test_sync_wiki_fails_clearly_with_no_pages(tmp_path: Path) -> None:
    """An empty docs/wiki used to make `cp *.md` fail with a glob error."""
    project = tmp_path / "project"
    (project / "scripts").mkdir(parents=True)
    (project / "docs" / "wiki").mkdir(parents=True)
    shutil.copy(SCRIPTS / "sync_wiki.sh", project / "scripts" / "sync_wiki.sh")

    completed = subprocess.run(
        [BASH, str(project / "scripts" / "sync_wiki.sh")],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "WIKI_URL": str(tmp_path / "unused.git")},
    )
    assert completed.returncode == 1
    assert "没有 .md" in completed.stderr


def test_probe_covers_the_whole_suite_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    """task_id=None is the default path: it must pick up every task, not one."""
    asyncio.run(soak.probe(repeat=1, cycles=1, task_id=None))
    out = capsys.readouterr().out
    assert "object growth:" in out
    assert "100.0%" in out, f"the scripted suite should be green: {out}"


def test_main_wires_arguments_through(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(
        sys, "argv",
        ["soak_probe.py", "--cycles", "1", "--repeat", "1", "--task", "tools/single-call"],
    )
    soak.main()
    out = capsys.readouterr().out
    assert "object growth:" in out
