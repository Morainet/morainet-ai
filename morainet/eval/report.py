"""Turn raw task results into a report you can actually read."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from morainet.eval.runner import TaskResult


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


@dataclass
class TaskStats:
    task_id: str
    runs: int
    passes: int
    elapsed_ms: list[float] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.runs if self.runs else 0.0

    @property
    def p50_ms(self) -> float:
        return _percentile(self.elapsed_ms, 0.5)

    @property
    def p95_ms(self) -> float:
        return _percentile(self.elapsed_ms, 0.95)

    @property
    def mean_tokens(self) -> float:
        return statistics.fmean(self.tokens) if self.tokens else 0.0

    @property
    def flaky(self) -> bool:
        return 0 < self.passes < self.runs


@dataclass
class EvalReport:
    label: str
    repeat: int
    started_at: datetime
    finished_at: datetime
    results: list[TaskResult]

    # --- aggregates -------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def skipped(self) -> int:
        return sum(1 for r in self.results if r.skipped)

    @property
    def executed(self) -> int:
        """Runs that actually measured something (skipped tasks excluded)."""
        return self.total - self.skipped

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.executed if self.executed else 0.0

    @property
    def duration_s(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()

    def by_task(self) -> list[TaskStats]:
        buckets: dict[str, TaskStats] = {}
        for result in self.results:
            if result.skipped:
                continue
            stats = buckets.setdefault(result.task_id, TaskStats(result.task_id, 0, 0))
            stats.runs += 1
            stats.passes += int(result.passed)
            stats.elapsed_ms.append(result.elapsed_ms)
            stats.tokens.append(result.tokens)
        return sorted(buckets.values(), key=lambda s: (s.pass_rate, s.task_id))

    def by_tag(self) -> dict[str, tuple[int, int]]:
        buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for result in self.results:
            if result.skipped:
                continue
            for tag in result.tags:
                buckets[tag][0] += 1
                buckets[tag][1] += int(result.passed)
        return {tag: (passes, runs) for tag, (runs, passes) in buckets.items()}

    def skipped_tasks(self) -> list[str]:
        return sorted({r.task_id for r in self.results if r.skipped})

    def flaky_tasks(self) -> list[str]:
        return [s.task_id for s in self.by_task() if s.flaky]

    def failures(self) -> list[TaskResult]:
        return [r for r in self.results if not r.passed and not r.skipped]

    # --- serialisation ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "repeat": self.repeat,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat(),
            "duration_s": round(self.duration_s, 3),
            "total": self.total,
            "executed": self.executed,
            "skipped": self.skipped,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "skipped_tasks": self.skipped_tasks(),
            "tasks": [
                {
                    "task_id": s.task_id,
                    "runs": s.runs,
                    "passes": s.passes,
                    "pass_rate": round(s.pass_rate, 4),
                    "p50_ms": round(s.p50_ms, 2),
                    "p95_ms": round(s.p95_ms, 2),
                    "mean_tokens": round(s.mean_tokens, 2),
                    "flaky": s.flaky,
                }
                for s in self.by_task()
            ],
            "tags": {
                tag: {"passes": passes, "runs": runs}
                for tag, (passes, runs) in sorted(self.by_tag().items())
            },
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown(self, max_failures: int = 15) -> str:
        lines = [
            f"# Morainet eval — {self.label}",
            "",
            f"- started: `{self.started_at.astimezone():%Y-%m-%d %H:%M:%S}`",
            f"- repeat: {self.repeat} · runs: {self.total} · executed: {self.executed} "
            f"· duration: {self.duration_s:.1f}s",
            f"- **pass rate: {self.pass_rate:.1%}** ({self.passed}/{self.executed})"
            + (f" · {self.skipped} skipped" if self.skipped else ""),
            "",
            "## Tasks",
            "",
            "| Task | Runs | Pass | Rate | p50 ms | p95 ms | Tokens |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for stats in self.by_task():
            marker = " :warning:" if stats.flaky else ""
            lines.append(
                f"| `{stats.task_id}`{marker} | {stats.runs} | {stats.passes} "
                f"| {stats.pass_rate:.0%} | {stats.p50_ms:.1f} | {stats.p95_ms:.1f} "
                f"| {stats.mean_tokens:.0f} |"
            )

        lines += ["", "## Tags", "", "| Tag | Pass | Rate |", "| --- | ---: | ---: |"]
        for tag, (passes, runs) in sorted(self.by_tag().items()):
            rate = passes / runs if runs else 0.0
            lines.append(f"| `{tag}` | {passes}/{runs} | {rate:.0%} |")

        flaky = self.flaky_tasks()
        if flaky:
            lines += ["", "## Flaky (passes sometimes — treat as unstable)", ""]
            lines += [f"- `{task}`" for task in flaky]

        skipped = self.skipped_tasks()
        if skipped:
            lines += [
                "",
                "## Skipped (scripted-only scenario, real provider in use)",
                "",
            ]
            lines += [f"- `{task}`" for task in skipped]

        failures = self.failures()
        if failures:
            lines += ["", f"## Failures ({len(failures)} of {self.executed} runs)", ""]
            seen: dict[str, int] = defaultdict(int)
            for failure in failures:
                key = f"{failure.task_id} :: {'; '.join(failure.failures) or failure.error or '?'}"
                seen[key] += 1
            for key, count in sorted(seen.items(), key=lambda kv: -kv[1])[:max_failures]:
                lines.append(f"- **{count}x** {key}")
        else:
            lines += ["", "No failures."]

        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path, stem: str | None = None) -> tuple[Path, Path]:
        """Write ``<stem>.json`` + ``<stem>.md`` and return both paths."""
        directory = Path(out_dir)
        directory.mkdir(parents=True, exist_ok=True)
        # Local time in the filename: humans look for "the run from last night".
        name = stem or f"eval-{self.started_at.astimezone():%Y%m%d-%H%M%S}"
        json_path = directory / f"{name}.json"
        md_path = directory / f"{name}.md"
        json_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md_path.write_text(self.to_markdown(), encoding="utf-8")
        return json_path, md_path

    def append_history(self, path: str | Path) -> Path:
        """Append a one-line summary so overnight runs build a trend series."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "finished_at": self.finished_at.isoformat(),
            "label": self.label,
            "repeat": self.repeat,
            "total": self.total,
            "executed": self.executed,
            "skipped": self.skipped,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "duration_s": round(self.duration_s, 3),
            "failing": sorted({r.task_id for r in self.failures()}),
            "flaky": self.flaky_tasks(),
        }
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return target


def build_report(label: str, repeat: int, results: list[TaskResult], started_at: datetime) -> EvalReport:
    return EvalReport(
        label=label,
        repeat=repeat,
        started_at=started_at,
        finished_at=datetime.now(timezone.utc),
        results=results,
    )
