"""Hermetic eval harness for the agent runtime.

Run the same suite two ways:

* **scripted** (default) — no keys, no network; a red result means the runtime
  broke, not that a vendor changed a model.
* **real provider** — ``provider_factory`` swaps the model in and the checks
  become a capability probe.

Usage from Python::

    from morainet.eval import EvalRunner, core_suite

    tasks = core_suite()
    results = EvalRunner(tasks).run(repeat=5)
    print(sum(r.passed for r in results), "/", len(results))

Or from the shell::

    morainet eval run --repeat 20 --out evals/reports
"""

from morainet.eval.providers import provider_factory
from morainet.eval.report import EvalReport, TaskStats, build_report
from morainet.eval.runner import EvalRunner, RecordingProvider, TaskResult
from morainet.eval.suite import all_tags, core_suite, get_task, suite_ids
from morainet.eval.task import (
    Check,
    EvalOutcome,
    EvalTask,
    answer_contains,
    answer_equals,
    cache_saves_repeats,
    cached_steps,
    chunks_at_least,
    custom,
    failed_steps,
    failed_steps_at_least,
    no_failed_steps,
    prompt_contains,
    prompt_has_role,
    prompt_order,
    step_count,
    steps_terminal,
    tokens_at_least,
    tokens_at_most,
    tool_called,
    tool_sequence,
    tool_sequence_prefix,
)

__all__ = [
    "Check",
    "EvalOutcome",
    "EvalReport",
    "EvalRunner",
    "EvalTask",
    "RecordingProvider",
    "TaskResult",
    "TaskStats",
    "all_tags",
    "answer_contains",
    "answer_equals",
    "build_report",
    "cache_saves_repeats",
    "cache_saves_repeats",
    "cached_steps",
    "chunks_at_least",
    "core_suite",
    "custom",
    "failed_steps",
    "failed_steps_at_least",
    "get_task",
    "no_failed_steps",
    "prompt_contains",
    "prompt_has_role",
    "prompt_order",
    "provider_factory",
    "step_count",
    "steps_terminal",
    "suite_ids",
    "tokens_at_least",
    "tokens_at_most",
    "tool_called",
    "tool_sequence",
    "tool_sequence_prefix",
]
