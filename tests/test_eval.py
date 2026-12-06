"""Tests for the eval harness itself.

Two jobs: keep the built-in suite green, and prove the harness actually *fails*
when the thing it measures misbehaves — a suite that cannot go red is a
dashboard with the needle glued in place.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from morainet.core.agent import Agent
from morainet.core.models import AgentResult, Usage
from morainet.eval import (
    EvalOutcome,
    EvalRunner,
    EvalTask,
    RecordingProvider,
    TaskResult,
    answer_contains,
    build_report,
    core_suite,
    failed_steps_at_least,
    provider_factory,
    step_count,
    tool_sequence,
)
from morainet.eval.report import EvalReport
from morainet.providers.mock import MockProvider


async def test_scripted_only_tasks_are_skipped_with_real_provider():
    """Scenarios that assert on a script's exact tool calls must not go red.

    With a real provider plugged in, "the model behaved differently than the
    script" is not a framework defect — those tasks are skipped, not failed.
    """
    tasks = core_suite()
    results = await EvalRunner(tasks, provider_factory=lambda: MockProvider()).arun()
    skipped = [r.task_id for r in results if r.skipped]
    expected = {t.id for t in tasks if t.scripted_only}
    assert set(skipped) == expected
    assert expected, "expected some tasks to be scripted-only"


async def test_most_tasks_survive_a_real_provider():
    """The suite must not collapse to a handful of probes under a real model.

    Regression guard: six tasks used to be skipped outright, and a later
    refactor scripted the *whole* conversation so the model was never called at
    all. Both look green and measure nothing.
    """
    tasks = core_suite()
    results = await EvalRunner(tasks, provider_factory=lambda: MockProvider()).arun()
    executed = [r for r in results if not r.skipped]
    assert len(executed) >= 12, f"only {len(executed)} task(s) actually ran"


async def test_scripted_prefix_hands_the_rest_to_the_model():
    """The scaffolding pins the first turn, then the inner provider takes over."""
    from morainet.eval.providers import ScriptedPrefixProvider

    inner = RecordingProvider(MockProvider([]))
    provider = ScriptedPrefixProvider(
        [_resp('{"pinned": true}')],
        inner,
    )
    agent = Agent(provider=provider)
    [chunk async for chunk in agent.astream("hello")]

    assert provider._prefix == []          # the scripted turn was consumed
    assert inner.calls, "inner provider never called after the script ran out"


async def test_skipped_runs_are_excluded_from_pass_rate():
    report = build_report(
        "ollama:test",
        1,
        [_result("real", True), TaskResult(
            task_id="scripted", tags=("tools",), iteration=0, passed=False, skipped=True,
        )],
        datetime.now(timezone.utc),
    )
    assert report.total == 2
    assert report.executed == 1
    assert report.skipped == 1
    assert report.pass_rate == 1.0          # skipped does not drag the rate down
    assert report.failures() == []
    assert report.skipped_tasks() == ["scripted"]
    assert "1 skipped" in report.to_markdown()


# ---------------------------------------------------------------------------
# The suite must be green in scripted mode
# ---------------------------------------------------------------------------

async def test_core_suite_is_green():
    results = await EvalRunner(core_suite()).arun()
    failed = [(r.task_id, r.failures) for r in results if not r.passed]
    assert failed == [], f"built-in suite regressions: {failed}"
    assert len(results) == len(core_suite())


async def test_core_suite_is_stable_across_repeats():
    """A task must not drift when the same object runs again.

    Regression guard: two tasks used to accumulate state in a closure (a
    captured `seen` list), so repeat 2 and 3 failed an otherwise deterministic
    scenario.
    """
    tasks = core_suite()
    results = await EvalRunner(tasks).arun(repeat=3)
    failed = [(r.task_id, r.iteration, r.failures) for r in results if not r.passed]
    assert failed == [], f"non-deterministic across repeats: {failed}"
    assert len(results) == len(tasks) * 3


async def test_tag_filter_narrows_suite():
    tools_only = core_suite(tags=["tools"])
    assert tools_only, "expected at least one tool task"
    assert all("tools" in task.tags for task in tools_only)


# ---------------------------------------------------------------------------
# Negative controls — the harness must be able to go red
# ---------------------------------------------------------------------------

def _trivial_task(*, answer: str = "hello", checks=None) -> EvalTask:
    def build(provider):
        return Agent(provider=provider or MockProvider([_resp(answer)]))

    return EvalTask(
        id="self/trivial",
        query="say hello",
        build=build,
        checks=checks if checks is not None else [answer_contains(answer)],
    )


def _resp(content: str):
    from morainet.core.models import ChatResponse, Message

    return ChatResponse(
        message=Message.assistant(content),
        usage=Usage(total_tokens=3),
        model="scripted",
        finish_reason="stop",
    )


async def test_wrong_answer_fails_and_names_the_check():
    task = _trivial_task(checks=[answer_contains("goodbye")])
    [result] = await EvalRunner([task]).arun()
    assert not result.passed
    assert any("answer-contains" in failure for failure in result.failures)


async def test_wrong_tool_expectation_fails():
    task = _trivial_task(answer="no tools used", checks=[tool_sequence("search")])
    [result] = await EvalRunner([task]).arun()
    assert not result.passed
    assert any("tool sequence" in failure for failure in result.failures)


async def test_step_count_expectation_is_enforced():
    task = _trivial_task(answer="done", checks=[step_count(2)])
    [result] = await EvalRunner([task]).arun()
    assert not result.passed
    assert any("expected 2..2 step" in failure for failure in result.failures)


async def test_expects_error_fails_when_run_succeeds():
    def build(provider):
        return Agent(provider=provider or MockProvider([_resp("fine")]))

    task = EvalTask(
        id="self/should-explode",
        query="q",
        build=build,
        checks=[],
        expects_error=ValueError,
    )
    [result] = await EvalRunner([task]).arun()
    assert not result.passed
    assert "expected ValueError" in result.failures[0]


async def test_unexpected_exception_is_reported():
    def build(provider):
        raise RuntimeError("boom during build")

    task = EvalTask(id="self/broken-build", query="q", build=build, checks=[])
    [result] = await EvalRunner([task]).arun()
    assert not result.passed
    assert any("RuntimeError" in failure for failure in result.failures)


async def test_timeout_is_recorded_as_failure():
    async def slow() -> AgentResult:
        await asyncio.sleep(5)
        return AgentResult(final_answer="never", steps=[], usage=Usage(), trace_id="x")

    task = EvalTask(id="self/timeout", query="q", run=slow, checks=[])
    [result] = await EvalRunner([task], timeout_s=0.05).arun()
    assert not result.passed
    assert "TimeoutError" in result.failures[0]


async def test_steps_survive_an_aborted_run():
    """A run killed by max_steps must still expose what it managed to do.

    Regression guard: a real model retries a broken tool until the agent aborts,
    so no AgentResult is produced. Without recording steps as they complete, the
    check "the failure was recorded" saw an empty list and blamed the framework
    for correct behaviour.
    """
    from morainet.core.models import Step, StepStatus

    class _AbortsAfterOneStep:
        def __init__(self, provider=None):
            self.provider = MockProvider([])
            self.tools = []

            class _Hooks:
                def __init__(self):
                    self.hooks = []
                    self._sink = None

                def add(self, hook):
                    self.hooks.append(hook)

            self.hooks = _Hooks()

        async def arun(self, query):
            step = Step(index=0, description="boom", status=StepStatus.FAILED, error="kaput")
            for hook in self.hooks.hooks:
                await hook.on_tool_end(None, step)
            raise RuntimeError("did not converge")

    task = EvalTask(
        id="self/aborts",
        query="q",
        build=lambda provider: _AbortsAfterOneStep(),
        checks=[failed_steps_at_least(1)],
        # The abort is a legitimate ending here; the contract under test is that
        # the tool failure was recorded before it.
        tolerates=(RuntimeError,),
    )
    [result] = await EvalRunner([task]).arun()
    assert result.steps == 1, "step recorded before the abort was lost"
    assert result.passed, f"tolerated abort still failed the run: {result.failures}"
    assert result.error is not None and "did not converge" in result.error


# ---------------------------------------------------------------------------
# Recording provider
# ---------------------------------------------------------------------------

async def test_recording_provider_captures_each_turn():
    recorder = RecordingProvider(MockProvider([_resp("first"), _resp("second")]))
    agent = Agent(provider=recorder)
    await agent.arun("hello")
    assert recorder.calls, "no prompts recorded"
    assert recorder.calls[0][-1].content == "hello"


async def test_recording_provider_captures_stream():
    recorder = RecordingProvider(MockProvider([_resp("streamed")]))
    agent = Agent(provider=recorder)
    chunks = [chunk async for chunk in agent.astream("hi")]
    assert "".join(chunks)
    assert len(recorder.calls) >= 2  # chat + the stream fallback


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def test_check_crashing_is_reported_not_raised():
    def explode(outcome: EvalOutcome) -> str | None:
        raise ZeroDivisionError

    check = answer_contains("x")
    assert check.evaluate(EvalOutcome()) is not None  # empty answer fails cleanly
    crashed = type(check)(name="boom", fn=explode)
    reason = crashed.evaluate(EvalOutcome())
    assert reason is not None and "check crashed" in reason


def test_outcome_helpers():
    from morainet.core.models import Step, StepStatus

    result = AgentResult(
        final_answer="42",
        steps=[
            Step(index=0, description="search", status=StepStatus.SUCCESS),
            Step(index=1, description="search [cached]", status=StepStatus.SUCCESS),
            Step(index=2, description="write", status=StepStatus.FAILED, error="nope"),
        ],
        usage=Usage(total_tokens=7),
        trace_id="t",
    )
    outcome = EvalOutcome(result=result)
    assert outcome.tool_names() == ["search", "search", "write"]
    assert len(outcome.cached_steps()) == 1
    assert [s.description for s in outcome.failed_steps()] == ["write"]
    assert outcome.tokens == 7


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _result(task_id: str, passed: bool, ms: float = 1.0, iteration: int = 0) -> TaskResult:
    return TaskResult(
        task_id=task_id,
        tags=("tools",),
        iteration=iteration,
        passed=passed,
        failures=[] if passed else ["answer-contains['x'] -> nope"],
        steps=1,
        tokens=10,
        elapsed_ms=ms,
    )


def test_report_aggregates_and_flakiness():
    report = build_report(
        "scripted",
        2,
        [
            _result("a", True, 1.0, 0),
            _result("a", False, 3.0, 1),
            _result("b", True, 2.0, 0),
            _result("b", True, 4.0, 1),
        ],
        datetime.now(timezone.utc),
    )
    assert report.total == 4
    assert report.passed == 3
    assert report.pass_rate == pytest.approx(0.75)
    assert report.flaky_tasks() == ["a"]
    stats = {s.task_id: s for s in report.by_task()}
    assert stats["b"].pass_rate == 1.0
    assert stats["a"].p50_ms == 1.0
    assert report.by_tag()["tools"] == (3, 4)


def test_report_markdown_and_write(tmp_path):
    report = EvalReport(
        label="scripted",
        repeat=1,
        started_at=datetime.now(timezone.utc) - timedelta(seconds=2),
        finished_at=datetime.now(timezone.utc),
        results=[_result("ok", True), _result("bad", False)],
    )
    markdown = report.to_markdown()
    assert "pass rate: 50.0%" in markdown
    assert "`bad`" in markdown

    json_path, md_path = report.write(tmp_path, stem="run1")
    assert json_path.exists() and md_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["total"] == 2
    assert payload["tasks"][0]["task_id"] == "bad"  # worst first

    history = report.append_history(tmp_path / "history.jsonl")
    line = json.loads(history.read_text(encoding="utf-8").strip())
    assert line["pass_rate"] == 0.5
    assert line["failing"] == ["bad"]


# ---------------------------------------------------------------------------
# Provider specs
# ---------------------------------------------------------------------------

def test_provider_factory_scripted():
    factory, label = provider_factory("scripted")
    assert factory is None
    assert label == "scripted"


def test_provider_factory_unknown_raises():
    with pytest.raises(ValueError, match="unknown provider spec"):
        provider_factory("telepathy:gpt")
