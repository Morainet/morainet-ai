"""Execute eval tasks and collect one :class:`TaskResult` per run."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from typing import Any

from morainet.core.models import AgentResult, ChatResponse, Message, Step, Usage
from morainet.eval.task import EvalOutcome, EvalTask
from morainet.observability.hooks import Hook
from morainet.observability.tracing import logger
from morainet.providers.base import Provider


class RecordingProvider(Provider):
    """Provider decorator that records the prompts sent to the model.

    Wrapped around whatever provider a task built, so checks can assert on what
    the runtime actually put in front of the model (memory injection, system
    prompt ordering) rather than on the final answer alone.
    """

    def __init__(self, inner: Provider) -> None:
        self.inner = inner
        self.calls: list[list[Message]] = []

    async def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self.calls.append(list(messages))
        return await self.inner.chat(messages, tools, response_format=response_format)

    async def stream(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append(list(messages))
        async for chunk in self.inner.stream(messages, tools, response_format=response_format):
            yield chunk


class _StepRecorder(Hook):
    """Appends every tool step as it completes, into a list the caller owns.

    A run that aborts (max steps, budget) never returns an ``AgentResult``, so
    without this the checks that assert "the failure was recorded" would see an
    empty step list and report the framework as broken when it behaved correctly.
    """

    def __init__(self, sink: list[Step]) -> None:
        self._sink = sink

    async def on_tool_end(self, ctx: Any, step: Step) -> None:
        self._sink.append(step)


@dataclass
class TaskResult:
    """Outcome of one task run, flattened for reporting."""

    task_id: str
    tags: tuple[str, ...]
    iteration: int
    passed: bool
    failures: list[str] = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    elapsed_ms: float = 0.0
    error: str | None = None
    #: Not executed because the task is scripted-only and a real provider runs.
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tags"] = list(self.tags)
        data["elapsed_ms"] = round(self.elapsed_ms, 2)
        return data


ProgressFn = Callable[[TaskResult], None]


class EvalRunner:
    """Runs a suite, optionally against a real provider.

    ``provider_factory`` is called once per task so each run starts from a fresh
    client. When it is ``None``, every task uses its own scripted provider — the
    hermetic mode that runs all night without a key.
    """

    def __init__(
        self,
        tasks: list[EvalTask],
        *,
        timeout_s: float = 30.0,
        provider_factory: Callable[[], Provider] | None = None,
        label: str = "scripted",
        on_result: ProgressFn | None = None,
        quiet: bool = True,
    ) -> None:
        self.tasks = tasks
        self.timeout_s = timeout_s
        self.provider_factory = provider_factory
        self.label = label
        self.on_result = on_result
        self.quiet = quiet

    async def arun_task(self, task: EvalTask, iteration: int = 0) -> TaskResult:
        if self.provider_factory is not None and task.scripted_only:
            return TaskResult(
                task_id=task.id,
                tags=task.tags,
                iteration=iteration,
                passed=False,
                skipped=True,
            )

        started = time.perf_counter()
        steps: list[Step] = []
        outcome = EvalOutcome()

        try:
            outcome = await asyncio.wait_for(self._execute(task, steps), timeout=self.timeout_s)
        except Exception as exc:  # noqa: BLE001 - a failing task is data, not a crash
            # Keep whatever the run managed to do before it died.
            outcome = EvalOutcome(error=exc, steps=steps)

        outcome.elapsed_ms = (time.perf_counter() - started) * 1000.0
        failures = self._judge(task, outcome)

        return TaskResult(
            task_id=task.id,
            tags=task.tags,
            iteration=iteration,
            passed=not failures,
            failures=failures,
            steps=len(outcome.steps),
            tokens=outcome.tokens,
            elapsed_ms=outcome.elapsed_ms,
            error=None if outcome.error is None else f"{type(outcome.error).__name__}: {outcome.error}",
        )

    async def _execute(self, task: EvalTask, steps: list[Step]) -> EvalOutcome:
        if task.run is not None:
            return EvalOutcome(result=await task.run())

        provider = self.provider_factory() if self.provider_factory is not None else None
        agent = task.build(provider)  # type: ignore[misc]  # validated in EvalTask
        recorder = RecordingProvider(agent.provider)
        agent.provider = recorder

        agent.hooks.add(_StepRecorder(steps))

        if task.prepare is not None:
            await task.prepare(agent)

        if task.stream:
            chunks = [chunk async for chunk in agent.astream(task.query)]
            return EvalOutcome(
                result=AgentResult(
                    final_answer="".join(chunks),
                    steps=[],
                    usage=Usage(),
                    trace_id="",
                ),
                calls=recorder.calls,
                chunks=chunks,
                steps=steps,
            )

        result = await agent.arun(task.query)
        return EvalOutcome(result=result, calls=recorder.calls, steps=steps or list(result.steps))

    @staticmethod
    def _judge(task: EvalTask, outcome: EvalOutcome) -> list[str]:
        failures: list[str] = []
        error = outcome.error

        if task.expects_error is not None:
            if error is None:
                failures.append(f"expected {task.expects_error.__name__}, but the run succeeded")
            elif not isinstance(error, task.expects_error):
                failures.append(
                    f"expected {task.expects_error.__name__}, got "
                    f"{type(error).__name__}: {error}"
                )
        elif error is not None and not isinstance(error, task.tolerates):
            failures.append(f"run raised {type(error).__name__}: {error}")

        for check in task.checks:
            reason = check.evaluate(outcome)
            if reason is not None:
                failures.append(f"{check.name} -> {reason}")
        return failures

    async def arun(
        self,
        repeat: int = 1,
        deadline: float | None = None,
    ) -> list[TaskResult]:
        """Run the suite ``repeat`` times, stopping early once ``deadline`` passes.

        ``deadline`` is a :func:`time.monotonic` timestamp — that is how an
        overnight run stops itself instead of being killed mid-write.
        """
        results: list[TaskResult] = []
        try:
            if self.quiet:
                # An overnight run would otherwise emit ~15 debug lines per task.
                logger.disable("morainet")
            for iteration in range(repeat):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                for task in self.tasks:
                    result = await self.arun_task(task, iteration)
                    results.append(result)
                    if self.on_result is not None:
                        self.on_result(result)
        finally:
            if self.quiet:
                logger.enable("morainet")
        return results

    def run(self, repeat: int = 1, deadline: float | None = None) -> list[TaskResult]:
        return asyncio.run(self.arun(repeat=repeat, deadline=deadline))
