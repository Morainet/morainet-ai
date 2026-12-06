"""Task, check and outcome primitives for the eval harness.

An eval task here is a *framework* scenario, not a benchmark question: it builds
a deterministic agent (usually around a scripted provider), runs one query, and
is judged by declarative checks over the outcome. That keeps the suite hermetic
— no keys, no network, no model noise — so a failure points at the runtime, not
at a vendor's mood.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from morainet.core.models import AgentResult, Message, Role, Step, StepStatus
from morainet.providers.base import Provider

CheckFn = Callable[["EvalOutcome"], "str | None"]


@dataclass
class EvalOutcome:
    """Everything a check may inspect after a task ran once."""

    result: AgentResult | None = None
    error: BaseException | None = None
    #: Messages passed to the provider on each turn, in order.
    calls: list[list[Message]] = field(default_factory=list)
    #: Chunks yielded by ``astream`` when the task requested streaming.
    chunks: list[str] = field(default_factory=list)
    #: Tool steps, recorded as they happen so they survive an aborted run. A
    #: scenario that asserts "the failure was recorded" must still be judgeable
    #: when the run died before producing a result.
    steps: list[Step] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        # A completed run already carries its steps; only aborted runs rely on
        # the recorder having filled this in.
        if not self.steps and self.result is not None:
            self.steps = list(self.result.steps)

    @property
    def answer(self) -> str:
        return self.result.final_answer if self.result is not None else ""

    @property
    def tokens(self) -> int:
        return self.result.usage.total_tokens if self.result is not None else 0

    def tool_names(self) -> list[str]:
        """Tool names in execution order, with the cache marker stripped."""
        return [step.description.replace(" [cached]", "") for step in self.steps]

    def failed_steps(self) -> list[Step]:
        return [step for step in self.steps if step.status is StepStatus.FAILED]

    def cached_steps(self) -> list[Step]:
        return [step for step in self.steps if step.description.endswith(" [cached]")]

    @property
    def first_prompt(self) -> list[Message]:
        return self.calls[0] if self.calls else []


@dataclass
class Check:
    """A named predicate over an outcome; returns a failure reason or ``None``."""

    name: str
    fn: CheckFn

    def evaluate(self, outcome: EvalOutcome) -> str | None:
        try:
            return self.fn(outcome)
        except AssertionError as exc:
            return str(exc) or "assertion failed"
        except Exception as exc:  # noqa: BLE001 - a broken check is a failed check
            return f"check crashed: {exc!r}"


# ---------------------------------------------------------------------------
# Check factories
# ---------------------------------------------------------------------------

def custom(name: str, fn: CheckFn) -> Check:
    return Check(name, fn)


def answer_contains(*needles: str) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        missing = [n for n in needles if n not in outcome.answer]
        return f"answer {outcome.answer!r} missing {missing}" if missing else None

    return Check(f"answer-contains{list(needles)}", _check)


def answer_equals(expected: str) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        if outcome.answer != expected:
            return f"answer {outcome.answer!r} != {expected!r}"
        return None

    return Check("answer-equals", _check)


def no_failed_steps() -> Check:
    return Check(
        "no-failed-steps",
        lambda o: None if not o.failed_steps() else f"failed steps: {o.failed_steps()}",
    )


def failed_steps(count: int) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        actual = len(outcome.failed_steps())
        if actual != count:
            return f"expected {count} failed step(s), got {actual}"
        return None

    return Check(f"failed-steps-{count}", _check)


def failed_steps_at_least(count: int) -> Check:
    """Lower bound only: a real model may retry a failing tool."""

    def _check(outcome: EvalOutcome) -> str | None:
        actual = len(outcome.failed_steps())
        if actual < count:
            return f"expected at least {count} failed step(s), got {actual}"
        return None

    return Check(f"failed-steps>={count}", _check)


def step_count(low: int, high: int | None = None) -> Check:
    upper = low if high is None else high

    def _check(outcome: EvalOutcome) -> str | None:
        actual = len(outcome.steps)
        if not low <= actual <= upper:
            return f"expected {low}..{upper} step(s), got {actual}"
        return None

    return Check(f"steps-{low}..{upper}", _check)


def tool_sequence(*names: str) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        actual = outcome.tool_names()
        if actual != list(names):
            return f"tool sequence {actual} != {list(names)}"
        return None

    return Check(f"tool-sequence{list(names)}", _check)


def tool_sequence_prefix(*names: str) -> Check:
    """First N calls must match; anything the model does afterwards is its call."""

    def _check(outcome: EvalOutcome) -> str | None:
        actual = outcome.tool_names()[: len(names)]
        if actual != list(names):
            return f"first {len(names)} call(s) were {actual}, expected {list(names)}"
        return None

    return Check(f"tool-prefix{list(names)}", _check)


def cache_saves_repeats() -> Check:
    """A repeated call must be served from cache; a first call must not be.

    Written as a band rather than a count because the cache is keyed on exact
    arguments: a scripted run makes two identical calls and gets one hit, while a
    model may probe two different keys and two repeats, ending with two hits. The
    contract that always holds is "at least one repeat was cached, and no more
    hits than there were repeats".
    """

    def _check(outcome: EvalOutcome) -> str | None:
        calls = len(outcome.steps)
        if calls < 2:
            return f"need at least 2 calls to prove caching, saw {calls}"
        cached = len(outcome.cached_steps())
        if cached < 1:
            return f"no cache hit across {calls} calls"
        if cached > calls - 1:
            return f"{cached} cache hits across {calls} calls — more hits than repeats"
        return None

    return Check("cache-saves-repeats", _check)


def tool_called(name: str, times: int | None = None) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        actual = outcome.tool_names().count(name)
        if times is None and actual == 0:
            return f"tool {name!r} never called (saw {outcome.tool_names()})"
        if times is not None and actual != times:
            return f"tool {name!r} called {actual}x, expected {times}"
        return None

    return Check(f"tool-called-{name}", _check)


def cached_steps(count: int) -> Check:
    """Assert exactly ``count`` steps were served from the tool cache."""

    def _check(outcome: EvalOutcome) -> str | None:
        actual = len(outcome.cached_steps())
        if actual != count:
            return f"expected {count} cached step(s), got {actual}"
        return None

    return Check(f"cached-steps-{count}", _check)


def tokens_at_most(limit: int) -> Check:
    return Check(
        f"tokens<={limit}",
        lambda o: None if o.tokens <= limit else f"{o.tokens} tokens > {limit}",
    )


def tokens_at_least(floor: int) -> Check:
    return Check(
        f"tokens>={floor}",
        lambda o: None if o.tokens >= floor else f"{o.tokens} tokens < {floor}",
    )


def prompt_contains(needle: str, turn: int | None = None) -> Check:
    """Assert some prompt sent to the model contains ``needle``."""

    def _check(outcome: EvalOutcome) -> str | None:
        prompts = outcome.calls if turn is None else outcome.calls[turn : turn + 1]
        for prompt in prompts:
            for message in prompt:
                content = message.content if isinstance(message.content, str) else ""
                if needle in content:
                    return None
        return f"{needle!r} not found in {len(prompts)} prompt(s)"

    return Check(f"prompt-contains-{needle!r}", _check)


def prompt_order(*needles: str) -> Check:
    """Assert the first prompt contains ``needles`` in this relative order."""

    def _check(outcome: EvalOutcome) -> str | None:
        joined = "\n".join(
            m.content if isinstance(m.content, str) else "" for m in outcome.first_prompt
        )
        cursor = -1
        for needle in needles:
            found = joined.find(needle, cursor + 1)
            if found < 0:
                return f"{needle!r} missing or out of order in first prompt"
            cursor = found
        return None

    return Check(f"prompt-order{list(needles)}", _check)


def prompt_has_role(role: Role) -> Check:
    def _check(outcome: EvalOutcome) -> str | None:
        if not any(m.role is role for m in outcome.first_prompt):
            return f"first prompt has no {role.value} message"
        return None

    return Check(f"prompt-has-{role.value}", _check)


def chunks_at_least(count: int) -> Check:
    return Check(
        f"chunks>={count}",
        lambda o: None if len(o.chunks) >= count else f"{len(o.chunks)} chunk(s) < {count}",
    )


def steps_terminal() -> Check:
    """Sanity check that every tool step carries a terminal status."""

    def _check(outcome: EvalOutcome) -> str | None:
        pending = [s.description for s in outcome.steps if s.status is StepStatus.RUNNING]
        return f"steps left RUNNING: {pending}" if pending else None

    return Check("steps-terminal", _check)


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

@dataclass
class EvalTask:
    """One framework scenario plus the checks that judge it.

    Exactly one of ``build`` / ``run`` must be provided:

    * ``build(provider)`` returns an :class:`~morainet.core.Agent`. When the
      runner is given a real provider, ``provider`` is not ``None`` and the task
      should wire it in instead of its own script — that is how the same suite
      grades a real model.
    * ``run()`` returns an :class:`~morainet.core.AgentResult` directly, for
      scenarios that are not a single ``agent.arun`` (workflow DAG, streaming,
      checkpoint resume).

    The same task object is re-run for every repeat, so **checks must judge the
    outcome** — reading answers, steps and recorded prompts — and must not
    accumulate state in a closure. Capturing a mutable list at construction time
    makes an otherwise deterministic task drift on the second repeat.
    """

    id: str
    query: str
    checks: list[Check]
    build: Callable[[Provider | None], Any] | None = None
    run: Callable[[], Awaitable[AgentResult]] | None = None
    #: Optional async setup against the freshly built agent (seed memory, etc.).
    prepare: Callable[[Any], Awaitable[None]] | None = None
    #: Drive ``agent.astream`` instead of ``agent.arun``.
    stream: bool = False
    #: The run is expected to fail with this exception type (negative tests).
    expects_error: type[BaseException] | None = None
    #: Exceptions that are a legitimate ending for this scenario, not a defect.
    #: Used when either outcome proves the contract: "the tool failure was
    #: recorded" holds whether the agent gave up or hit max_steps first.
    tolerates: tuple[type[BaseException], ...] = ()
    #: The scenario only makes sense with a scripted model — it asserts on the
    #: exact tool calls a script emits (or deliberately loops forever). Skipped
    #: instead of failed when a real provider is plugged in, because "the model
    #: behaved differently than the script" is not a framework defect.
    scripted_only: bool = False
    tags: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if (self.build is None) == (self.run is None):
            raise ValueError(f"task {self.id!r} needs exactly one of build/run")
        if self.stream and self.build is None:
            raise ValueError(f"task {self.id!r}: stream requires build")
        if self.prepare is not None and self.build is None:
            raise ValueError(f"task {self.id!r}: prepare requires build")
