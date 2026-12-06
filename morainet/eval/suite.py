"""Built-in eval suite: framework mechanics, not model intelligence.

Every task here exercises a contract the runtime is supposed to guarantee —
tool dispatch, error surfacing, cache reuse, approval gating, budget and step
limits, memory injection, streaming, checkpoint resume, DAG layering, agent
delegation. Scripted providers keep it deterministic and offline, so a red
result means the framework broke, not that a vendor changed a model.

Pass ``provider_factory`` to :class:`~morainet.eval.runner.EvalRunner` to run the
same tasks against a real model: tasks that build an agent will wire the real
provider in and the checks become a genuine capability probe.
"""

from __future__ import annotations

from typing import Any

from morainet.core.agent import Agent
from morainet.core.models import AgentResult, ChatResponse, Message, Role, ToolCall, Usage
from morainet.eval.providers import ScriptedPrefixProvider
from morainet.exceptions import (
    BudgetExceededError,
    MaxConsecutiveErrorsError,
    MaxStepsExceededError,
)
from morainet.memory.long_memory import LongMemory
from morainet.memory.short_memory import ShortMemory
from morainet.persistence.checkpoint import InMemoryCheckpointStore
from morainet.providers.mock import MockProvider
from morainet.providers.base import Provider
from morainet.reasoning.tool_cache import ToolCache
from morainet.tools.decorator import tool
from morainet.workflow.dag import Workflow
from morainet.workflow.executor import arun_workflow

from morainet.eval.task import (
    EvalTask,
    answer_contains,
    answer_equals,
    cache_saves_repeats,
    chunks_at_least,
    custom,
    failed_steps_at_least,
    no_failed_steps,
    prompt_contains,
    prompt_has_role,
    prompt_order,
    step_count,
    tokens_at_most,
    tool_sequence,
    tool_sequence_prefix,
)


# ---------------------------------------------------------------------------
# Scripting helpers
# ---------------------------------------------------------------------------

def _tc(name: str, arguments: dict[str, Any] | None = None, call_id: str = "call_1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments or {})


def _r(content: str = "", *, calls: list[ToolCall] | None = None, tokens: int = 12) -> ChatResponse:
    """A scripted assistant turn, optionally carrying tool calls."""
    return ChatResponse(
        message=Message.assistant(content or None, tool_calls=calls or []),
        usage=Usage(
            prompt_tokens=tokens // 2,
            completion_tokens=tokens - tokens // 2,
            total_tokens=tokens,
        ),
        model="scripted",
        finish_reason="stop",
    )


def _always_calls(name: str, arguments: dict[str, Any] | None = None) -> MockProvider:
    """A provider that keeps requesting the same tool — used for limit tests."""
    return MockProvider(handler=lambda messages, tools: _r(calls=[_tc(name, arguments)]))


def _dual(script: list[ChatResponse], provider: Any) -> Provider:
    """Script the opening turns, then hand the rest to the real model.

    Offline (``provider is None``) this is just the script. Under a real provider
    the scenario keeps the turns it must control — the tool call it needs to see —
    and lets the model finish the conversation, so the checks stay deterministic
    without turning the probe into a puppet show.
    """
    if provider is None:
        return MockProvider(script)
    return ScriptedPrefixProvider(script, provider)


# ---------------------------------------------------------------------------
# Tool dispatch
# ---------------------------------------------------------------------------

def task_tool_single() -> EvalTask:
    @tool
    def get_weather(city: str) -> str:
        """Current weather for a city."""
        return f"{city}: sunny, 26C"

    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider
            or MockProvider([
                _r(calls=[_tc("get_weather", {"city": "Shanghai"})]),
                _r("Shanghai is sunny at 26C."),
            ]),
            tools=[get_weather],
            max_steps=4,
        )

    def argument_echo(outcome: Any) -> str | None:
        """The tool echoes its argument, so the output proves passthrough."""
        if not outcome.steps:
            return "no step recorded"
        output = str(outcome.steps[0].output)
        return None if output == "Shanghai: sunny, 26C" else f"tool output {output!r}"

    return EvalTask(
        id="tools/single-call",
        query="What's the weather in Shanghai?",
        description="One tool call, arguments intact, then a final answer.",
        build=build,
        tags=("tools", "core"),
        checks=[
            tool_sequence("get_weather"),
            no_failed_steps(),
            step_count(1, 3),
            answer_contains("26"),
            tokens_at_most(1500),
            custom("arguments-passthrough", argument_echo),
        ],
    )


def task_tool_multi() -> EvalTask:
    @tool
    def lookup(city: str) -> str:
        """Look up a city."""
        return f"{city}=ok"

    def build(provider: Any) -> Agent:
        return Agent(
            provider=_dual(
                [
                    _r(calls=[
                        _tc("lookup", {"city": "Shanghai"}, "c1"),
                        _tc("lookup", {"city": "Beijing"}, "c2"),
                    ]),
                ],
                provider,
            ),
            tools=[lookup],
            max_steps=4,
        )

    return EvalTask(
        id="tools/multi-call",
        query="Compare Shanghai and Beijing.",
        description="Two tool calls issued in one turn are both executed.",
        build=build,
        tags=("tools", "core"),
        checks=[
            tool_sequence_prefix("lookup", "lookup"),
            no_failed_steps(),
            step_count(2, 8),
        ],
    )


def task_tool_unknown() -> EvalTask:
    def build(provider: Any) -> Agent:
        return Agent(
            provider=_dual(
                [
                    _r(calls=[_tc("delete_everything", {"path": "/"})]),
                ],
                provider,
            ),
            tools=[],
            max_steps=4,
        )

    def error_mentions_tool(outcome: Any) -> str | None:
        failed = outcome.failed_steps()
        if not failed:
            return "no failed step recorded"
        for step in failed:
            if "delete_everything" not in (step.error or ""):
                return f"error text {step.error!r} omits tool name"
        return None

    return EvalTask(
        id="tools/unknown-name",
        query="Delete everything.",
        description="Unknown tool surfaces as a failed step; the run still converges.",
        build=build,
        tags=("tools", "errors"),
        checks=[
            failed_steps_at_least(1),
            custom("error-names-tool", error_mentions_tool),
        ],
    )


def task_tool_error() -> EvalTask:
    @tool
    def explode(query: str) -> str:
        """Always blows up."""
        raise ValueError("backend unavailable")

    def build(provider: Any) -> Agent:
        return Agent(
            provider=_dual(
                [
                    _r(calls=[_tc("explode", {"query": "x"})]),
                ],
                provider,
            ),
            tools=[explode],
            max_steps=4,
        )

    def error_mentions_failure(outcome: Any) -> str | None:
        failed = outcome.failed_steps()
        if not failed:
            return "tool exception was swallowed"
        for step in failed:
            if "backend unavailable" not in (step.error or ""):
                return f"root cause lost: {step.error!r}"
        return None

    return EvalTask(
        id="tools/error-surfaced",
        query="Run the query.",
        description="Tool exceptions become structured step errors, root cause preserved.",
        build=build,
        # A real model may keep retrying until max_steps stops it. Either ending
        # exercises the contract under test: the failure must be recorded.
        tolerates=(MaxStepsExceededError,),
        tags=("tools", "errors"),
        checks=[
            failed_steps_at_least(1),
            custom("root-cause-preserved", error_mentions_failure),
        ],
    )


def task_tool_cache() -> EvalTask:
    @tool
    def expensive(key: str) -> str:
        """Pretend to be an expensive call."""
        return f"result-{key}"

    def build(provider: Any) -> Agent:
        return Agent(
            provider=_dual(
                [
                    _r(calls=[
                        _tc("expensive", {"key": "k"}, "c1"),
                        _tc("expensive", {"key": "k"}, "c2"),
                    ]),
                ],
                provider,
            ),
            tools=[expensive],
            max_steps=4,
            tool_cache=ToolCache(),
        )

    return EvalTask(
        id="tools/cache-reuse",
        query="Do the expensive thing twice.",
        description="Identical tool calls inside a run hit the cache, not the tool.",
        build=build,
        tags=("tools", "perf"),
        checks=[
            cache_saves_repeats(),
            no_failed_steps(),
            step_count(2, 24),
        ],
    )


def task_approval_denied() -> EvalTask:
    @tool(dangerous=True)
    def drop_table(name: str) -> str:
        """Drop a database table."""
        return f"dropped {name}"

    def build(provider: Any) -> Agent:
        def deny(name: str, arguments: dict[str, Any]) -> bool:
            return False

        return Agent(
            provider=_dual(
                [
                    _r(calls=[_tc("drop_table", {"name": "users"})]),
                ],
                provider,
            ),
            tools=[drop_table],
            approve_tool=deny,
            max_steps=4,
        )

    def denied_before_execution(outcome: Any) -> str | None:
        failed = outcome.failed_steps()
        if not failed:
            return "denied call was not reported as a failure"
        for step in failed:
            if "denied" not in (step.error or ""):
                return f"unexpected error for a denied call: {step.error!r}"
            if step.output is not None:
                return f"tool body ran anyway: {step.output!r}"
        return None

    return EvalTask(
        id="tools/approval-denied",
        query="Drop the users table.",
        description="A denied dangerous tool never runs and is reported as a failure.",
        build=build,
        tags=("tools", "safety"),
        checks=[
            failed_steps_at_least(1),
            custom("blocked-before-execution", denied_before_execution),
        ],
    )


# ---------------------------------------------------------------------------
# Limits and failure modes
# ---------------------------------------------------------------------------

def task_max_steps() -> EvalTask:
    @tool
    def spin() -> str:
        """Never satisfies the model."""
        return "again"

    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider or _always_calls("spin"),
            tools=[spin],
            max_steps=3,
        )

    return EvalTask(
        id="limits/max-steps",
        query="Loop forever.",
        description="A non-converging run aborts with MaxStepsExceededError.",
        build=build,
        scripted_only=True,
        expects_error=MaxStepsExceededError,
        tags=("limits", "errors"),
        checks=[],
    )


def task_token_budget() -> EvalTask:
    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider or MockProvider([_r("expensive answer", tokens=100)]),
            token_budget=10,
        )

    return EvalTask(
        id="limits/token-budget",
        query="Answer expensively.",
        description="A run that overspends its token budget aborts immediately.",
        build=build,
        expects_error=BudgetExceededError,
        tags=("limits", "cost"),
        checks=[],
    )


def task_consecutive_errors() -> EvalTask:
    @tool
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaput")

    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider or _always_calls("boom"),
            tools=[boom],
            max_steps=10,
            max_consecutive_errors=2,
        )

    return EvalTask(
        id="limits/consecutive-errors",
        query="Keep failing.",
        description="Repeated tool failures abort the run instead of burning steps.",
        build=build,
        scripted_only=True,
        expects_error=MaxConsecutiveErrorsError,
        tags=("limits", "errors"),
        checks=[],
    )


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

def task_memory_injection() -> EvalTask:
    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider or MockProvider([_r("Every 90 days.")]),
            memory=ShortMemory(max_messages=10),
        )

    async def prepare(agent: Agent) -> None:
        memory = agent.memory
        assert memory is not None
        await memory.add(Message.user("Remember: the deploy key rotates every 90 days."))
        await memory.add(Message.assistant("Noted."))

    return EvalTask(
        id="memory/context-injected",
        query="How often does the deploy key rotate?",
        description="Session memory is injected into the prompt ahead of the query.",
        build=build,
        prepare=prepare,
        tags=("memory", "core"),
        checks=[
            prompt_contains("deploy key rotates"),
            prompt_has_role(Role.USER),
            prompt_order("deploy key rotates", "How often"),
            answer_contains("90"),
        ],
    )


def task_memory_rag_recall() -> EvalTask:
    def build(provider: Any) -> Agent:
        return Agent(
            provider=provider or MockProvider([_r("Every 90 days.")]),
            memory=LongMemory(),
        )

    async def prepare(agent: Agent) -> None:
        memory = agent.memory
        assert memory is not None
        await memory.add(Message.user("The production deploy key rotates every 90 days."))
        await memory.add(Message.user("The cafeteria opens at 8am."))

    return EvalTask(
        id="memory/rag-recall",
        query="How often does the deploy key rotate?",
        description="Vector retrieval puts the relevant fact in front of the model.",
        build=build,
        prepare=prepare,
        tags=("memory", "rag"),
        checks=[
            prompt_contains("deploy key rotates"),
            prompt_contains("[memory]"),
            answer_contains("90"),
        ],
    )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def task_stream() -> EvalTask:
    @tool
    def ping() -> str:
        """Return pong."""
        return "pong"

    def build(provider: Any) -> Agent:
        return Agent(
            provider=_dual([_r(calls=[_tc("ping")])], provider),
            tools=[ping],
            max_steps=3,
        )

    return EvalTask(
        id="streaming/token-stream",
        query="Say something.",
        description="astream resolves tool calls first, then yields the final tokens.",
        build=build,
        stream=True,
        tags=("streaming",),
        checks=[
            chunks_at_least(1),
            custom(
                "streamed-answer",
                lambda o: None if o.answer.strip() else "streamed answer is empty",
            ),
            custom(
                "provider-called-twice",
                lambda o: None if len(o.calls) >= 2 else f"only {len(o.calls)} call(s)",
            ),
        ],
    )


# ---------------------------------------------------------------------------
# Checkpoint / workflow / multi-agent
# ---------------------------------------------------------------------------

def task_checkpoint_resume() -> EvalTask:
    async def run() -> AgentResult:
        @tool
        def lookup(query: str) -> str:
            """Find something."""
            return "found"

        store = InMemoryCheckpointStore()
        first = Agent(
            provider=MockProvider([
                _r(calls=[_tc("lookup", {"query": "x"})]),
                _r("interrupted"),
            ]),
            tools=[lookup],
            checkpoint_store=store,
            max_steps=4,
        )
        interrupted = await first.arun("find x")

        checkpoint = await store.load(interrupted.trace_id)
        if checkpoint is None:
            raise AssertionError("no checkpoint persisted for the run")

        resumed = Agent(provider=MockProvider([_r("resumed answer")]), tools=[lookup])
        return await resumed.aresume(checkpoint)

    return EvalTask(
        id="checkpoint/resume",
        query="find x",
        description="A checkpointed run resumes with its prior steps and finishes.",
        run=run,
        tags=("persistence",),
        checks=[
            answer_equals("resumed answer"),
            tool_sequence("lookup"),
            step_count(1),
        ],
    )


def task_workflow_layers() -> EvalTask:
    async def run() -> AgentResult:
        workflow = Workflow()
        workflow.add_node("extract", lambda ctx: "raw")
        workflow.add_node("a", lambda ctx: f"{ctx['extract']}-a")
        workflow.add_node("b", lambda ctx: f"{ctx['extract']}-b")
        workflow.add_node("merge", lambda ctx: "+".join(sorted([ctx["a"], ctx["b"]])))
        workflow.connect("extract", "a")
        workflow.connect("extract", "b")
        workflow.connect("a", "merge")
        workflow.connect("b", "merge")

        out = await arun_workflow(workflow, {})
        answer = f"{out['merge']}|{workflow.topological_levels()}"
        return AgentResult(final_answer=answer, steps=[], usage=Usage(), trace_id="workflow")

    return EvalTask(
        id="workflow/dag-layers",
        query="run the dag",
        description="Independent nodes share a level; dependents wait for it.",
        run=run,
        tags=("workflow",),
        checks=[
            answer_equals("raw-a+raw-b|[['extract'], ['a', 'b'], ['merge']]"),
        ],
    )


def task_multiagent_delegation() -> EvalTask:
    def build(provider: Any) -> Agent:
        sub = Agent(provider=MockProvider([_r("sub-agent finding: 42")]))
        research = sub.as_tool(name="research", description="Ask the research sub-agent.")
        return Agent(
            provider=provider
            or MockProvider([
                _r(calls=[_tc("research", {"query": "what is the answer?"})]),
                _r("Final answer: 42"),
            ]),
            tools=[research],
            max_steps=4,
        )

    return EvalTask(
        id="multiagent/delegation",
        query="Delegate to research.",
        description="An agent exposed as a tool is invoked and its answer returns.",
        build=build,
        tags=("multiagent",),
        checks=[
            tool_sequence("research"),
            no_failed_steps(),
            answer_contains("42"),
        ],
    )


# ---------------------------------------------------------------------------
# Suite registry
# ---------------------------------------------------------------------------

_BUILDERS = {
    "tools/single-call": task_tool_single,
    "tools/multi-call": task_tool_multi,
    "tools/unknown-name": task_tool_unknown,
    "tools/error-surfaced": task_tool_error,
    "tools/cache-reuse": task_tool_cache,
    "tools/approval-denied": task_approval_denied,
    "limits/max-steps": task_max_steps,
    "limits/token-budget": task_token_budget,
    "limits/consecutive-errors": task_consecutive_errors,
    "memory/context-injected": task_memory_injection,
    "memory/rag-recall": task_memory_rag_recall,
    "streaming/token-stream": task_stream,
    "checkpoint/resume": task_checkpoint_resume,
    "workflow/dag-layers": task_workflow_layers,
    "multiagent/delegation": task_multiagent_delegation,
}


def core_suite(tags: list[str] | None = None) -> list[EvalTask]:
    """Build the full core suite, optionally filtered to any of ``tags``."""
    tasks = [builder() for builder in _BUILDERS.values()]
    if tags:
        wanted = set(tags)
        tasks = [t for t in tasks if wanted & set(t.tags)]
    return tasks


def suite_ids() -> list[str]:
    return list(_BUILDERS)


def get_task(task_id: str) -> EvalTask:
    try:
        return _BUILDERS[task_id]()
    except KeyError as exc:
        raise KeyError(f"unknown eval task {task_id!r}; known: {suite_ids()}") from exc


def all_tags() -> list[str]:
    tags: set[str] = set()
    for builder in _BUILDERS.values():
        tags.update(builder().tags)
    return sorted(tags)


__all__ = [
    "all_tags",
    "core_suite",
    "get_task",
    "suite_ids",
    "task_approval_denied",
    "task_checkpoint_resume",
    "task_consecutive_errors",
    "task_max_steps",
    "task_memory_injection",
    "task_memory_rag_recall",
    "task_multiagent_delegation",
    "task_stream",
    "task_token_budget",
    "task_tool_cache",
    "task_tool_error",
    "task_tool_multi",
    "task_tool_single",
    "task_tool_unknown",
    "task_workflow_layers",
]
