# Eval Harness

A hermetic test bench for **the runtime itself**: how the framework dispatches
tools, surfaces errors, reuses caches, gates dangerous calls, enforces limits,
injects memory, streams, resumes from checkpoints, layers a DAG and delegates to
sub-agents.

It is not a model benchmark. The default mode scripts the model, so a red result
means the framework broke — not that a vendor shipped a new checkpoint.

---

## Quick start

```bash
# what's in the suite
morainet eval list

# a fast smoke run (15 tasks, writes evals/reports/*)
morainet eval run

# a soak: 2000 passes of the whole suite, report every 10
morainet eval run --repeat 2000 --checkpoint-every 10

# cap the wall clock instead of the count (overnight)
morainet eval run --repeat 100000 --minutes 480 --checkpoint-every 10

# only some tags / tasks
morainet eval run --tag tools --tag safety
morainet eval run --task tools/cache-reuse --repeat 50
```

From Python:

```python
from morainet.eval import EvalRunner, build_report, core_suite

tasks = core_suite(tags=["tools"])
results = EvalRunner(tasks).run(repeat=10)
print(sum(r.passed for r in results), "/", len(results))
```

Outputs:

| Path | Contents |
| --- | --- |
| `evals/reports/eval-<ts>.md` | human summary: pass rate, per-task table, tags, flaky list, failures |
| `evals/reports/eval-<ts>.json` | same data + every individual run (for diffing/plotting) |
| `evals/history.jsonl` | one line per suite pass — the trend series |

Both `evals/` paths are gitignored: reports are artifacts, not source.

---

## What is measured

15 tasks, 13 tags, all offline:

| Task | Proves |
| --- | --- |
| `tools/single-call` | one call, arguments reach the tool, answer uses the result |
| `tools/multi-call` | two calls in one turn are both executed, in order |
| `tools/unknown-name` | an unregistered tool becomes a failed step, not a crash |
| `tools/error-surfaced` | tool exceptions keep their root cause in `step.error` |
| `tools/cache-reuse` | identical calls hit the cache (`[cached]`), tool runs once |
| `tools/approval-denied` | a denied dangerous tool never executes |
| `limits/max-steps` | a non-converging run raises `MaxStepsExceededError` |
| `limits/token-budget` | overspending raises `BudgetExceededError` |
| `limits/consecutive-errors` | repeated failures raise `MaxConsecutiveErrorsError` |
| `memory/context-injected` | session memory lands in the prompt *before* the query |
| `memory/rag-recall` | vector retrieval puts the relevant fact in front of the model |
| `streaming/token-stream` | `astream` resolves tools first, then yields tokens |
| `checkpoint/resume` | a resumed run keeps its prior steps and finishes |
| `workflow/dag-layers` | independent nodes share a level (real parallelism) |
| `multiagent/delegation` | an agent exposed as a tool is invoked, answer returns |

Tasks are rebuilt per run but the task *object* is reused, so checks must judge
the outcome (answer / steps / recorded prompts) and never accumulate state in a
closure — see `EvalTask`'s docstring. `test_core_suite_is_stable_across_repeats`
guards this.

---

## Reading the report

```
pass rate: 100.0% (30000/30000) in 214.6s
```

* **pass rate** — checks that held, over all runs.
* **flaky** — a task that passed *sometimes*. Always investigate: a flaky task
  usually means real nondeterminism (dict ordering, unawaited work, shared
  state), not a bad test.
* **p50/p95 ms** — per-task latency, useful for spotting a compile/regex/db hit
  that a refactor introduced.
* **failures** — grouped by `task :: check -> reason`, so one broken check reads
  as one line with a count instead of N restatements.

---

## Running against a real model

The scripts are scaffolding; point `--provider` at a real backend and the same
checks become a capability probe:

```bash
morainet eval run --provider ollama:qwen2.5:3b --repeat 20
morainet eval run --provider openai:gpt-4o-mini --repeat 5
```

Expect some tasks to go red — a real model will not always answer the way a
script did. That is the signal you want, but only for tasks that are *probes*.

### Deterministic scaffolding, real model

Several scenarios need the model to *propose* a specific call — a dangerous
tool, an unregistered tool, two calls in one turn — before the framework path
under test even runs. Scripting the whole run hides the real model; letting it
choose makes the assertion flaky.

`ScriptedPrefixProvider` pins only the turns that must be deterministic and
hands everything after them to the model. So `tools/approval-denied` really does
ask qwen2.5:3b to call `drop_table`, blocks it, and then lets the model react —
the safety path is exercised for real, and the check stays stable.

Two tasks remain `scripted_only` and are **skipped** under a real provider:
`limits/max-steps` and `limits/consecutive-errors` both require the model to
loop forever, which no real model does. They are framework limit tests; running
them against a model measures nothing.

Eleven of the thirteen executed tasks do hit the backend. If `memory/rag-recall`
fails on a real model, retrieval is not feeding the prompt — a real bug no
scripted test would show.

### Writing checks that survive both modes

Real models retry. A check like "exactly one failed step" is true for a script
and false the moment the model retries a broken tool. Prefer invariants:

| Fragile | Invariant |
| --- | --- |
| `failed_steps(1)` | `failed_steps_at_least(1)` + "every failure names the root cause" |
| `step_count(2)` | `step_count(2, 8)` (lower bound is the contract) |
| `cached_steps(1)` | `cache_saves_repeats()` — every repeat after the first is a cache hit |
| `tool_sequence("a", "b")` | `tool_sequence_prefix("a", "b")` |
| — | `tolerates=(MaxStepsExceededError,)` when either ending is legitimate |

`tolerates` matters for scenarios where two outcomes both prove the contract:
"the tool failure was recorded" holds whether the agent gave up or exhausted its
step budget. Declaring it keeps the run green without weakening the assertion —
the checks still have to pass.

The first real-model run failed exactly this way: the model retried the failing
tool, producing two failed steps where the script produced one. The framework was
right; the assertion was wrong.

`--provider` accepts `scripted` (default), `ollama:`, `openai:`, `claude:`,
`gemini:`, `deepseek:`, `qwen:`, `zhipu:`, `moonshot:`, `minimax:`,
`siliconflow:`.

---

## Overnight

```bash
scripts/overnight_eval.sh 8                      # 8h, scripted
PROVIDER=ollama:qwen2.5:3b scripts/overnight_eval.sh 6
```

The runner stops itself at the time cap (`--minutes`), writes a partial report
every `--checkpoint-every` passes, and appends to `history.jsonl` each time — so
a run killed at hour 7 still leaves evidence.

### Ollama notes (Windows)

Two things bit us while wiring this up, worth knowing before debugging blind:

* **The server must not be a child of a sandboxed shell.** `ollama serve` started
  from a sandboxed process spawns `llama-server`, which dies instantly with
  `exit status 5`; running the *same* `llama-server` command by hand works fine.
  Start `ollama serve` from a normal shell (or a service) and let the eval client
  talk to it over HTTP.
* **Model downloads are large.** `qwen2.5:3b` is ~1.9 GB. If GitHub/registry
  throughput is poor, the installer and the model both take a long time; measure
  before assuming a hang (`du -sh ~/.ollama/models` while pulling).

---

## Leak check

Behaviour is one thing, process health is another:

```bash
python scripts/soak_probe.py                 # 20 cycles x 15 tasks x 20 passes
python scripts/soak_probe.py --cycles 200    # longer soak
python scripts/soak_probe.py --task tools/cache-reuse
```

It prints RSS and live object count per cycle. **A flat object count is the
sharper signal** — a cache that never evicts or a hook list that grows per run
shows up there long before RSS notices. `psutil` is optional; object counts work
without it.

Reference numbers on a 15-task suite (Windows, CPython 3.13): ~3,700 task-runs
per second, object count exactly flat over 6,000 runs, RSS within ±2 MB.
