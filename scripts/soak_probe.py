"""Soak probe: run the eval suite in a loop and watch for growth.

The eval suite proves behaviour; this proves the *process* stays healthy —
leaked objects, growing trace buffers, caches that never evict.

    python scripts/soak_probe.py                # 20 cycles x 300 runs
    python scripts/soak_probe.py --cycles 200   # longer
    python scripts/soak_probe.py --task tools/cache-reuse

``psutil`` is optional: without it the probe still reports object counts, which
is the sharper signal — a flat object count with flat RSS means nothing is
retained, even if the allocator looks lazy.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import os

from morainet.eval import EvalRunner, core_suite, get_task


def _rss_kb() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process(os.getpid()).memory_info().rss // 1024)


async def probe(repeat: int, cycles: int, task_id: str | None) -> None:
    tasks = [get_task(task_id)] if task_id else core_suite()
    runner = EvalRunner(tasks, quiet=True)
    per_cycle = len(tasks) * repeat

    print(f"{'runs':>10} {'RSS KB':>10} {'objects':>10}  pass")
    marks: list[tuple[int, int | None, int]] = []
    for cycle in range(1, cycles + 1):
        results = await runner.arun(repeat=repeat)
        gc.collect()
        passed = sum(1 for r in results if r.passed)
        rss = _rss_kb()
        marks.append((cycle * per_cycle, rss, len(gc.get_objects())))
        rate = passed / len(results) if results else 1.0
        print(f"{cycle * per_cycle:10d} {rss if rss is not None else '-':>10} "
              f"{len(gc.get_objects()):10d}  {rate:.1%}")

    warmup, last = marks[min(1, len(marks) - 1)], marks[-1]
    print()
    print(f"object growth: {last[2] - warmup[2]:+d}")
    if warmup[1] is not None and last[1] is not None:
        print(f"RSS growth:    {last[1] - warmup[1]:+d} KB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Soak the eval suite and watch for growth")
    parser.add_argument("--repeat", type=int, default=20, help="suite passes per cycle")
    parser.add_argument("--cycles", type=int, default=20, help="how many cycles")
    parser.add_argument("--task", help="soak a single task id instead of the whole suite")
    args = parser.parse_args()
    asyncio.run(probe(args.repeat, args.cycles, args.task))


if __name__ == "__main__":
    main()
