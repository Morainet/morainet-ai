"""Run the eval suite programmatically and print the report.

    python examples/eval_quickstart.py            # 3 passes, scripted
    python examples/eval_quickstart.py 20         # 20 passes

Everything is offline: the suite scripts the model so that a failure points at
the runtime, not at a vendor.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone

from morainet.eval import EvalRunner, build_report, core_suite


def main() -> None:
    repeat = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    tasks = core_suite()
    print(f"running {len(tasks)} task(s) x {repeat} ...")

    started = datetime.now(timezone.utc)
    results = EvalRunner(tasks).run(repeat=repeat)
    report = build_report("scripted", repeat, results, started)

    print(report.to_markdown())

    json_path, md_path = report.write("evals/reports")
    print(f"report: {md_path}")
    print(f"json:   {json_path}")

    if report.pass_rate < 1.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
