"""Run the eval suites.

    python -m agent_evals                          # all suites, offline mock (or Claude if a key is set)
    python -m agent_evals --suite support documents
    python -m agent_evals --baseline agent_evals/baseline_mock.json --fail-on-regression
    python -m agent_evals --save-baseline agent_evals/baseline_live.json   # after a good live run

Reports go to ``reports/evals/results.{md,json}``. In live mode (ANTHROPIC_API_KEY set) every
LLM call is billed: the full run makes a few hundred calls, and the printed cost is measured,
not estimated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentkit import claude_available
from agentkit.evals import compare, run_suite, write_report
from agentkit.ops import CostMeter, add_global_exporter

from .suites import SUITES


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agent_evals")
    ap.add_argument("--suite", nargs="+", choices=sorted(SUITES), default=sorted(SUITES))
    ap.add_argument("--out", default="reports/evals")
    ap.add_argument("--baseline", help="summary JSON to compare against")
    ap.add_argument("--save-baseline", help="write this run's summary as a baseline")
    ap.add_argument("--fail-on-regression", action="store_true")
    ap.add_argument("--min-pass", type=float, default=0.0, help="fail if any suite is below this pass rate")
    a = ap.parse_args(argv)

    mode = "live" if claude_available() else "mock"
    judge = None
    if mode == "live":
        import os

        from agentkit.llm import ClaudeLLM

        judge = ClaudeLLM(model=os.getenv("AGENTKIT_JUDGE_MODEL") or None, effort="medium")
    meter = CostMeter()
    add_global_exporter(meter)
    print(f"Running {len(a.suite)} suite(s) in {mode} mode\n")
    results = []
    for name in a.suite:
        target, cases = SUITES[name]()
        r = run_suite(name, target, cases, mode=mode, judge=judge, cost_fn=lambda: meter.cost_usd)
        s = r.summary()
        print(f"{name:10} {s['passed']:>3}/{s['cases']:<3} {s['pass_rate']:>5.0%}  skipped {s['skipped']:<2} "
              f"avg {s['avg_latency_s']:.2f}s  ${s['cost_usd']:.4f}")
        for c in r.scored:
            if not c.passed:
                print(f"    FAIL {c.name}: {'; '.join(c.failures)[:220]}")
        results.append(r)
    jpath, mpath = write_report(results, a.out)
    summary = {r.suite: r.summary() for r in results}
    total = sum(s["cases"] for s in summary.values())
    passed = sum(s["passed"] for s in summary.values())
    print(f"\nTOTAL {passed}/{total} ({passed / max(total, 1):.0%}) · cost ${meter.cost_usd:.4f} · "
          f"tokens in {meter.input_tokens:,} out {meter.output_tokens:,}\nreport -> {mpath}")
    if a.save_baseline:
        Path(a.save_baseline).write_text(json.dumps(summary, indent=2))
        print(f"baseline saved -> {a.save_baseline}")
    code = 0
    if a.baseline and Path(a.baseline).exists():
        regressions = compare(summary, json.loads(Path(a.baseline).read_text()))
        if regressions:
            print("\nREGRESSIONS vs baseline:", *regressions, sep="\n  ")
            code = 1 if a.fail_on_regression else 0
        else:
            print("\nno regressions vs baseline")
    low = [n for n, s in summary.items() if s["cases"] and s["pass_rate"] < a.min_pass]
    if low:
        print(f"\nbelow --min-pass {a.min_pass:.0%}: {low}")
        code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
