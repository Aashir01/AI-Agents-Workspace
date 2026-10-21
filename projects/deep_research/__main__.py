"""Deep research CLI.

    python -m deep_research "AI customer support agents" --mode market
    python -m deep_research "Sierra" --mode due_diligence --formats pdf pptx
    python -m deep_research "AI support vendors" --mode competitor --previous output/research/<last>.json
"""
from __future__ import annotations

import argparse

from agentkit import claude_available

from .engine import MODES, DeepResearcher


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("topic")
    ap.add_argument("--mode", default="market", choices=list(MODES))
    ap.add_argument("--out", default="output/research")
    ap.add_argument("--formats", nargs="+", default=["md", "pdf", "pptx"])
    ap.add_argument("--previous", help="previous report JSON (competitor monitoring change detection)")
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    print(f"Deep research ({'Claude + web search' if claude_available() else 'offline corpus'} mode)")
    run = DeepResearcher(max_rounds=a.rounds).run(a.topic, a.mode, a.out, tuple(a.formats), a.previous)
    print(f"\nPlan: {run.plan.title}")
    for t in run.todos:
        print(f"  [{t['status']}] {t['task']}" + (f"  ({t['origin']})" if "origin" in t else ""))
    print(f"\nExecutive summary:\n{run.report.executive_summary}\n")
    print("Verification:", run.verification)
    if run.changes:
        print("Changes since last run:", *run.changes, sep="\n  ")
    for k, p in run.files.items():
        print(f"{k:>5}: {p}")


if __name__ == "__main__":
    main()
