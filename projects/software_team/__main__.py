"""AI software team CLI.

    python -m software_team "Build a trading account management system: deposits, withdrawals, buy/sell shares, P&L"
    python -m software_team "A todo list library with priorities and due dates" --out output/todo_app
"""
from __future__ import annotations

import argparse
import re

from agentkit import claude_available

from .team import SoftwareTeam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("requirements", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-fix", type=int, default=3)
    a = ap.parse_args()
    req = " ".join(a.requirements)
    out = a.out or "output/apps/" + re.sub(r"[^a-z0-9]+", "_", req.lower())[:40].strip("_")
    print(f"AI software team ({'Claude' if claude_available() else 'offline mock'} mode) -> {out}\n")
    r = SoftwareTeam(max_fix_iterations=a.max_fix).build(req, out)
    print(f"\nResult: tests {'PASSED' if r.passed else 'FAILED'} after {r.iterations} fix iteration(s); "
          f"review={r.review.decision}; files={r.workspace.files()}")
    print(r.test_output.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
