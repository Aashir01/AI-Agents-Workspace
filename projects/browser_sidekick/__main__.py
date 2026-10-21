"""Browser sidekick CLI.

    python -m browser_sidekick --demo                         # runs 4 tasks against the bundled demo site
    python -m browser_sidekick "Find the cheapest ... on https://..." --allow example.com
    python -m browser_sidekick --mcp "..."                     # use the official Playwright MCP server (npx)
"""
from __future__ import annotations

import argparse

from agentkit import Agent, ConsoleApprover, AutoApprover, claude_available, get_llm

from .sidekick import WORKER_PROMPT, Sidekick, mock_worker_policy, serve_demo_site


def demo_tasks(base: str) -> list[tuple[str, str]]:
    return [
        (f"On {base} compare the price of Volt 65W charger across TechMart, GadgetBarn and PrimeDeals on the hub.",
         "Names the cheapest shop and lists every shop's price."),
        (f"Go to {base} and fill in the contact form with name Jordan Lee, email jordan@example.com, topic support "
         "and message 'My order 1002 arrived damaged'. Submit it.", "The form was submitted and a ticket number is reported."),
        (f"On {base} book a table for 2 on 2026-11-05 at 19:30 under the name Jordan Lee. Do not pay a deposit.",
         "A booking confirmation reference is reported and no card details were entered."),
        (f"Collect every business from the directory on {base} (all pages) into a CSV.",
         "All pages were visited and the CSV row count is reported."),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="*")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--allow", nargs="*", help="allowed domains (default: any)")
    ap.add_argument("--yes", action="store_true", help="auto-approve sensitive clicks")
    ap.add_argument("--mcp", action="store_true", help="drive the browser via @playwright/mcp instead")
    a = ap.parse_args()
    approver = AutoApprover(True) if (a.yes or a.demo) else ConsoleApprover()
    print(f"Sidekick ({'Claude' if claude_available() else 'offline mock'} mode)\n")
    if a.mcp:
        from agentkit.mcp_bridge import MCPStdioToolset

        with MCPStdioToolset("npx", ["@playwright/mcp@latest", "--headless"],
                             approval_for={"browser_click", "browser_type", "browser_file_upload"}) as ts:
            agent = Agent("sidekick-mcp", WORKER_PROMPT, get_llm(mock_worker_policy), ts.tools, approver=approver,
                          max_turns=30, parallel_tools=False)
            print(agent.run(" ".join(a.task)).text)
        return
    if a.demo:
        with serve_demo_site() as base, Sidekick(approver=approver, allowed_domains=["127.0.0.1"]) as sk:
            for task, criteria in demo_tasks(base):
                r = sk.run(task, criteria)
                print(f"TASK: {task}\n-> {r.answer}\n   accepted={r.accepted} rounds={r.rounds}\n")
        return
    with Sidekick(approver=approver, allowed_domains=a.allow) as sk:
        r = sk.run(" ".join(a.task))
        print(r.answer, f"\n(accepted={r.accepted}, rounds={r.rounds})")


if __name__ == "__main__":
    main()
