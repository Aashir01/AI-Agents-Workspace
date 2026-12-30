"""AI SDR CLI.

    python -m ai_sdr --limit 5                 # approve each send interactively
    python -m ai_sdr --limit 5 --auto-approve  # demo: approve everything
    python -m ai_sdr --import leads.csv --tier A
    python -m ai_sdr --limit 5 --queue         # queue sends for approval in the dashboard
    python -m ai_sdr --send-approved           # worker: send what reviewers approved

Delivery uses EMAIL_BACKEND (file | smtp | sendgrid | gmail; default: .eml files in output/outbox).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agentkit import ApprovalQueue, AutoApprover, ConsoleApprover, QueueApprover, claude_available
from agentkit.integrations import email_from_env

from .pipeline import Outbox, SDRPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--tier", default="B", choices=["A", "B", "C"])
    ap.add_argument("--import", dest="csv", help="CSV of extra prospects")
    ap.add_argument("--auto-approve", action="store_true")
    ap.add_argument("--queue", action="store_true", help="queue sends for review (AGENTKIT_OPS_DB dashboard)")
    ap.add_argument("--send-approved", action="store_true", help="send emails approved in the dashboard")
    ap.add_argument("--crm-db", default=None, help="CRM SQLite path (default: shared ~/.ai-agents-workspace/crm.sqlite3)")
    ap.add_argument("--out", default="output/sdr_campaign.md")
    a = ap.parse_args()
    queue = ApprovalQueue.shared("ai_sdr")
    approver = (AutoApprover(True) if a.auto_approve else QueueApprover(queue) if a.queue else ConsoleApprover())
    outbox = Outbox(Path(a.out).parent / "outbox.sqlite3", sender=email_from_env(Path(a.out).parent / "outbox"))
    p = SDRPipeline(approver=approver, crm_db=a.crm_db, outbox=outbox)
    if a.send_approved:
        for s in p.send_approved(queue):
            print(f"sent queue item #{s['queue_id']} -> {s['to']}: {s['subject']}")
        return
    if a.csv:
        print(f"imported {p.db.import_csv(a.csv)} prospects")
    print(f"AI SDR ({'Claude' if claude_available() else 'offline mock'} mode)\n")
    results = p.run(limit=a.limit, min_tier=a.tier)
    lines = ["# SDR campaign report", "", "| Company | Contact | Score | Status | Notes |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.company} | {r.contact} | {r.score.fit_score} ({r.score.tier}) | {r.status} | {'; '.join(r.issues)} |")
        print(f"[{r.status:>16}] {r.company} - {r.contact} (score {r.score.fit_score})")
        if r.chosen:
            print(f"    style={r.chosen.style}: {r.chosen.subject}\n    " + r.chosen.body.replace("\n", "\n    ") + "\n")
    for r in results:
        if r.chosen:
            lines += ["", f"## {r.company}", f"**Why:** {', '.join(r.score.reasons)}", f"**Manager pick:** {r.pick.rationale}",
                      f"**Subject:** {r.chosen.subject}", "", r.chosen.body]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines))
    print("pipeline:", p.crm["pipeline_summary"].run({}).replace("\n", " "))
    print("report ->", a.out, "| trace:", p.tracer.summary())


if __name__ == "__main__":
    main()
