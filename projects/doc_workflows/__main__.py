"""Document workflows CLI.

    python -m doc_workflows                      # process the sample inbox
    python -m doc_workflows path/to/folder_or_file --out output/docs
    python -m doc_workflows --watch inbox/ --every 60   # poll a folder (or IMAP, INBOX_BACKEND=imap)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from agentkit import Tracer, claude_available

from .pipeline import DATA, DocumentProcessor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=str(DATA / "inbox"))
    ap.add_argument("--out", default="output/docs")
    ap.add_argument("--watch", metavar="FOLDER", help="keep polling FOLDER (or the IMAP inbox) for new documents")
    ap.add_argument("--every", type=int, default=60, help="poll interval in seconds for --watch")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = DocumentProcessor(tracer=Tracer(out / "audit.jsonl", project="doc_workflows"))
    print(f"Document workflows ({'Claude' if claude_available() else 'offline mock'} mode)\n")
    if a.watch:
        import time

        from agentkit.integrations.inbox import inbox_from_env

        inbox = inbox_from_env(a.watch)
        print(f"watching {a.watch} every {a.every}s (Ctrl+C to stop)")
        while True:
            new = inbox.fetch()
            if new:
                report(proc, [proc.process(f) for f in new], out)
            time.sleep(a.every)
    p = Path(a.path)
    results = proc.process_folder(p) if p.is_dir() else [proc.process(p)]
    report(proc, results, out)


def report(proc: DocumentProcessor, results: list, out: Path) -> None:
    new_file = not (out / "summary.csv").exists()
    with (out / "summary.csv").open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["file", "type", "route", "max_severity", "flags"])
        for r in results:
            name = Path(r.path).name
            w.writerow([name, r.doc_type, r.route, r.max_severity, "; ".join(x.code for x in r.flags)])
            print(f"{name:32} {r.doc_type:13} {r.route:7} {r.max_severity:9} {', '.join(x.code for x in r.flags)}")
            if r.draft:
                (out / f"{Path(r.path).stem}.{r.draft.kind}.md").write_text(
                    f"To: {r.draft.to}\nSubject: {r.draft.subject}\n\n{r.draft.body}\n")
            (out / f"{Path(r.path).stem}.json").write_text(json.dumps(
                {"data": r.data, "flags": [x.model_dump() for x in r.flags]}, indent=2))
    print(f"\n{sum(r.route == 'review' for r in results)} document(s) queued for human review. Outputs in {out}/")


if __name__ == "__main__":
    main()
