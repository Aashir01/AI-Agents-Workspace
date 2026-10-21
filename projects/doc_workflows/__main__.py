"""Document workflows CLI.

    python -m doc_workflows                      # process the sample inbox
    python -m doc_workflows path/to/folder_or_file --out output/docs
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
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proc = DocumentProcessor(tracer=Tracer(out / "audit.jsonl"))
    print(f"Document workflows ({'Claude' if claude_available() else 'offline mock'} mode)\n")
    p = Path(a.path)
    results = proc.process_folder(p) if p.is_dir() else [proc.process(p)]
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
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
