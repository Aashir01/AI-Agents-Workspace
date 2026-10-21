"""Review dashboard API:  uvicorn doc_workflows.server:app

POST /documents (upload a file) -> processed result + queue id
GET  /queue                     -> documents waiting for a human
POST /queue/{id}/decision       -> approve / reject / request changes (audited)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .pipeline import DocumentProcessor


class Decision(BaseModel):
    decision: str  # approved | rejected | changes_requested
    reviewer: str
    note: str = ""


def create_app(processor: DocumentProcessor | None = None) -> FastAPI:
    proc = processor or DocumentProcessor()
    app = FastAPI(title="Document workflows")

    @app.post("/documents")
    async def upload(file: UploadFile = File(...)):
        suffix = Path(file.filename or "doc.txt").suffix or ".txt"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
        r = proc.process(tmp.name)
        return {"doc_type": r.doc_type, "route": r.route, "queue_id": r.queue_id, "max_severity": r.max_severity,
                "flags": [f.model_dump() for f in r.flags], "draft": r.draft.model_dump() if r.draft else None,
                "data": r.data}

    @app.get("/queue")
    def queue(status: str = "pending"):
        return [i.__dict__ for i in proc.queue.list(status=status, kind="document_review")]

    @app.post("/queue/{item_id}/decision")
    def decide(item_id: int, d: Decision):
        if d.decision not in ("approved", "rejected", "changes_requested"):
            raise HTTPException(422, "invalid decision")
        if not proc.queue.get(item_id):
            raise HTTPException(404, "not found")
        proc.decide(item_id, d.decision, d.reviewer, d.note)
        return {"ok": True}

    @app.get("/audit")
    def audit():
        return proc.tracer.summary()

    return app


app = create_app()
