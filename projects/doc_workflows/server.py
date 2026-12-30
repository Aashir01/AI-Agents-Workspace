"""Review dashboard API:  uvicorn doc_workflows.server:app

POST /documents (upload a file) -> processed result + queue id
GET  /queue                     -> documents waiting for a human
POST /queue/{id}/decision       -> approve / reject / request changes (audited)
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from agentkit.security import Principal, Security

from .pipeline import DocumentProcessor


class Decision(BaseModel):
    decision: str  # approved | rejected | changes_requested
    reviewer: str
    note: str = ""


MAX_UPLOAD = 20 * 1024 * 1024
ALLOWED = {".txt", ".md", ".pdf", ".eml"}


def create_app(processor: DocumentProcessor | None = None, security: Security | None = None) -> FastAPI:
    """Auth via ``AGENTKIT_API_KEYS`` (open when unset); decisions need an admin key."""
    proc = processor or DocumentProcessor()
    sec = security or Security()
    app = FastAPI(title="Document workflows")

    @app.post("/documents")
    async def upload(file: UploadFile = File(...), _: Principal = Depends(sec.principal)):
        suffix = (Path(file.filename or "doc.txt").suffix or ".txt").lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"unsupported file type {suffix}")
        content = await file.read(MAX_UPLOAD + 1)
        if len(content) > MAX_UPLOAD:
            raise HTTPException(413, "file too large")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / f"upload{suffix}"
            path.write_bytes(content)
            r = proc.process(path)
        return {"doc_type": r.doc_type, "route": r.route, "queue_id": r.queue_id, "max_severity": r.max_severity,
                "flags": [f.model_dump() for f in r.flags], "draft": r.draft.model_dump() if r.draft else None,
                "data": r.data}

    @app.get("/queue")
    def queue(status: str = "pending", _: Principal = Depends(sec.principal)):
        return [i.__dict__ for i in proc.queue.list(status=status, kind="document_review")]

    @app.post("/queue/{item_id}/decision")
    def decide(item_id: int, d: Decision, _: Principal = Depends(sec.admin)):
        if d.decision not in ("approved", "rejected", "changes_requested"):
            raise HTTPException(422, "invalid decision")
        if not proc.queue.get(item_id):
            raise HTTPException(404, "not found")
        proc.decide(item_id, d.decision, d.reviewer, d.note)
        return {"ok": True}

    @app.get("/audit")
    def audit(_: Principal = Depends(sec.principal)):
        return proc.tracer.summary()

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    return app


app = create_app()
