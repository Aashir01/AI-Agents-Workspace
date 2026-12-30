"""pgvector store against a real Postgres (skipped when TEST_DATABASE_URL is not set)."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import numpy as np
import pytest

from agentkit.rag import Document, KnowledgeBase
from agentkit.vectorstore import VoyageEmbedder

DSN = os.getenv("TEST_DATABASE_URL")
pg = pytest.mark.skipif(not DSN, reason="set TEST_DATABASE_URL to a Postgres with pgvector")
CLINIC = Path("projects/support_agent/data/clinic")


@pg
def test_hybrid_search_and_tenant_isolation():
    from agentkit.vectorstore import PgVectorIndex

    a = PgVectorIndex(DSN, namespace="tenant_a", table="kb_test")
    b = PgVectorIndex(DSN, namespace="tenant_b", table="kb_test")
    a.clear(), b.clear()
    KnowledgeBase(a).add_documents([Document("pets", "## Pets\nCats are allowed; dogs are not allowed.", "Rules")])
    KnowledgeBase(b).add_documents([Document("hours", "## Hours\nWe open at 9am on Saturdays.", "Hours")])
    hits = a.search("Can I bring my dog?")
    assert hits and "dogs are not allowed" in hits[0].chunk.text and hits[0].chunk.section == "Pets"
    assert all("Saturdays" not in h.chunk.text for h in a.search("when do you open on saturday"))  # isolated
    assert len(a) == 1 and len(b) == 1


@pg
def test_folder_sync_reindexes_only_on_change(monkeypatch, tmp_path):
    from agentkit import vectorstore

    monkeypatch.setenv("DATABASE_URL", DSN)
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Policies\n\n## Refunds\nRefunds take 5 business days.")
    kb = vectorstore.knowledge_base(folder, namespace="sync_test")
    assert "5 business days" in kb.search("refund time")[0].chunk.text
    calls = []
    monkeypatch.setattr(KnowledgeBase, "add_documents", lambda self, *a, **k: calls.append(1))
    vectorstore.knowledge_base(folder, namespace="sync_test")
    assert calls == []  # unchanged folder -> no re-embedding
    (folder / "a.md").write_text("# Policies\n\n## Refunds\nRefunds take 3 business days.")
    vectorstore.knowledge_base(folder, namespace="sync_test")
    assert calls == [1]


@pg
def test_support_agent_on_pgvector(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", DSN)
    from support_agent.agent import SupportAgent

    r = SupportAgent("clinic", tenant="pg_clinic").chat("How much is a flu shot?")
    assert "$35" in r.text


def test_voyage_embedder_request_shape():
    seen = []

    def handler(req):
        seen.append(req)
        n = len(__import__("json").loads(req.content)["input"])
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [3.0, 4.0]} for i in range(n)]})

    e = VoyageEmbedder(api_key="k", dim=2, http=httpx.Client(transport=httpx.MockTransport(handler)))
    v = e.embed(["a", "b"])
    assert np.allclose(v[0], [0.6, 0.8]) and e.embed_query("q").shape == (2,)
    body = __import__("json").loads(seen[-1].content)
    assert body["input_type"] == "query" and body["model"] == "voyage-3.5"
