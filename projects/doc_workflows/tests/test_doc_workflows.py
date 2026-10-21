import io

import pytest
from fastapi.testclient import TestClient

from agentkit import MockLLM
from doc_workflows.pipeline import DATA, DocumentProcessor, mock_policy
from doc_workflows.server import create_app

INBOX = DATA / "inbox"


@pytest.fixture
def proc():
    return DocumentProcessor(MockLLM(mock_policy))


def codes(r):
    return {f.code for f in r.flags}


def test_clean_invoice_auto_routes(proc):
    r = proc.process(INBOX / "invoice_acme_1042.txt")
    assert r.doc_type == "invoice" and r.route == "auto" and codes(r) == {"CONTROLLER_APPROVAL"}
    assert r.draft.kind == "approval_memo"


def test_bad_invoice_flags(proc):
    r = proc.process(INBOX / "invoice_brightlight_88.txt")
    assert {"LINE_MATH", "UNKNOWN_VENDOR", "NO_PO", "DUE_DATE"} <= codes(r)
    assert r.route == "review" and r.draft.kind == "vendor_query" and "700.00" in r.draft.body


def test_bank_change_fraud_and_duplicates(proc, tmp_path):
    text = (INBOX / "invoice_acme_1042.txt").read_text().replace("0012345678", "7777777777").replace("INV-1042", "INV-0999")
    p = tmp_path / "inv.txt"
    p.write_text(text)
    r = proc.process(p)
    assert {"BANK_CHANGE", "DUPLICATE"} <= codes(r) and r.max_severity == "critical"
    assert "7777777777" not in r.draft.body or r.draft.kind == "vendor_query"


def test_contract_review_with_playbook_language(proc):
    r = proc.process(INBOX / "contract_cloudhost_msa.txt")
    assert {"UNCAPPED_LIABILITY", "ONE_SIDED_INDEMNITY", "AUTO_RENEWAL", "PAYMENT_TERMS", "GOVERNING_LAW",
            "UNILATERAL_PRICE"} <= codes(r)
    assert r.draft.kind == "redline_memo" and "12 months preceding the claim" in r.draft.body
    assert all("Playbook" in f.policy for f in r.flags)
    nda = proc.process(INBOX / "contract_dataco_nda.txt")
    assert nda.flags == [] and nda.route == "auto"


def test_offer_letter_pii_is_redacted(proc):
    r = proc.process(INBOX / "offer_letter_jordan.txt")
    assert {"GOV_ID", "SALARY_BAND", "AT_WILL"} <= codes(r)
    assert "123-45-6789" not in str(r.data) and "123-45-6789" not in r.draft.body


def test_review_queue_and_api(proc):
    c = TestClient(create_app(proc))
    up = c.post("/documents", files={"file": ("bl.txt", io.BytesIO((INBOX / "invoice_brightlight_88.txt").read_bytes()))}).json()
    assert up["route"] == "review" and up["queue_id"]
    assert len(c.get("/queue").json()) == 1
    assert c.post(f"/queue/{up['queue_id']}/decision", json={"decision": "rejected", "reviewer": "kim"}).json()["ok"]
    assert c.get("/queue").json() == [] and c.get("/audit").json()["approvals"] == 1
