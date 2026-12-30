# 07 · Document-Heavy Workflows: Legal, Compliance, HR, Invoices

Reads documents, extracts them into typed data, checks them against business rules and policy playbooks,
flags problems with evidence, drafts the next communication, and routes anything risky to a human.

**Builds on:** Structured outputs · guardrails · RAG

## Pipeline

```
file (txt · md · pdf · scanned image via Claude vision)
  ─► classify (invoice / contract / offer letter / other)              structured output
  ─► extract to schema (Invoice · Contract · OfferLetter)              structured output, values copied verbatim
  ─► rules (checks.py) ─► Flags with severity, evidence, policy
  ─► RAG over policy playbooks attaches the governing policy text + suggested language to each flag
  ─► draft: approval memo · vendor query · contract redline memo · HR correction
  ─► PII redaction (SSN / card) on stored data and drafts
  ─► route: auto (no medium+ flags) or human review queue  ─►  reviewer decision (audited)
```

| Document | Example checks |
|---|---|
| Invoices | line math, subtotal/total, due date, approved vendor, **bank-detail change (fraud)**, duplicate invoice, PO exists/open/vendor/within 5%, approval threshold |
| Contracts | uncapped liability, one-sided indemnity, auto-renewal notice < 60 days, payment terms < net 30, unilateral price increases, governing law, missing confidentiality |
| Offer letters | salary band, at-will / background check / CIIA clauses, **government ID in letter**, response window |

The LLM reads and writes; **deterministic rules decide** what's wrong, so results are explainable and testable.

## Run

```bash
python -m doc_workflows                         # process data/inbox → output/docs (drafts, JSON, summary.csv, audit.jsonl)
python -m doc_workflows contracts/ --out output/legal
uvicorn doc_workflows.server:app                # POST /documents · GET /queue · POST /queue/{id}/decision · GET /audit
```

The API accepts `.txt`, `.md`, `.pdf` and `.eml` uploads up to 20 MB. When `AGENTKIT_API_KEYS` is set,
every route needs a key and review decisions need an admin key. Items routed to review also appear in the
[operations dashboard](../dashboard).

Edit `data/master_data.json` (vendors, POs, salary bands) and `data/policies/*.md` (your playbooks) to adapt it.
