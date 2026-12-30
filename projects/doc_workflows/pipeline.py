"""Document workflow: ingest -> classify -> extract -> check -> flag -> draft -> route (auto / human review).

* Extraction uses Claude structured outputs against typed schemas (PDFs and scanned images via
  vision in live mode).
* Rules (``checks.py``) decide what is wrong; RAG over the company's policy playbooks attaches
  the relevant policy text and suggested language to every flag.
* Drafts (approval memos, vendor queries, contract redline memos, HR corrections) are generated
  from flags + policy; PII is redacted from everything stored or drafted.
* Anything with a medium+ flag goes to a durable human review queue; every step is audited.
"""
from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentkit import ApprovalQueue, KnowledgeBase, Tracer, get_llm, redact_pii
from agentkit.llm import MockRequest
from agentkit.rag import read_text

from .checks import check_contract, check_invoice, check_offer
from .models import Classification, Clause, Contract, Draft, Flag, Invoice, LineItem, OfferLetter

DATA = Path(__file__).parent / "data"
SCHEMAS = {"invoice": Invoice, "contract": Contract, "offer_letter": OfferLetter}
SEVERITY = {"low": 0, "medium": 1, "high": 2, "critical": 3}


@dataclass
class DocResult:
    path: str
    doc_type: str
    confidence: float
    data: dict[str, Any] | None
    flags: list[Flag] = field(default_factory=list)
    draft: Draft | None = None
    route: str = "auto"  # auto | review | unsupported
    queue_id: int | None = None

    @property
    def max_severity(self) -> str:
        return max((f.severity for f in self.flags), key=SEVERITY.__getitem__, default="none")


class DocumentProcessor:
    def __init__(self, llm: Any | None = None, master: dict[str, Any] | None = None, queue: ApprovalQueue | None = None,
                 policies: Path = DATA / "policies", tracer: Tracer | None = None) -> None:
        self.llm = llm or get_llm(mock_policy)
        self.master = master or json.loads((DATA / "master_data.json").read_text())
        self.queue = queue if queue is not None else ApprovalQueue.shared("doc_workflows")
        self.policies = KnowledgeBase.from_folder(policies)
        self.tracer = tracer or Tracer(project="doc_workflows")

    # --------------------------------------------------------------- steps
    def ingest(self, path: str | Path) -> str | list[dict[str, Any]]:
        p = Path(path)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            media = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else f"image/{p.suffix.lower()[1:]}"
            return [{"type": "image", "source": {"type": "base64", "media_type": media,
                                                 "data": base64.standard_b64encode(p.read_bytes()).decode()}},
                    {"type": "text", "text": "Transcribe this document faithfully, preserving tables."}]
        return read_text(p)

    def _as_text(self, content: str | list[dict[str, Any]]) -> str:
        if isinstance(content, str):
            return content
        return self.llm.complete(system="You transcribe scanned business documents exactly.",
                                 messages=[{"role": "user", "content": content}], max_tokens=8000).text

    def classify(self, text: str) -> Classification:
        return self.llm.structured(
            system="Classify business documents as invoice, contract, offer_letter or other.",
            messages=[{"role": "user", "content": f"<document>\n{text[:6000]}\n</document>"}],
            schema=Classification, effort="low")

    def extract(self, text: str, doc_type: str):
        schema = SCHEMAS[doc_type]
        return self.llm.structured(
            system=(f"Extract a {doc_type.replace('_', ' ')} into the schema. Copy values exactly as written; dates as "
                    "YYYY-MM-DD; use null when a field is absent. Never infer values that are not in the document."),
            messages=[{"role": "user", "content": f"<document>\n{text}\n</document>"}], schema=schema)

    def check(self, doc_type: str, obj: Any) -> list[Flag]:
        flags = {"invoice": lambda: check_invoice(obj, self.master), "contract": lambda: check_contract(obj),
                 "offer_letter": lambda: check_offer(obj, self.master)}[doc_type]()
        for f in flags:  # attach the governing policy text (RAG over the playbooks)
            if f.policy:
                hits = self.policies.search(f.policy.split("§")[-1] + " " + f.message, k=1)
                if hits:
                    f.policy = f"{hits[0].chunk.citation()}: {hits[0].chunk.text}"
        return sorted(flags, key=lambda f: -SEVERITY[f.severity])

    def draft(self, doc_type: str, obj: Any, flags: list[Flag]) -> Draft:
        listing = "\n".join(f"- [{f.severity}] {f.code}: {f.message}" + (f"\n  policy: {f.policy}" if f.policy else "")
                            for f in flags) or "- none"
        d: Draft = self.llm.structured(
            system=DRAFT_PROMPT, schema=Draft,
            messages=[{"role": "user", "content": f"Document type: {doc_type}\n<data>\n{obj.model_dump_json(indent=1)}\n</data>\n"
                                                  f"<flags>\n{listing}\n</flags>"}])
        d.body = redact_pii(d.body, {"ssn", "card"})
        return d

    # ----------------------------------------------------------------- run
    def process(self, path: str | Path) -> DocResult:
        with self.tracer.span("agent", "document", path=str(path)) as span:
            text = self._as_text(self.ingest(path))
            cls = self.classify(text)
            span.attrs.update(doc_type=cls.doc_type, confidence=cls.confidence)
            if cls.doc_type == "other" or cls.confidence < 0.6:
                r = DocResult(str(path), cls.doc_type, cls.confidence, None, route="review")
                r.queue_id = self.queue.submit("document_review", {"path": str(path), "reason": "unclassified"})
                return r
            obj = self.extract(text, cls.doc_type)
            flags = self.check(cls.doc_type, obj)
            draft = self.draft(cls.doc_type, obj, flags)
            data = json.loads(redact_pii(obj.model_dump_json(), {"ssn", "card"}))
            r = DocResult(str(path), cls.doc_type, cls.confidence, data, flags, draft)
            if any(SEVERITY[f.severity] >= 1 for f in flags):
                r.route = "review"
                r.queue_id = self.queue.submit("document_review", {
                    "path": str(path), "doc_type": cls.doc_type, "flags": [f.model_dump() for f in flags],
                    "draft": draft.model_dump(), "data": data})
            for f in flags:
                self.tracer.record("guardrail", f.code, passed=False, severity=f.severity, path=str(path))
            span.attrs.update(route=r.route, flags=len(flags))
            return r

    def process_folder(self, folder: str | Path) -> list[DocResult]:
        return [self.process(p) for p in sorted(Path(folder).iterdir()) if p.is_file()]

    def decide(self, queue_id: int, decision: str, reviewer: str, note: str = "") -> None:
        """Human decision on a queued document (approved / rejected / changes_requested)."""
        self.queue.resolve(queue_id, decision, reviewer=reviewer, note=note)
        self.tracer.record("approval", "document_review", queue_id=queue_id, decision=decision, reviewer=reviewer)


DRAFT_PROMPT = """You are an operations analyst. Draft the next communication for this document:
- invoice with no medium+ flags -> approval_memo to the approver; otherwise vendor_query to the vendor listing
  each discrepancy precisely and what is needed.
- contract -> redline_memo to legal: one numbered item per flag with the issue, the clause text, and suggested
  replacement language from the policy.
- offer_letter -> hr_correction to the recruiter listing every fix.
Be specific and professional. Never include SSNs, card or bank numbers in the draft."""


# ============================================================ offline policy
def _num(s: str) -> float:
    return float(re.sub(r"[^\d.]", "", s))


def _field(text: str, name: str) -> str | None:
    m = re.search(rf"^{name}:\s*(.+)$", text, re.M | re.I)
    return m.group(1).strip() if m else None


def mock_policy(req: MockRequest):
    text = req.last_user_text
    doc = re.search(r"<document>\n(.*)\n</document>", text, re.S)
    doc_text = doc.group(1) if doc else ""
    if req.schema is Classification:
        head = doc_text[:300].upper()
        t = ("invoice" if "INVOICE" in head else "offer_letter" if "OFFER OF EMPLOYMENT" in head
             else "contract" if re.search(r"AGREEMENT", head) else "other")
        return Classification(doc_type=t, confidence=0.97 if t != "other" else 0.4, reason="header keywords")
    if req.schema is Invoice:
        items = [LineItem(description=d.strip(), quantity=_num(q), unit_price=_num(u), amount=_num(a))
                 for d, q, u, a in re.findall(r"^(.+?) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)$", doc_text, re.M)]
        bank = re.search(r"Account (\d+), Routing (\d+)", doc_text)
        return Invoice(vendor=doc_text.splitlines()[1].strip(), invoice_number=_field(doc_text, "Invoice Number"),
                       invoice_date=_field(doc_text, "Invoice Date"), due_date=_field(doc_text, "Due Date"),
                       po_number=_field(doc_text, "PO Number"), line_items=items,
                       subtotal=_num(_field(doc_text, "Subtotal")), tax=_num(re.search(r"Tax.*?:\s*([\d.]+)", doc_text).group(1)),
                       total=_num(_field(doc_text, "Total")), currency=_field(doc_text, "Currency") or "USD",
                       bank_account=bank.group(1) if bank else None, routing_number=bank.group(2) if bank else None)
    if req.schema is Contract:
        clauses = []
        topic_words = {"liability": "liabilit", "indemnification": "indemnif", "renewal": "renew", "payment": "pay",
                       "governing_law": "governing law", "confidentiality": "confidential", "termination": "terminat",
                       "term": "term."}
        for num, title, body in re.findall(r"^(\d+)\. ([\w ]+)\. (.+)$", doc_text, re.M):
            t = title.lower()
            topic = next((k for k, w in topic_words.items() if w in t or (k == "term" and t == "term")), "other")
            if topic == "term" and "renew" in body.lower():
                clauses.append(Clause(topic="renewal", text=body))
            if topic == "payment" and re.search(r"increase", body, re.I):
                clauses.append(Clause(topic="price_change", text=re.search(r"[^.]*increase[^.]*\.", body, re.I).group(0)))
            clauses.append(Clause(topic=topic, text=body))
        by = {c.topic: c.text for c in clauses}
        months = re.search(r"(\d+) months", by.get("term", ""))
        notice = re.search(r"at least (\d+) days", by.get("renewal", ""))
        pay = re.search(r"within (\d+) days", by.get("payment", ""))
        law = re.search(r"laws of (?:the )?(.+?)\.", by.get("governing_law", ""))
        cap = re.search(r"(?:shall not|shall) exceed ((?:USD|\$)\s?[\d,]+|[^,.]+)", by.get("liability", ""))
        parties = re.findall(r"between (.+?) (?:\(\"\w+\"\) )?and (.+?)(?: \(\"\w+\"\))?\.", doc_text)
        return Contract(title=doc_text.strip().splitlines()[0].title(), parties=list(parties[0]) if parties else [],
                        effective_date=re.search(r"\d{4}-\d{2}-\d{2}", doc_text).group(0),
                        term_months=int(months.group(1)) if months else None, auto_renews="renewal" in by,
                        renewal_notice_days=int(notice.group(1)) if notice else None,
                        payment_terms_days=int(pay.group(1)) if pay else None, governing_law=law.group(1) if law else None,
                        liability_cap=cap.group(1) if cap else None, clauses=clauses)
    if req.schema is OfferLetter:
        low = doc_text.lower()
        return OfferLetter(candidate=_field(doc_text, "Candidate"), position=_field(doc_text, "Position"),
                           base_salary=_num(_field(doc_text, "Base Salary").split(" per")[0]),
                           start_date=_field(doc_text, "Start Date"), offer_date=_field(doc_text, "Date"),
                           respond_by=(re.search(r"return by (\d{4}-\d{2}-\d{2})", doc_text) or [None, None])[1],
                           mentions_at_will="at-will" in low or "at will" in low, mentions_background_check="background" in low,
                           mentions_confidentiality_agreement="invention" in low or "confidentiality agreement" in low,
                           contains_government_id=bool(re.search(r"\b\d{3}-\d{2}-\d{4}\b", doc_text)))
    if req.schema is Draft:
        dtype = re.search(r"Document type: (\w+)", text).group(1)
        data = json.loads(re.search(r"<data>\n(.*)\n</data>", text, re.S).group(1))
        flags = re.findall(r"^- \[(\w+)\] (\w+): (.+)$", text, re.M)
        serious = [f for f in flags if f[0] in ("medium", "high", "critical")]
        suggestions = dict(re.findall(r"^- \[\w+\] (\w+): .+\n  policy: .*?Suggested language: \"(.+?)\"", text, re.M))
        if dtype == "invoice":
            if not serious:
                return Draft(kind="approval_memo", to="Finance controller", subject=f"Approve invoice {data['invoice_number']}",
                             body=(f"Invoice {data['invoice_number']} from {data['vendor']} for {data['currency']} {data['total']:,.2f} "
                                   f"matches {data['po_number']} and passed all checks.\n"
                                   + "\n".join(f"Note: {m}" for _, _, m in flags) + "\nRecommend approval."))
            return Draft(kind="vendor_query", to=data["vendor"], subject=f"Query on invoice {data['invoice_number']}",
                         body="Hello,\n\nBefore we can process this invoice we need the following resolved:\n"
                              + "\n".join(f"{i}. {m}" for i, (_, _, m) in enumerate(serious, 1))
                              + "\n\nPlease send a corrected invoice or the missing details.\n\nAccounts Payable, NovaGear")
        if dtype == "contract":
            items = []
            for i, (sev, code, msg) in enumerate(flags, 1):
                fix = suggestions.get(code)
                items.append(f"{i}. [{sev.upper()}] {msg}." + (f' Proposed language: "{fix}"' if fix else ""))
            return Draft(kind="redline_memo", to="Legal", subject=f"Redlines: {data['title']} ({' / '.join(data['parties'])})",
                         body="Review summary:\n" + ("\n".join(items) if items else "No issues found; OK to sign."))
        return Draft(kind="hr_correction", to="Recruiting", subject=f"Offer letter corrections: {data['candidate']}",
                     body="Please fix before sending:\n" + "\n".join(f"- {m}" for _, _, m in flags) if flags else "Offer letter OK.")
    return "ok"
