"""Deterministic business rules. The LLM reads and drafts; rules decide what is a problem.

Each rule returns ``Flag``s with evidence and the policy section it enforces, so a
reviewer can see exactly why a document was stopped.
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from .models import Contract, Flag, Invoice, OfferLetter

APPROVED_LAW = ["new york", "delaware", "california", "england and wales"]


def _d(s: str) -> date:
    return date.fromisoformat(s)


def check_invoice(inv: Invoice, master: dict[str, Any]) -> list[Flag]:
    f: list[Flag] = []
    for li in inv.line_items:
        if abs(li.quantity * li.unit_price - li.amount) > 0.01:
            f.append(Flag(severity="high", code="LINE_MATH", message=f"'{li.description}': {li.quantity:g} x {li.unit_price:.2f} = "
                          f"{li.quantity * li.unit_price:.2f}, invoice says {li.amount:.2f}",
                          evidence=li.description, policy="Accounts Payable Policy"))
    if abs(sum(li.amount for li in inv.line_items) - inv.subtotal) > 0.01:
        f.append(Flag(severity="high", code="SUBTOTAL", message="line items do not sum to the subtotal"))
    if abs(inv.subtotal + inv.tax - inv.total) > 0.01:
        f.append(Flag(severity="high", code="TOTAL", message=f"subtotal + tax = {inv.subtotal + inv.tax:.2f}, total says {inv.total:.2f}"))
    if _d(inv.due_date) <= _d(inv.invoice_date):
        f.append(Flag(severity="medium", code="DUE_DATE", message=f"due date {inv.due_date} is not after invoice date {inv.invoice_date}",
                      policy="Accounts Payable Policy § Payment terms"))
    vendor = master["vendors"].get(inv.vendor)
    if not vendor:
        f.append(Flag(severity="high", code="UNKNOWN_VENDOR", message=f"'{inv.vendor}' is not in the approved vendor master",
                      policy="Accounts Payable Policy § Approved vendors"))
    elif inv.bank_account and inv.bank_account != vendor["bank_account"]:
        f.append(Flag(severity="critical", code="BANK_CHANGE", message="bank account differs from vendor master - possible payment fraud",
                      evidence=f"invoice {inv.bank_account} vs master {vendor['bank_account']}",
                      policy="Accounts Payable Policy § Bank details"))
    if inv.invoice_number in master["paid_invoices"]:
        f.append(Flag(severity="critical", code="DUPLICATE", message=f"invoice {inv.invoice_number} was already paid"))
    if inv.total > 1000:
        po = master["purchase_orders"].get(inv.po_number or "")
        if not po:
            f.append(Flag(severity="high", code="NO_PO", message=f"no valid purchase order ({inv.po_number})",
                          policy="Accounts Payable Policy § Purchase orders"))
        else:
            if po["status"] != "open":
                f.append(Flag(severity="high", code="PO_CLOSED", message=f"{inv.po_number} is {po['status']}"))
            if po["vendor"] != inv.vendor:
                f.append(Flag(severity="high", code="PO_VENDOR", message=f"{inv.po_number} belongs to {po['vendor']}"))
            if inv.total > po["amount"] * 1.05:
                f.append(Flag(severity="high", code="PO_EXCEEDED", message=f"total {inv.total:.2f} exceeds PO {po['amount']:.2f} by >5%",
                              policy="Accounts Payable Policy § Purchase orders"))
    if inv.total > 5000:
        f.append(Flag(severity="low", code="CONTROLLER_APPROVAL", message="above $5,000 - finance controller approval required",
                      policy="Accounts Payable Policy § Approval thresholds"))
    return f


def check_contract(c: Contract) -> list[Flag]:
    f: list[Flag] = []
    topics = {cl.topic for cl in c.clauses}
    by = {cl.topic: cl.text for cl in c.clauses}
    if not c.liability_cap:
        f.append(Flag(severity="critical", code="UNCAPPED_LIABILITY", message="no limitation of liability - liability is uncapped",
                      policy="Contract Review Playbook § Limitation of liability"))
    if "indemnification" in topics and not re.search(r"\beach party\b|\bmutual", by["indemnification"], re.I):
        f.append(Flag(severity="high", code="ONE_SIDED_INDEMNITY", message="indemnity is one-sided", evidence=by["indemnification"],
                      policy="Contract Review Playbook § Indemnification"))
    if c.auto_renews and (c.renewal_notice_days or 0) < 60:
        f.append(Flag(severity="medium", code="AUTO_RENEWAL", message=f"auto-renews with only {c.renewal_notice_days} days' notice (need 60)",
                      evidence=by.get("renewal", ""), policy="Contract Review Playbook § Auto-renewal"))
    if c.payment_terms_days is not None and c.payment_terms_days < 30:
        f.append(Flag(severity="medium", code="PAYMENT_TERMS", message=f"net {c.payment_terms_days} is shorter than net 30",
                      evidence=by.get("payment", ""), policy="Contract Review Playbook § Payment terms"))
    if "price_change" in topics or re.search(r"increase.{0,40}at any time", by.get("payment", ""), re.I):
        f.append(Flag(severity="high", code="UNILATERAL_PRICE", message="vendor may raise fees unilaterally",
                      evidence=by.get("price_change", by.get("payment", "")), policy="Contract Review Playbook § Price changes"))
    if c.governing_law and not any(a in c.governing_law.lower() for a in APPROVED_LAW):
        f.append(Flag(severity="high", code="GOVERNING_LAW", message=f"governing law '{c.governing_law}' is not pre-approved",
                      policy="Contract Review Playbook § Governing law"))
    if "confidentiality" not in topics:
        f.append(Flag(severity="high", code="NO_CONFIDENTIALITY", message="no confidentiality clause",
                      policy="Contract Review Playbook § Confidentiality"))
    return f


def check_offer(o: OfferLetter, master: dict[str, Any]) -> list[Flag]:
    f: list[Flag] = []
    band = master["salary_bands"].get(o.position)
    if band is None:
        f.append(Flag(severity="medium", code="NO_BAND", message=f"no salary band for '{o.position}'"))
    elif not band[0] <= o.base_salary <= band[1]:
        f.append(Flag(severity="high", code="SALARY_BAND", message=f"${o.base_salary:,.0f} is outside the band ${band[0]:,}-${band[1]:,}",
                      policy="HR Offer Letter Standards § Salary bands"))
    for ok, code, what in [(o.mentions_at_will, "AT_WILL", "at-will employment statement"),
                           (o.mentions_background_check, "BACKGROUND_CHECK", "background-check contingency"),
                           (o.mentions_confidentiality_agreement, "CIIA", "confidentiality & invention assignment reference")]:
        if not ok:
            f.append(Flag(severity="medium", code=code, message=f"missing {what}", policy="HR Offer Letter Standards § Required clauses"))
    if o.contains_government_id:
        f.append(Flag(severity="critical", code="GOV_ID", message="letter contains a government identifier (SSN)",
                      policy="HR Offer Letter Standards § Sensitive data"))
    if o.respond_by and _business_days(_d(o.offer_date), _d(o.respond_by)) < 5:
        f.append(Flag(severity="low", code="RESPONSE_WINDOW", message="candidate has fewer than 5 business days to respond",
                      policy="HR Offer Letter Standards § Response window"))
    return f


def _business_days(a: date, b: date) -> int:
    n, d = 0, a
    while d < b:
        d += timedelta(days=1)
        n += d.weekday() < 5
    return n
