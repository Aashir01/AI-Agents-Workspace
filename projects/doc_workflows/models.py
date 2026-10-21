"""Typed schemas for every document type (used with Claude structured outputs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["invoice", "contract", "offer_letter", "other"]


class Classification(BaseModel):
    doc_type: DocType
    confidence: float = Field(ge=0, le=1)
    reason: str


class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    amount: float


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    invoice_date: str = Field(description="YYYY-MM-DD")
    due_date: str = Field(description="YYYY-MM-DD")
    po_number: str | None
    line_items: list[LineItem]
    subtotal: float
    tax: float
    total: float
    currency: str
    bank_account: str | None
    routing_number: str | None


class Clause(BaseModel):
    topic: Literal["liability", "indemnification", "renewal", "payment", "price_change", "governing_law",
                   "confidentiality", "termination", "term", "other"]
    text: str


class Contract(BaseModel):
    title: str
    parties: list[str]
    effective_date: str
    term_months: int | None
    auto_renews: bool
    renewal_notice_days: int | None
    payment_terms_days: int | None
    governing_law: str | None
    liability_cap: str | None = Field(description="Cap text, or null if liability is uncapped/not addressed")
    clauses: list[Clause]


class OfferLetter(BaseModel):
    candidate: str
    position: str
    base_salary: float
    start_date: str
    offer_date: str
    respond_by: str | None
    mentions_at_will: bool
    mentions_background_check: bool
    mentions_confidentiality_agreement: bool
    contains_government_id: bool


class Flag(BaseModel):
    severity: Literal["low", "medium", "high", "critical"]
    code: str
    message: str
    evidence: str = ""
    policy: str = ""


class Draft(BaseModel):
    kind: Literal["approval_memo", "vendor_query", "redline_memo", "hr_correction"]
    to: str
    subject: str
    body: str
