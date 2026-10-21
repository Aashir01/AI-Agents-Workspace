from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ICP(BaseModel):
    """Ideal customer profile + what we sell."""

    product: str = "Receptionist AI - a 24/7 AI front desk that answers calls and chats, books appointments and hands over to staff"
    sender_name: str = "Alex Morgan"
    sender_company: str = "Receptionist AI"
    industries: list[str] = ["healthcare", "real_estate", "ecommerce"]
    min_size: int = 20
    max_size: int = 1000
    countries: list[str] = ["US", "UK", "CA"]
    target_titles: list[str] = ["operations", "experience", "practice manager", "coo", "customer", "patient", "broker"]
    pain_keywords: list[str] = ["hiring", "receptionist", "hold time", "reviews", "slow repl", "tickets", "after 5pm",
                                "backlog", "booking", "funding", "expan", "opened", "volume", "launch"]


class LeadScore(BaseModel):
    fit_score: int = Field(ge=0, le=100)
    tier: Literal["A", "B", "C", "disqualified"]
    reasons: list[str]


class ResearchBrief(BaseModel):
    company: str
    summary: str
    pains: list[str]
    triggers: list[str] = Field(description="Recent events that make outreach timely")
    personalization_hooks: list[str] = Field(description="Specific, verifiable facts to reference in the email")
    sources: list[str]


class EmailDraft(BaseModel):
    style: Literal["professional", "conversational", "concise"]
    subject: str
    body: str


class ManagerPick(BaseModel):
    chosen_style: Literal["professional", "conversational", "concise"]
    rationale: str
