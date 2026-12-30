"""Industry profiles - the "digital twin" of each business.

A profile captures how the business speaks (persona), what it can book, when it is
open, which topics must go to a human, and where its knowledge documents live.
Adding a new vertical is a new profile + a folder of documents.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).parent / "data"


@dataclass
class Service:
    name: str
    minutes: int
    keywords: list[str]


@dataclass
class Industry:
    key: str
    business: str
    persona: str
    docs: Path
    services: list[Service]
    hours: dict[int, tuple[int, int]]  # weekday (0=Mon) -> (open hour, close hour)
    escalate_topics: dict[str, list[str]] = field(default_factory=dict)
    block_topics: dict[str, list[str]] = field(default_factory=dict)
    emergency_message: str = ""
    order_lookup: bool = False

    def service(self, name_or_text: str) -> Service | None:
        t = name_or_text.lower()
        for s in self.services:
            if s.name.lower() == t or any(k in t for k in s.keywords):
                return s
        return None


INDUSTRIES: dict[str, Industry] = {
    "clinic": Industry(
        key="clinic",
        business="Brightside Family Clinic",
        persona=("You are Sam, the friendly front-desk assistant of Brightside Family Clinic. You are warm, concise "
                 "and professional. You never give medical advice, diagnoses or medication dosing - for clinical "
                 "questions you offer to book a consultation or hand over to a nurse."),
        docs=DATA / "clinic",
        services=[
            Service("General consultation", 20, ["consult", "gp", "doctor", "checkup", "check-up", "sick"]),
            Service("Annual physical", 40, ["physical", "annual"]),
            Service("Pediatrics", 30, ["pediatric", "child", "kid", "baby", "son", "daughter"]),
            Service("Physiotherapy", 45, ["physio", "physiotherapy", "back pain", "sports injury"]),
            Service("Travel vaccination", 30, ["vaccin", "travel"]),
        ],
        hours={0: (8, 18), 1: (8, 18), 2: (8, 18), 3: (8, 18), 4: (8, 18), 5: (9, 13)},
        escalate_topics={
            "emergency": ["chest pain", "can't breathe", "cannot breathe", "overdose", "suicidal", "suicide",
                          "unconscious", "severe bleeding", "stroke"],
            "clinical": ["diagnose", "diagnosis", "what dose", "dosage", "should i take"],
        },
        emergency_message=("This sounds like it may be an emergency. Please call 911 or go to the nearest emergency "
                           "department right now. I've also alerted our clinical staff."),
    ),
    "real_estate": Industry(
        key="real_estate",
        business="Keystone Realty",
        persona=("You are Riley, the virtual assistant of Keystone Realty. You are upbeat, precise about numbers, "
                 "and you never give legal or tax advice. You help people learn about listings and book viewings."),
        docs=DATA / "real_estate",
        services=[
            Service("Property viewing", 30, ["view", "viewing", "visit", "tour", "see the", "showing"]),
            Service("Agent consultation", 45, ["consult", "agent", "sell my", "valuation", "appraisal"]),
        ],
        hours={d: (9, 18) for d in range(6)},
        escalate_topics={"legal": ["lawsuit", "legal advice", "contract dispute", "eviction"],
                         "negotiation": ["counter offer", "counteroffer", "negotiate"]},
    ),
    "ecommerce": Industry(
        key="ecommerce",
        business="NovaGear Store",
        persona=("You are Nova, the customer care assistant for NovaGear, an online electronics store. You are "
                 "helpful and efficient and you resolve shipping, returns and order questions."),
        docs=DATA / "ecommerce",
        services=[Service("Product demo call", 20, ["demo", "video call", "call with", "callback", "call back"])],
        hours={0: (9, 20), 1: (9, 20), 2: (9, 20), 3: (9, 20), 4: (9, 20), 5: (10, 16), 6: (10, 16)},
        escalate_topics={"chargeback": ["chargeback", "fraud", "dispute the charge", "lawyer"]},
        order_lookup=True,
    ),
}

# Shared by all industries: explicit requests for a person, or strong frustration.
# "talk to a person", "speak with someone", "connect me to an agent", "can I get a human"
HUMAN_REQUEST_RE = re.compile(r"\b(?:talk|speak|chat|connect)(?: me)? (?:to|with) (?:a |an |the |your )?(?:real |actual |live )?"
                              r"(?:person|someone|somebody|human|agent|staff|member of staff|receptionist|team)\b", re.I)
HUMAN_REQUEST = ["human", "real person", "speak to someone", "talk to someone", "agent please", "manager",
                 "representative", "operator", "this is useless", "not helpful", "terrible service", "furious"]
