# 01 · Industry Customer-Support Agent

A vertical support agent for **clinics, real-estate agencies and e-commerce stores**. It answers from the
company's own documents with citations, books appointments, looks up orders, and hands over to a human
with a full ticket when it should.

**Builds on:** Digital Twin (persona per business) · RAG (wk 6) · guardrails (wk 2) · human-in-the-loop (wk 4)

## What it does

| Capability | How |
|---|---|
| Grounded answers | Hybrid RAG (BM25 + dense vectors, reciprocal-rank fusion, query expansion, contextual chunk headers). Every answer cites `[Document § Section]`. |
| Anti-hallucination | Output **groundedness guard**: if the answer isn't supported by retrieved passages it is withheld and a human confirms instead. |
| Appointment booking | SQLite appointment book with opening hours, service durations, conflict detection, references, cancellation. Multi-turn slot filling. |
| Order status | `lookup_order` tool (e-commerce profile). |
| Human handoff | Explicit requests, frustration, out-of-scope topics (legal, clinical, chargebacks) and **emergencies** open a ticket in a durable queue with the transcript; the AI then stays out until a human resolves it. |
| Security | Prompt-injection guard; card/SSN numbers are blocked on input and redacted on output. |
| Digital twin | `industries.py` holds each business's persona, services, hours and escalation policy - add a vertical with one profile + a docs folder. |
| Observability | Every LLM call, tool call, guardrail decision and handoff is traced (`/metrics`: tokens, cost, latency). |

## Run

```bash
python -m support_agent --industry clinic --demo        # scripted conversation
python -m support_agent --industry ecommerce            # interactive
SUPPORT_INDUSTRY=real_estate uvicorn support_agent.server:app --reload   # web widget at http://localhost:8000
```

API: `POST /chat {message, session_id}` · `GET /handoffs` · `POST /handoffs/{id}/reply` · `POST /handoffs/{id}/resolve` · `GET /appointments` · `GET /metrics`

Without `ANTHROPIC_API_KEY` the agent runs on a deterministic offline policy (same tools, same guardrails);
with a key it runs on Claude (`claude-opus-5-5`, adaptive thinking, prompt caching, refusal fallbacks).

## Files

- `agent.py` – agent, tools, guardrail wiring, handoff logic, offline policy
- `booking.py` – appointment book, date/time parsing, demo orders
- `industries.py` – business profiles (the "digital twin")
- `server.py` – FastAPI app + embeddable chat widget
- `data/<industry>/*.md` – the company documents the agent answers from
