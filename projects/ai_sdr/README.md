# 02 · AI SDR – Lead Generation & Personal Outreach

An autonomous sales-development rep that **finds prospects, researches them, writes personal outreach and logs
everything to the CRM** – with compliance guardrails and a human approving every send.

**Builds on:** SDR project (wk 2: writer personas + sales-manager picker) · Deep Research · MCP tools (CRM server from project 08)

## Pipeline

```
prospects (JSON/CSV import) ─► ICP scoring (explainable rules, tiers A/B/C)
   ─► dedup / opt-out check in CRM (MCP)
   ─► research agent: company_profile ∥ recent_news ∥ crm_history (+ live web_search with Claude)
   ─► ResearchBrief (structured output: pains, triggers, verifiable hooks, sources)
   ─► 3 writer personas in parallel (professional / conversational / concise, structured EmailDraft)
   ─► sales-manager judge picks the best
   ─► compliance guardrails (banned hype, unverified numbers, must use a verified hook, no 3rd-party PII,
       length) → one automatic revision round
   ─► human approval ─► outbox (daily send cap) ─► CRM: log_activity + stage = contacted
```

Leads are processed concurrently. Every step is traced (tokens, cost, guardrail outcomes, approvals).

## Run

```bash
python -m ai_sdr --limit 5                    # approve each email in the terminal
python -m ai_sdr --limit 5 --auto-approve     # demo mode
python -m ai_sdr --import my_leads.csv --tier A
```

A Markdown campaign report is written to `output/sdr_campaign.md`. CRM state lives in the shared
`crm.sqlite3`, so you can inspect it with `python -m mcp_servers.ops_agent "What's in our sales pipeline?"`.

Customise what you sell and who you target in `models.py` (`ICP`). Replace `Outbox.deliver` with
SMTP/SendGrid/Gmail to send for real.
