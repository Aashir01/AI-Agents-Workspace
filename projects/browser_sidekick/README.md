# 05 · Browser Automation "Sidekick"

A supervised browser agent for form filling, price comparison, bookings and data collection.

**Builds on:** Sidekick (wk 4: worker + evaluator with success criteria) · Playwright MCP

## How it works

```
task + success criteria
  └─► worker agent ── navigate · snapshot · click · type_text · select_option · extract_tables · save_csv · screenshot
         ▲               (Playwright; elements addressed by stable refs e1, e2 … like Playwright MCP)
         │ feedback
  evaluator (LLM judge, structured Verdict) ──► accepted? done : retry with feedback (bounded rounds)
```

## Safety built in

| Risk | Control |
|---|---|
| Irreversible actions | Clicks on submit / pay / book / confirm / send / delete need **human approval** |
| Payment & passwords | Card/password fields can't be typed into; credentials come from a **secrets vault** via `{{secret:NAME}}` (env `SIDEKICK_SECRET_NAME`) and are masked in snapshots |
| Wandering off-site | **Domain allowlist** for navigation and links |
| Prompt injection from pages | Page text is wrapped as untrusted and scanned; the model is warned |
| Audit | Every action (navigate, type, select, click, approval) is logged; screenshots on demand |

## Run

```bash
python -m browser_sidekick --demo          # 4 tasks against the bundled demo site (shops, forms, booking, directory)
python -m browser_sidekick "Find the cheapest flight ... on https://..." --allow example.com
python -m browser_sidekick --mcp "..."      # drive the official @playwright/mcp server instead (needs Node/npx)
```

Requires `pip install playwright` and a Chromium (`playwright install chromium`, or set `PLAYWRIGHT_CHROMIUM_PATH`).
The offline policy is scripted for the demo site; with `ANTHROPIC_API_KEY` set, Claude drives the browser on any site.
