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

## Engine 2: Claude's built-in browser toolset

`claude_browser.py` runs the same kind of task on Claude's `browser_toolset_20260801`. The request declares a
single `{"type": "browser_toolset_20260801"}` tool and Claude calls its members (`navigate`, `read_page`,
`find`, `form_input`, `left_click`, `type`, `key`, `scroll`, `screenshot`, `zoom`, tab tools...). The
executor runs them on Playwright:

- batches run in order and stop at the first failure, with the API's halt text for the calls after it
- `read_page` and `find` hand out refs (`ref_5`) that stay valid until the tab navigates, then are refused as stale
- a fixed 1280x800 viewport, so screenshots need no resizing and coordinates map 1:1
- `browser_state` blocks report tabs and popups

The safety table below applies to this engine too, and is checked before every call in a batch.
`javascript_exec`, `file_upload`, `read_console` and `read_network` stay disabled.

![Browser toolset](../../docs/media/browser-toolset.gif)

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
python -m browser_sidekick.claude_browser "Compare the price of the Volt 65W charger" --demo   # Claude's browser toolset
```

`claude_browser` needs credentials: `ant auth login` or `ANTHROPIC_API_KEY` (ant CLI:
https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart). Its tests run offline against
a scripted stand-in for the API.

Requires `pip install playwright` and a Chromium (`playwright install chromium`, or set `PLAYWRIGHT_CHROMIUM_PATH`).
The offline policy is scripted for the demo site; with `ANTHROPIC_API_KEY` set, Claude drives the browser on any site.
