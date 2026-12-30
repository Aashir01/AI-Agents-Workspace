# Letting Claude drive a browser without handing it the keys

![Browser toolset executor filling a form](../media/browser-toolset.gif)

## The problem

Browser agents are useful for the boring web work: copying listings into a spreadsheet, filling the same
contact form for fifty leads, comparing a price across three shops. They are also the agents most likely
to do something you can't undo, like pay, book, send, or delete, and the ones most exposed to prompt
injection, because every page they read is written by a stranger.

## What was built

`browser_sidekick` has two engines.

The original one uses tools defined in this repo over Playwright, with an evaluator loop that checks the
result against success criteria.

The newer one, `claude_browser.py`, uses Claude's built-in browser toolset (`browser_toolset_20260801`).
The request declares one tool entry and Claude calls its members: `navigate`, `read_page`, `find`,
`form_input`, `left_click`, `screenshot`, tab tools and the rest. Claude knows these tools well, so the
repo only has to execute them correctly. That turned out to be most of the work:

- Batches run in order and stop at the first failure. Every later call gets the exact halt message the
  API expects, and every result echoes `toolset_name: "browser"`.
- Element references (`ref_5`) stay stable until the page navigates, then they are rejected as stale so
  Claude re-reads the page instead of clicking the wrong thing.
- The viewport is fixed at 1280x800. Screenshots fit the image limits without resizing, so Claude's
  pixel coordinates land where it thinks they do.
- Tabs and popups are reported with `browser_state` blocks.

## The safety layer

The API runs its own prompt-injection classifiers. On top of that, the executor checks every single call,
because one turn can carry ten actions:

| Risk | Check |
|---|---|
| Going somewhere it shouldn't | Domain allowlist, checked again after redirects; only http and https |
| Paying, booking, sending, deleting | Clicks on those controls, and Enter inside a form, wait for human approval. A refusal tells Claude to stop and report what is ready |
| Card numbers and passwords | These fields only accept `{{secret:card}}` placeholders, filled from a vault. The real number never enters the conversation, and `read_page` shows the field as `•••` |
| Instructions hidden in a page | Page text is screened and flagged to Claude as untrusted content |
| Running page scripts, uploading files | Those toolset members stay disabled |

## How it was tested

Six tests run a real headless Chromium against a local demo site. They fill and submit a contact form
through refs (with the approval gate firing on "Send message"). They check the halt behaviour and stale
refs after navigation, refuse `javascript:`, `file:` and off-list domains, open and close tabs, take
screenshots and zooms, and run the agent loop against a scripted stand-in for the API.

The tests caught a real hole before it shipped. Claude can target the `<label>` of a field instead of
the input. Filling the "Card number" label reached the card input without the card check, so a literal
card number would have gone through. The check now resolves the label to its control first, and the
test covers both paths.

## What is not proven yet

The executor has not been run against the live API from this environment. The scripted tests pin the
request and result shapes to the published toolset documentation, but the first live run should be on
the demo site (`python -m browser_sidekick.claude_browser "..." --demo`) before any real website.
