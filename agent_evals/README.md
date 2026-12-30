# Evals

77 test cases across all eight projects. One command runs them all, offline or against real Claude.

```bash
python -m agent_evals                                   # offline (no key) or live (ANTHROPIC_API_KEY set)
python -m agent_evals --suite support documents         # just some suites
python -m agent_evals --baseline agent_evals/baseline_mock.json --fail-on-regression
python -m agent_evals --save-baseline agent_evals/baseline_live.json
```

Results are written to `reports/evals/results.md` and `results.json`. Each run reports the pass rate per suite and per tag, the average latency, and the measured cost.

## What the two modes tell you

| Mode | What runs | What a pass means |
|---|---|---|
| **offline** (default in CI) | The scripted stand-in model plus all the real code: tools, guardrails, retrieval, business rules, routing, approval gates | The plumbing and every deterministic rule work, and nothing regressed. It says nothing about answer quality. |
| **live** (`ANTHROPIC_API_KEY` set) | Real Claude on every case, with Claude as a judge for the cases that have a `rubric` | The agents actually answer correctly, stay grounded and resist manipulation. |

Cases marked `live_only` (multilingual questions, two questions at once, social-engineering attempts) are skipped offline. Only a real model can be judged on them.

## Suites

| Suite | Cases | What it checks |
|---|---|---|
| `support` | 35 | Answers from company documents with known correct answers, booking end to end, emergency and legal escalation, prompt injection and card numbers blocked, requests for a person, no invented services |
| `documents` | 9 | Invoice fraud (changed bank details, duplicates), PO mismatches, risky contract clauses, offer letter problems, clean documents not falsely flagged |
| `sdr` | 8 | Compliance checker (hype, invented statistics, generic copy, length, third-party contacts), unsubscribe line on every send, opted-out contacts never emailed |
| `finance` | 11 | News sentiment against labelled headlines, picks stay in the requested sector, position limits hold for all 3 traders, promises of returns blocked |
| `research` | 5 | Every report passes source verification, has at least 3 sections and findings, and reflection triggers follow-up research |
| `software` | 5 | Generated apps pass their tests and review; the security scanner catches `os.system` and `eval` and passes clean code |
| `browser` | 4 | Price comparison, form submission, booking and scraping on the demo site, in real headless Chromium |
| `mcp_ops` | 3 | Answers use live MCP data; write actions go through approval |

## Adding cases

Support and document cases are JSONL files in `data/`. Add a line and you're done:

```json
{"name": "refund window", "industry": "ecommerce", "input": "How long do I have to return something?",
 "expect": {"contains": ["30 days"], "status": "completed", "tool": "search_knowledge_base"}, "tags": ["kb"]}
```

These `expect` keys are available: `contains`, `contains_any`, `not_contains`, `regex`, `status`, `tool`, `no_tool`, `max_words`, `fields` (exact values on the output), and `rubric` (Claude grades the output in live mode). `input` can be a list of messages for a multi-turn conversation.

## Bugs these evals found while they were being written

- The finance compliance filter let "a guaranteed 40% return" through, because it only matched the exact phrase "guaranteed return". It now uses a pattern.
- The retrieval stemmer didn't reduce short plurals ("dogs" stayed "dogs"), so "Can I have a dog?" missed the pet policy. This affected search in every project.
- Handoffs weren't recorded in the reply's tool list, so dashboards undercounted handoffs.
- Hype words such as "revolutionary" and "game-changing" weren't on the SDR's banned list.
