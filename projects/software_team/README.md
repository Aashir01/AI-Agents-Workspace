# 06 · AI Software Team / Code Generator

Give it requirements; a team of agents specs, designs, implements, tests, debugs, security-scans and reviews a
small Python app or internal tool.

**Builds on:** Engineering Team crew (wk 3) · the orchestrator that creates agents dynamically (wk 5)

## The team

| Role | Output |
|---|---|
| Product manager | `Spec` – user stories + acceptance criteria (structured output) |
| Architect | `Design` – modules, interfaces, test plan (structured output) |
| **Orchestrator** | spawns one engineer agent **per module, in parallel** (team size follows the design) |
| Engineers | code via sandboxed `write_file` (cannot touch tests) |
| QA engineer | pytest suite from the acceptance criteria |
| Test runner | `pytest` in a subprocess: timeout, scrubbed environment, workspace-confined |
| Debugger | reads failures → fixes code → re-runs, until green or the iteration budget runs out |
| Security scan | AST guardrail: no `subprocess`/`socket`/`eval`/`exec`/`os.system`/file deletion in generated code |
| Reviewer | `Review` – approve / request changes |

Output: the generated package, its tests, a README and `build_report.json` (spec, design, steps, results).

## Run

```bash
python -m software_team "Build a trading account management system: deposits, withdrawals, buy/sell shares, P&L"
python -m software_team "A todo list library with priorities and due dates" --out output/todo_app
```

With `ANTHROPIC_API_KEY`, Claude builds whatever you describe. Offline, the policy builds two reference apps
(trading accounts, task tracker) whose first draft contains a real bug, so you can watch QA catch it and the
debugger fix it.
