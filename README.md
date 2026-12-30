# AI Agents Workspace

Eight production-style AI agent projects that cover the agent use cases businesses are buying in 2026. All of
them sit on one shared toolkit, **`agentkit`**, built on Claude, MCP, hybrid RAG, guardrails, human-in-the-loop
and tracing.

Every project runs **end to end offline**. Without an API key each agent uses a deterministic policy with the
same tools, guardrails and workflow, so the demos, the 120 tests and the 79 eval cases need no network. Set `ANTHROPIC_API_KEY`
and the same code runs on **Claude Opus 5.5**, with adaptive thinking, effort control, prompt caching,
server-side refusal fallbacks, structured outputs, eager tool-input streaming and Claude's live web search/fetch.

| # | Project | What it does | Builds on |
|---|---|---|---|
| 01 | [`support_agent`](projects/support_agent) | Support agent for clinics, real estate or e-commerce: answers from company docs with citations, books appointments, looks up orders, hands over to a human | Digital Twin · RAG · guardrails · HITL |
| 02 | [`ai_sdr`](projects/ai_sdr) | Lead gen / AI SDR: scores prospects against an ICP, researches them, writes outreach in 3 styles (a manager agent picks one), checks compliance, sends after human approval, logs to CRM over MCP | SDR · Deep Research · MCP |
| 03 | [`deep_research`](projects/deep_research) | Market research, due diligence and competitor monitoring as PDF, PowerPoint and Markdown | Deep Research · Deep Agents · slides |
| 04 | [`fin_research`](projects/fin_research) | Stock screener, news digests, stock-picker crew, autonomous paper traders over MCP with hard risk limits, portfolio alerts | Stock Picker crew · Autonomous Traders |
| 05 | [`browser_sidekick`](projects/browser_sidekick) | Browser agent for form filling, price comparison, booking and data collection, with an evaluator loop and approvals | Sidekick · Playwright MCP |
| 06 | [`software_team`](projects/software_team) | AI software team: PM → architect → parallel engineers → QA → sandboxed test/debug loop → security scan → review | Engineering Team crew · dynamic orchestrator |
| 07 | [`doc_workflows`](projects/doc_workflows) | Invoices, contracts and offer letters: extract, check, flag, draft, route to human review | Structured outputs · guardrails · RAG |
| 08 | [`mcp_servers`](projects/mcp_servers) | Custom MCP servers for a CRM, an ERP and a read-only SQL warehouse, with audit, RBAC and an ops copilot client | Writing your own MCP server |
| + | [`dashboard`](projects/dashboard) | One operations page for all of them: approval queue, LLM cost by project/agent/model, traces, MCP audit log | Shared ops store |

| Support widget (clinic tenant) | Operations dashboard |
|---|---|
| ![Support widget](docs/media/support-widget.gif) | ![Dashboard](docs/media/dashboard.gif) |
| **Claude browser toolset filling a form** | **Eval suite** |
| ![Browser toolset](docs/media/browser-toolset.gif) | ![Evals](docs/media/evals.gif) |

The GIFs are recorded from the running code by `scripts/make_demo_gifs.py` (offline mode). Write-ups of three
of the projects are in [docs/case-studies](docs/case-studies).

## The shared toolkit: `agentkit/`

| Module | Capability |
|---|---|
| `llm.py` | `ClaudeLLM` (streaming, adaptive thinking, `effort`, cached system prompt, `fallbacks: "default"` refusal fallbacks, `messages.parse` structured outputs, cost tracking) and `MockLLM` (policy-driven offline backend) behind one interface |
| `agent.py` | Tool-use loop: parallel tool calls, server tools, `pause_turn`, input/output guardrails, approval gates, human handoff, turn limits |
| `tools.py` | `@tool` turns typed Python functions into JSON-schema tools; inputs are validated before they run |
| `rag.py` | Heading-aware chunking, contextual chunk headers (Anthropic-style *contextual retrieval*), hybrid BM25 + dense retrieval with reciprocal-rank fusion, query expansion, LLM reranking, citations |
| `guardrails.py` | Prompt-injection, PII (Luhn-checked cards, SSN, IBAN…), topic policy, groundedness, banned phrases, LLM-judge |
| `hitl.py` | Approvers (auto, policy, console, queued) and a durable SQLite approval/handoff queue |
| `crew.py` | Role-based crews, planner → parallel workers → synthesiser orchestration, worker/evaluator loops |
| `mcp_bridge.py` | Use any MCP server's tools in-process or over stdio (e.g. `@playwright/mcp`) |
| `reports.py` | Report model → Markdown, PDF (reportlab), PowerPoint (python-pptx) |
| `tracing.py` · `ops.py` | Spans for every LLM call, tool call, guardrail decision and approval (tokens, cost, latency), written to a shared ops database and optionally exported over OpenTelemetry |
| `evals.py` | Eval cases from JSONL (`contains`, `used_tool`, `status_is`, `regex`, LLM judge...), suite runner, baseline comparison, Markdown report |
| `security.py` | API keys mapped to tenant and role (hashed, constant-time compare), token-bucket rate limits, FastAPI dependencies |
| `vectorstore.py` | Postgres + pgvector index (HNSW + full-text, hybrid RRF search, per-tenant namespaces), Voyage embeddings |
| `memory.py` | Long-term memory per customer: facts extracted from conversations, deduplicated, recalled by relevance and recency |
| `scheduler.py` | Cron-style scheduled runs (research reports, portfolio summaries, SDR batches, document inbox, evals) with delivery to Slack or email and no double runs |
| `integrations/` | Email (SMTP, SendGrid, Gmail), calendar, CRM (HubSpot), Slack, Twilio, IMAP inbox, market data, each with an offline backend |

## 2026 patterns applied in these projects

- **Vertical agents over horizontal tools.** Industry profiles (project 01), domain rules engines (07) and
  vertical MCP servers (08).
- **Outcome-oriented agents that take actions.** They book, send, trade, file POs and submit forms, not just
  chat.
- **Human in the loop by design.** Approval thresholds, review queues, handoff with full context, sensitive-click
  approval.
- **Trust and compliance.** Groundedness checks, citations, PII redaction, opt-out handling, risk limits,
  disclaimers, AST security scans of generated code.
- **MCP as the integration layer.** Company systems are exposed once and usable from any agent or from Claude
  Desktop/Code.
- **Observability and evals.** Every step is traced with cost; eval suites gate CI against a saved baseline.
- **Multimodal input.** Scanned documents go through Claude vision (07); the browser agent reads pages as
  structured snapshots (05).
- **Voice and messaging.** The support agent answers phone calls (Twilio Gather or streamed ConversationRelay),
  SMS and WhatsApp, and forwards the call to a person on request.
- **Agents that remember.** Returning customers are recognised per tenant without mixing businesses.
- **Claude's built-in browser toolset.** The sidekick can run on `browser_toolset_20260801`, with the
  executor enforcing allowlists, approvals and a secrets vault on every call.

## Quick start

```bash
pip install -e ".[dev,browser]"
python -m pytest                                  # full test suite (offline)

python -m support_agent --industry clinic --demo
python -m ai_sdr --auto-approve
python -m deep_research "AI customer support agents" --mode market
python -m fin_research trade
python -m browser_sidekick --demo                 # needs Chromium (playwright install chromium)
python -m software_team "Build a trading account management system"
python -m doc_workflows
python -m mcp_servers.ops_agent --yes "Which products need reordering? Raise purchase orders for them."
```

Copy `.env.example` to `.env` (or export the variables). `AGENTKIT_LLM=mock` forces offline mode;
`AGENTKIT_MODEL` / `AGENTKIT_EFFORT` tune the Claude backend. For live mode, sign in with
`ant auth login` or set `ANTHROPIC_API_KEY` (ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).

## Evals

```bash
python -m agent_evals                                  # all 8 suites, offline
python -m agent_evals --suite support --baseline agent_evals/baseline_mock.json --fail-on-regression
python -m agent_evals --suite browser --min-pass 0.9   # live mode when a key is available, with an LLM judge
```

79 cases across support, SDR, research, finance, browser, software, documents and MCP ops. The test suite runs
the offline evals and fails if any suite drops below the saved baseline. See [agent_evals](agent_evals).

## Running it as a service

```bash
docker compose up --build        # Postgres + pgvector, Jaeger, support, documents, dashboard, scheduler
```

| Service | Port | What |
|---|---|---|
| support | 8000 | Multi-tenant support API and widgets (`/w/pk_brightside`), Twilio voice/SMS webhooks |
| documents | 8200 | Document upload and review API |
| dashboard | 8100 | Operations dashboard |
| jaeger | 16686 | Traces over OpenTelemetry |
| scheduler | - | Runs `deploy/schedules.toml` |

Tenants live in `deploy/tenants.json`. Set `AGENTKIT_API_KEYS="key:tenant:role,..."` to require keys; without
it the APIs run in open local-dev mode with per-IP rate limits. `render.yaml` deploys the same services to
Render. Browser agents use `Dockerfile.browser` (Playwright base image).

Other entry points:

```bash
uvicorn dashboard.app:app --port 8100            # dashboard against the local ops database
python -m agentkit.scheduler --list               # scheduled jobs and their next run
python -m agentkit.scheduler --once competitor-report
python -m browser_sidekick.claude_browser "Compare the Volt 65W charger" --demo   # needs a key
python scripts/make_demo_gifs.py                  # re-record docs/media
```

Sample data (companies, market prices, research corpus, documents) is **synthetic and for demonstration only**.
