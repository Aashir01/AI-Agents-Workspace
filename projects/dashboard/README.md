# Operations dashboard

One page for running all the agents: what is waiting for a person, what the models cost, what each run did,
and what was done through the MCP servers.

![Dashboard](../../docs/media/dashboard.gif)

| Tab | Shows |
|---|---|
| Approvals | The shared queue: SDR emails, document reviews, support handoffs, trades. Emails show To, Subject and body. Approve or reject with a note (admin key) |
| Costs | LLM cost, calls or tokens grouped by project, agent, model or day, as a chart and a table. Offline runs cost $0, so the chart switches to call counts |
| Traces | Recent runs and every span inside one: LLM calls, tool calls, guardrail decisions, approvals |
| Audit log | Read-only view of the CRM, ERP and warehouse MCP servers' audit tables |

Every project writes to the same ops database, tagged with its project name, once `AGENTKIT_OPS_DB` is set.
Without it, queues and traces stay in memory and the dashboard has nothing to show. Point the agents and the
dashboard at the same file (Docker Compose does this for you).

## Run

```bash
export AGENTKIT_OPS_DB=$PWD/ops.sqlite3
python -m ai_sdr --limit 3 --queue        # queues emails for approval
uvicorn dashboard.app:app --port 8100      # http://localhost:8100
```

| Variable | Default | |
|---|---|---|
| `AGENTKIT_OPS_DB` | `ops.sqlite3` (dashboard); unset means in-memory for the agents | Queue and spans |
| `MCP_DATA_DIR` | `~/.ai-agents-workspace` | Where the MCP servers keep their SQLite files |
| `AGENTKIT_API_KEYS` | empty (open) | `key:tenant:role`; approving needs `admin` |

API: `GET /api/overview` · `GET /api/queue` · `POST /api/queue/{id}` · `GET /api/costs?group=agent&days=30` ·
`GET /api/traces` · `GET /api/traces/{id}` · `GET /api/audit` · `GET /healthz`
