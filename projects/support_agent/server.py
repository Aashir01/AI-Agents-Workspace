"""FastAPI service: multi-tenant chat API, embeddable web widget, staff handoff console,
and phone/SMS/WhatsApp channels (see ``voice.py``).

    uvicorn support_agent.server:app                     # one business, industry from SUPPORT_INDUSTRY

Multi-tenant: set ``SUPPORT_TENANTS`` to a JSON file (or inline JSON)::

    {"brightside": {"industry": "clinic", "public_id": "pk_brightside", "docs": "/data/brightside"},
     "keystone":   {"industry": "real_estate", "public_id": "pk_keystone"}}

and ``AGENTKIT_API_KEYS="sk_...:brightside:admin,sk_...:keystone"``. Each tenant gets its own
knowledge base (own pgvector namespace), appointment book, sessions and queue entries.

Route groups
* ``/w/{public_id}`` + ``/w/{public_id}/chat`` - public widget, no secret, rate limited per IP.
* ``/chat`` - server-to-server chat with an API key (open in dev mode when no keys are set).
* ``/handoffs``, ``/appointments``, ``/metrics`` - staff routes, API key, scoped to the key's tenant.
* ``/twilio/{public_id}/...`` - voice, SMS and WhatsApp webhooks (Twilio-signed).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agentkit.security import Principal, Security

from .agent import SupportAgent


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(None, max_length=64)


class ServerChatIn(ChatIn):
    contact: str | None = Field(None, max_length=200, description="verified phone/email: links long-term memory")


class HumanReply(BaseModel):
    text: str
    agent_name: str = "Support team"


@dataclass
class Tenant:
    id: str
    industry: str
    public_id: str
    docs: str | None = None
    db: str = ":memory:"


def load_tenants(industry: str | None = None) -> dict[str, Tenant]:
    spec = os.getenv("SUPPORT_TENANTS", "")
    if spec:
        raw = json.loads(spec if spec.lstrip().startswith("{") else Path(spec).read_text())
        return {tid: Tenant(tid, t["industry"], t.get("public_id", tid), t.get("docs"), t.get("db", ":memory:"))
                for tid, t in raw.items()}
    ind = industry or os.getenv("SUPPORT_INDUSTRY", "clinic")
    return {"default": Tenant("default", ind, os.getenv("SUPPORT_PUBLIC_ID", "demo"),
                              db=os.getenv("SUPPORT_DB", ":memory:"))}


class Tenants:
    """Lazily builds one SupportAgent per tenant."""

    def __init__(self, tenants: dict[str, Tenant]) -> None:
        self.config = tenants
        self.by_public = {t.public_id: t.id for t in tenants.values()}
        self.bots: dict[str, SupportAgent] = {}

    def bot(self, tenant_id: str) -> SupportAgent:
        if tenant_id not in self.config:
            raise HTTPException(404, "unknown tenant")
        if tenant_id not in self.bots:
            t = self.config[tenant_id]
            from agentkit.memory import MemoryStore

            memory = MemoryStore(os.getenv("SUPPORT_MEMORY_DB", ":memory:"), namespace=t.id)
            self.bots[tenant_id] = SupportAgent(t.industry, db_path=t.db, docs=t.docs, tenant=t.id, memory=memory)
        return self.bots[tenant_id]

    def public(self, public_id: str) -> SupportAgent:
        if public_id not in self.by_public:
            raise HTTPException(404, "unknown widget id")
        return self.bot(self.by_public[public_id])


def create_app(industry: str | None = None, tenants: dict[str, Tenant] | None = None,
               security: Security | None = None) -> FastAPI:
    reg = Tenants(tenants or load_tenants(industry))
    sec = security or Security()
    first = next(iter(reg.config.values()))
    app = FastAPI(title="AI support agent")
    app.state.tenants = reg

    def bot_for(p: Principal) -> SupportAgent:
        # Dev mode (no keys configured): requests act as the first configured tenant.
        return reg.bot(first.id if p.tenant == "default" and "default" not in reg.config else p.tenant)

    # ------------------------------------------------------------- public widget
    @app.get("/w/{public_id}", response_class=HTMLResponse)
    def widget_for(public_id: str):
        bot = reg.public(public_id)
        return WIDGET.replace("{{BUSINESS}}", bot.industry.business).replace("{{CHAT_URL}}", f"/w/{public_id}/chat")

    @app.post("/w/{public_id}/chat")
    def public_chat(public_id: str, body: ChatIn, _ip: str = Depends(sec.public)):
        return reg.public(public_id).chat(body.message, body.session_id).__dict__

    @app.get("/", response_class=HTMLResponse)
    def widget():
        return widget_for(first.public_id)

    # -------------------------------------------------------- authenticated API
    @app.post("/chat")
    def chat(body: ServerChatIn, p: Principal = Depends(sec.principal)):
        # Only authenticated callers may link memory: the public widget can't prove who someone is.
        return bot_for(p).chat(body.message, body.session_id, contact=body.contact).__dict__

    @app.get("/handoffs")
    def handoffs(status: str = "pending", p: Principal = Depends(sec.principal)):
        bot = bot_for(p)
        return [i.__dict__ for i in bot.queue.list(status=status, kind="handoff")
                if i.payload.get("tenant", "default") == bot.tenant]

    def _ticket(bot: SupportAgent, ticket_id: int):
        item = bot.queue.get(ticket_id)
        if not item or item.payload.get("tenant", "default") != bot.tenant:
            raise HTTPException(404, "ticket not found")  # other tenants' tickets are invisible
        return item

    @app.post("/handoffs/{ticket_id}/reply")
    def human_reply(ticket_id: int, body: HumanReply, p: Principal = Depends(sec.principal)):
        bot = bot_for(p)
        item = _ticket(bot, ticket_id)
        sid = item.payload.get("session")
        if sid in bot.sessions:
            bot.sessions[sid].history.append({"role": "assistant", "content": f"[{body.agent_name}] {body.text}"})
        return {"ok": True}

    @app.post("/handoffs/{ticket_id}/resolve")
    def resolve(ticket_id: int, return_to_ai: bool = True, p: Principal = Depends(sec.principal)):
        bot = bot_for(p)
        item = _ticket(bot, ticket_id)
        bot.queue.resolve(ticket_id, "resolved")
        sid = item.payload.get("session")
        if return_to_ai and sid in bot.sessions:
            bot.sessions[sid].handed_off = False
        return {"ok": True}

    @app.get("/appointments")
    def appointments(p: Principal = Depends(sec.principal)):
        return bot_for(p).book.all()

    @app.get("/metrics")
    def metrics(p: Principal = Depends(sec.principal)):
        return bot_for(p).tracer.summary()

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {"ok": True, "tenants": len(reg.config)}

    from .voice import router as voice_router

    app.include_router(voice_router(reg, sec))
    return app


WIDGET = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{BUSINESS}} assistant</title><style>
body{font-family:system-ui,sans-serif;max-width:640px;margin:2rem auto;padding:0 16px;background:#f6f7f9;color:#1b1f24}
#log{background:#fff;border-radius:12px;padding:16px;min-height:360px;box-shadow:0 1px 3px #0002}
.m{margin:.5rem 0;padding:.6rem .8rem;border-radius:10px;max-width:85%;white-space:pre-wrap}
.u{background:#2457d6;color:#fff;margin-left:auto}.a{background:#eef1f5}.h{background:#fff4d6}
form{display:flex;gap:8px;margin-top:12px}input{flex:1;padding:.7rem;border-radius:8px;border:1px solid #ccd}
button{padding:.7rem 1rem;border:0;border-radius:8px;background:#2457d6;color:#fff}small{color:#667}
</style></head><body><h2>{{BUSINESS}}</h2><div id="log"></div>
<form id="f"><input id="q" placeholder="Ask about services, prices, hours or book an appointment" autocomplete="off"><button>Send</button></form>
<small>AI assistant - answers come from our documents; a human can take over at any time.</small>
<script>
let sid=null;const log=document.getElementById('log');
function add(t,c){const d=document.createElement('div');d.className='m '+c;d.textContent=t;log.appendChild(d);log.scrollTop=1e9}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const q=document.getElementById('q');const t=q.value.trim();if(!t)return;q.value='';add(t,'u');
const r=await fetch('{{CHAT_URL}}',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t,session_id:sid})});
if(!r.ok){add(r.status===429?'Too many messages - please wait a moment.':'Sorry, something went wrong.','h');return}
const j=await r.json();sid=j.session_id;add(j.text+(j.sources.length?'\\n\\nSources: '+j.sources.join(', '):''),j.status==='handoff'?'h':'a')}
</script></body></html>"""

app = create_app()
