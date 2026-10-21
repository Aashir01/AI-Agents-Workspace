"""FastAPI service: chat endpoint, embeddable web widget, and a human-agent handoff console.

    uvicorn support_agent.server:app --reload           # industry from SUPPORT_INDUSTRY (default clinic)
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .agent import SupportAgent


class ChatIn(BaseModel):
    message: str
    session_id: str | None = None


class HumanReply(BaseModel):
    text: str
    agent_name: str = "Support team"


def create_app(industry: str | None = None) -> FastAPI:
    bot = SupportAgent(industry or os.getenv("SUPPORT_INDUSTRY", "clinic"))
    app = FastAPI(title=f"{bot.industry.business} - AI support")
    app.state.bot = bot

    @app.post("/chat")
    def chat(body: ChatIn):
        r = bot.chat(body.message, body.session_id)
        return r.__dict__

    @app.get("/handoffs")
    def handoffs(status: str = "pending"):
        return [i.__dict__ for i in bot.queue.list(status=status, kind="handoff")]

    @app.post("/handoffs/{ticket_id}/reply")
    def human_reply(ticket_id: int, body: HumanReply):
        item = bot.queue.get(ticket_id)
        if not item:
            raise HTTPException(404, "ticket not found")
        sid = item.payload.get("session")
        if sid in bot.sessions:
            bot.sessions[sid].history.append({"role": "assistant", "content": f"[{body.agent_name}] {body.text}"})
        return {"ok": True}

    @app.post("/handoffs/{ticket_id}/resolve")
    def resolve(ticket_id: int, return_to_ai: bool = True):
        item = bot.queue.get(ticket_id)
        if not item:
            raise HTTPException(404, "ticket not found")
        bot.queue.resolve(ticket_id, "resolved")
        sid = item.payload.get("session")
        if return_to_ai and sid in bot.sessions:
            bot.sessions[sid].handed_off = False
        return {"ok": True}

    @app.get("/appointments")
    def appointments():
        return bot.book.all()

    @app.get("/metrics")
    def metrics():
        return bot.tracer.summary()

    @app.get("/", response_class=HTMLResponse)
    def widget():
        return WIDGET.replace("{{BUSINESS}}", bot.industry.business)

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
const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t,session_id:sid})});
const j=await r.json();sid=j.session_id;add(j.text+(j.sources.length?'\\n\\nSources: '+j.sources.join(', '):''),j.status==='handoff'?'h':'a')}
</script></body></html>"""

app = create_app()
