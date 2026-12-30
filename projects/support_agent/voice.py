"""Phone, SMS and WhatsApp channels for the support agent (Twilio webhooks).

Point a Twilio number at these URLs (``{public_id}`` is the tenant's widget id):

* Voice, simple mode:  ``POST /twilio/{public_id}/voice``  - speech recognition with <Gather>, replies
  read out with <Say>; a handoff transfers the call to ``SUPPORT_HUMAN_PHONE`` with <Dial>.
* Voice, streaming:    ``POST /twilio/{public_id}/voice?mode=relay`` - returns <ConversationRelay>, and
  Twilio streams transcribed speech over the ``/twilio/{public_id}/relay`` websocket (lower latency,
  barge-in, better text-to-speech).
* SMS and WhatsApp:    ``POST /twilio/{public_id}/sms`` - the same agent, replies as <Message>.

Every request must carry a valid ``X-Twilio-Signature`` (HMAC with ``TWILIO_AUTH_TOKEN``). Set
``PUBLIC_BASE_URL`` when running behind a proxy so the signed URL matches. The caller's number
links each call or text to long-term memory, so returning callers don't repeat themselves.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.parse import parse_qsl
from xml.sax.saxutils import escape, quoteattr

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

from agentkit.integrations.messaging import valid_twilio_request
from agentkit.security import Security


def speakable(text: str, limit: int = 600) -> str:
    """Turn a chat reply into something a text-to-speech voice can read."""
    t = re.sub(r"\[[^\]]*§[^\]]*\]", "", text)          # citations
    t = re.sub(r"https?://\S+", "", t)                   # links
    t = re.sub(r"[*_`#>]+", "", t)                       # markdown
    t = re.sub(r"\s*\n+\s*[-•]\s*", ". ", t)              # bullets -> sentences
    t = re.sub(r"\s+", " ", t.replace("&", " and ")).strip()
    if len(t) > limit:
        t = t[:limit].rsplit(". ", 1)[0] + "."
    return t


def twiml(*parts: str) -> Response:
    return Response('<?xml version="1.0" encoding="UTF-8"?><Response>' + "".join(parts) + "</Response>",
                    media_type="application/xml")


def say(text: str, voice: str | None = None) -> str:
    v = voice or os.getenv("TWILIO_VOICE", "Polly.Joanna-Neural")
    return f"<Say voice={quoteattr(v)}>{escape(speakable(text))}</Say>"


def gather(action: str, prompt: str) -> str:
    lang = os.getenv("TWILIO_LANGUAGE", "en-US")
    return (f'<Gather input="speech" action={quoteattr(action)} method="POST" speechTimeout="auto" '
            f'language={quoteattr(lang)}>{say(prompt)}</Gather>')


def router(tenants: Any, sec: Security) -> APIRouter:
    r = APIRouter(prefix="/twilio/{public_id}", tags=["twilio"])

    async def verified(request: Request) -> dict[str, str]:
        params = dict(parse_qsl((await request.body()).decode()))
        token = os.getenv("TWILIO_AUTH_TOKEN")
        if token:
            base = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
            url = base + request.url.path + (f"?{request.url.query}" if request.url.query else "") if base \
                else str(request.url)
            if not valid_twilio_request(url, params, request.headers.get("x-twilio-signature", ""), token):
                raise HTTPException(403, "invalid Twilio signature")
        elif sec.keys.enabled:
            raise HTTPException(503, "TWILIO_AUTH_TOKEN is not set; refusing unsigned webhooks in production")
        ok, _ = sec.limiter.allow(f"twilio:{params.get('From', '?')}")
        if not ok:
            raise HTTPException(429, "rate limit exceeded")
        return params

    def _transfer(bot: Any, reply_text: str) -> list[str]:
        human = os.getenv("SUPPORT_HUMAN_PHONE")
        if human:
            return [say(reply_text + " Connecting you now."), f"<Dial>{escape(human)}</Dial>"]
        return [say(reply_text + " A team member will call you back shortly. Goodbye."), "<Hangup/>"]

    @r.post("/voice")
    async def voice(public_id: str, request: Request, mode: str = "gather"):
        params = await verified(request)
        bot = tenants.public(public_id)
        greeting = (f"Thanks for calling {bot.industry.business}. I'm the virtual assistant. "
                    "How can I help you today?")
        if mode == "relay":
            host = os.getenv("PUBLIC_BASE_URL", str(request.base_url)).rstrip("/")
            ws = re.sub(r"^http", "ws", host) + f"/twilio/{public_id}/relay"
            return twiml(f"<Connect><ConversationRelay url={quoteattr(ws)} welcomeGreeting={quoteattr(greeting)} "
                         f"language={quoteattr(os.getenv('TWILIO_LANGUAGE', 'en-US'))} interruptible=\"true\"/></Connect>")
        _ = params
        return twiml(gather(f"/twilio/{public_id}/voice/turn", greeting),
                     say("Sorry, I didn't catch that."), f"<Redirect method=\"POST\">/twilio/{public_id}/voice</Redirect>")

    @r.post("/voice/turn")
    async def voice_turn(public_id: str, request: Request):
        params = await verified(request)
        bot = tenants.public(public_id)
        speech = params.get("SpeechResult", "").strip()
        action = f"/twilio/{public_id}/voice/turn"
        if not speech:
            return twiml(gather(action, "Sorry, I didn't catch that. Could you say it again?"))
        reply = bot.chat(speech, session_id=f"call:{params.get('CallSid', '')}", contact=params.get("From"))
        if reply.status == "handoff":
            return twiml(*_transfer(bot, reply.text))
        return twiml(gather(action, reply.text), say("Are you still there? Goodbye."), "<Hangup/>")

    @r.post("/sms")
    async def sms(public_id: str, request: Request):
        params = await verified(request)
        bot = tenants.public(public_id)
        sender = params.get("From", "")
        body = params.get("Body", "").strip()
        if body.upper() in {"STOP", "UNSUBSCRIBE", "CANCEL", "END", "QUIT"}:
            return twiml()  # Twilio handles opt-out replies itself; never answer after STOP
        reply = bot.chat(body or "hello", session_id=f"sms:{sender}", contact=sender.removeprefix("whatsapp:"))
        text = re.sub(r"\s*\[[^\]]*§[^\]]*\]", "", reply.text).strip()  # citations are noise in a text
        return twiml(f"<Message>{escape(text[:1500])}</Message>")

    @r.websocket("/relay")
    async def relay(public_id: str, ws: WebSocket):
        """Twilio ConversationRelay: transcribed speech in, text out (Twilio does speech-to-text and back)."""
        bot = tenants.public(public_id)
        await ws.accept()
        call: dict[str, str] = {}
        try:
            while True:
                msg = json.loads(await ws.receive_text())
                kind = msg.get("type")
                if kind == "setup":
                    call = {"sid": msg.get("callSid", ""), "from": msg.get("from", "")}
                elif kind == "prompt" and msg.get("last", True):
                    reply = bot.chat(msg.get("voicePrompt", ""), session_id=f"call:{call.get('sid')}",
                                     contact=call.get("from"))
                    await ws.send_text(json.dumps({"type": "text", "token": speakable(reply.text), "last": True}))
                    if reply.status == "handoff":
                        await ws.send_text(json.dumps({"type": "end", "handoffData": json.dumps(
                            {"reason": "handoff", "ticket": reply.ticket_id, "transfer_to": os.getenv("SUPPORT_HUMAN_PHONE")})}))
                        break
                elif kind == "error":
                    break
        except WebSocketDisconnect:
            pass

    return r
