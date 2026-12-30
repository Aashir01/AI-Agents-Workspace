"""Multi-tenant API security, Twilio voice/SMS/WhatsApp channels and long-term memory."""
from __future__ import annotations

import json
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from agentkit.integrations.messaging import twilio_signature
from agentkit.security import KeyStore, RateLimiter, Security
from support_agent.server import Tenant, create_app
from support_agent.voice import speakable

TENANTS = {"brightside": Tenant("brightside", "clinic", "pk_bright"),
           "keystone": Tenant("keystone", "real_estate", "pk_key")}


@pytest.fixture
def app():
    sec = Security(KeyStore("sk_b:brightside:admin,sk_k:keystone"), RateLimiter(1000))
    return create_app(tenants=TENANTS, security=sec)


def test_api_keys_scope_each_tenant(app):
    c = TestClient(app)
    assert c.post("/chat", json={"message": "hi"}).status_code == 401
    assert c.post("/chat", json={"message": "hi"}, headers={"Authorization": "Bearer nope"}).status_code == 401
    b = c.post("/chat", json={"message": "How much is a flu shot?"}, headers={"X-API-Key": "sk_b"}).json()
    k = c.post("/chat", json={"message": "What does a rental application cost?"},
               headers={"Authorization": "Bearer sk_k"}).json()
    assert "$35" in b["text"] and "$45" in k["text"]
    h = c.post("/chat", json={"message": "I want to talk to a person"}, headers={"X-API-Key": "sk_b"}).json()
    assert h["status"] == "handoff"
    assert len(c.get("/handoffs", headers={"X-API-Key": "sk_b"}).json()) == 1
    assert c.get("/handoffs", headers={"X-API-Key": "sk_k"}).json() == []  # keystone can't see it
    assert c.post(f"/handoffs/{h['ticket_id']}/resolve", headers={"X-API-Key": "sk_k"}).status_code == 404


def test_public_widget_and_rate_limit():
    sec = Security(KeyStore("sk_b:brightside"), RateLimiter(3))
    c = TestClient(create_app(tenants=TENANTS, security=sec))
    assert "Brightside" in c.get("/w/pk_bright").text and "/w/pk_bright/chat" in c.get("/w/pk_bright").text
    assert c.get("/w/unknown").status_code == 404
    codes = [c.post("/w/pk_key/chat", json={"message": "Are dogs allowed at 77 Elm Court?"}).status_code
             for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[-1] == 429


def test_admin_role_and_keys_are_hashed():
    ks = KeyStore("sk_admin:t:admin,sk_member:t")
    assert ks.lookup("sk_admin").role == "admin" and ks.lookup("sk_member").role == "member"
    assert ks.lookup("sk_other") is None and "sk_admin" not in repr(ks._keys)


def _signed(c, path, params, token="tok"):
    url = "http://testserver" + path
    return c.post(path, content=urlencode(params), headers={
        "Content-Type": "application/x-www-form-urlencoded", "X-Twilio-Signature": twilio_signature(url, params, token)})


def test_voice_call_answers_then_transfers(app, monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    monkeypatch.setenv("SUPPORT_HUMAN_PHONE", "+15550001111")
    c = TestClient(app)
    assert c.post("/twilio/pk_bright/voice", content="From=%2B1555", headers={
        "Content-Type": "application/x-www-form-urlencoded", "X-Twilio-Signature": "forged"}).status_code == 403
    r = _signed(c, "/twilio/pk_bright/voice", {"From": "+15551234567", "CallSid": "CA1"})
    assert "<Gather" in r.text and "Brightside" in r.text
    r = _signed(c, "/twilio/pk_bright/voice/turn", {"From": "+15551234567", "CallSid": "CA1",
                                                     "SpeechResult": "How much is a flu shot"})
    assert "$35" in r.text and "§" not in r.text and "<Gather" in r.text  # citation stripped for speech
    r = _signed(c, "/twilio/pk_bright/voice/turn", {"From": "+15551234567", "CallSid": "CA1",
                                                     "SpeechResult": "Can I speak to a real person"})
    assert "<Dial>+15550001111</Dial>" in r.text


def test_unsigned_webhooks_refused_in_production(app, monkeypatch):
    monkeypatch.delenv("TWILIO_AUTH_TOKEN", raising=False)
    c = TestClient(app)
    assert c.post("/twilio/pk_bright/sms", content="Body=hi").status_code == 503


def test_sms_whatsapp_and_memory_across_channels(app, monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    c = TestClient(app)
    r = _signed(c, "/twilio/pk_bright/sms", {"From": "whatsapp:+15559990000",
                                              "Body": "Hi, my name is Amina Yusuf. What are your Saturday hours?"})
    assert "<Message>" in r.text and "9" in r.text and "§" not in r.text
    assert _signed(c, "/twilio/pk_bright/sms", {"From": "+15559990000", "Body": "STOP"}).text.endswith("<Response></Response>")
    bot = app.state.tenants.bot("brightside")
    assert "Name: Amina Yusuf" in bot.memory.context("+15559990000")
    # A later phone call from the same number starts with what we already know.
    _signed(c, "/twilio/pk_bright/voice/turn", {"From": "+15559990000", "CallSid": "CA9", "SpeechResult": "hello"})
    assert "Amina Yusuf" in bot.sessions["call:CA9"].history[0]["content"]
    assert app.state.tenants.bot("keystone").memory.context("+15559990000") == ""  # tenant isolation


def test_conversation_relay_websocket(app, monkeypatch):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "tok")
    c = TestClient(app)
    r = _signed(c, "/twilio/pk_bright/voice?mode=relay", {"From": "+1555", "CallSid": "CA2"})
    assert "<ConversationRelay" in r.text and "ws://testserver/twilio/pk_bright/relay" in r.text
    with c.websocket_connect("/twilio/pk_bright/relay") as ws:
        ws.send_text(json.dumps({"type": "setup", "callSid": "CA2", "from": "+15557778888"}))
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "how much is a flu shot", "last": True}))
        out = json.loads(ws.receive_text())
        assert out["type"] == "text" and out["last"] and "$35" in out["token"]
        ws.send_text(json.dumps({"type": "prompt", "voicePrompt": "let me talk to a human", "last": True}))
        json.loads(ws.receive_text())
        end = json.loads(ws.receive_text())
        assert end["type"] == "end" and json.loads(end["handoffData"])["reason"] == "handoff"


def test_speakable_cleans_markdown_and_citations():
    assert speakable("**Hours:** 9am-1pm [Policies § Opening hours]\n- Parking & entry free") == \
        "Hours: 9am-1pm. Parking and entry free"


def test_memory_supersedes_and_forgets():
    from agentkit.memory import MemoryStore

    m = MemoryStore()
    m.observe("a@x.com", "my email is a@x.com")
    m.observe("a@x.com", "please use b@y.com instead, my email is b@y.com")
    vals = [x.value for x in m.all("a@x.com")]
    assert vals == ["Email: b@y.com"] and len(m.all("a@x.com", include_superseded=True)) == 2
    assert m.forget("A@X.com") == 2 and m.all("a@x.com") == []
