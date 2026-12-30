"""Connectors are tested against mock HTTP transports that check the real API request shapes."""
from __future__ import annotations

import email
import json
from datetime import date, datetime, timedelta

import httpx
import pytest

from agentkit.integrations import EmailMessage, FileOutbox, GmailSender, SendGridSender, SlackNotifier
from agentkit.integrations._http import IntegrationError
from agentkit.integrations.calendar import GoogleCalendar, MemoryCalendar
from agentkit.integrations.crm import HubSpotSync
from agentkit.integrations.inbox import FolderInbox, IMAPInbox
from agentkit.integrations.market_data import AlphaVantageMarket
from agentkit.integrations.messaging import TwilioMessenger, twilio_signature, valid_twilio_request


def mock_client(handler):
    seen: list[httpx.Request] = []

    def wrapped(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return handler(req)

    return httpx.Client(transport=httpx.MockTransport(wrapped)), seen


# ------------------------------------------------------------------ email
def test_file_outbox_writes_eml_with_unsubscribe(tmp_path):
    mid = FileOutbox(tmp_path).send(EmailMessage("a@b.com", "Hi", "Body", sender="me@co.com",
                                                 unsubscribe="https://co.com/u/1"))
    files = list(tmp_path.glob("*.eml"))
    msg = email.message_from_bytes(files[0].read_bytes())
    assert msg["To"] == "a@b.com" and msg["List-Unsubscribe"] == "<https://co.com/u/1>"
    assert msg["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click" and mid


def test_sendgrid_request_shape():
    c, seen = mock_client(lambda r: httpx.Response(202, headers={"X-Message-Id": "sg-1"}))
    mid = SendGridSender("SG.key", "me@co.com", c).send(EmailMessage("a@b.com", "Hi", "Body", unsubscribe="mailto:u@co.com"))
    body = json.loads(seen[0].content)
    assert mid == "sg-1" and seen[0].headers["Authorization"] == "Bearer SG.key"
    assert body["personalizations"][0]["to"][0]["email"] == "a@b.com"
    assert body["headers"]["List-Unsubscribe"] == "<mailto:u@co.com>"


def test_gmail_sends_raw_mime_and_raises_on_error():
    c, seen = mock_client(lambda r: httpx.Response(200, json={"id": "g1"}))
    assert GmailSender("tok", "me@co.com", c).send(EmailMessage("a@b.com", "Hi", "Body")) == "g1"
    assert "raw" in json.loads(seen[0].content)
    bad, _ = mock_client(lambda r: httpx.Response(401, text="invalid credentials"))
    with pytest.raises(IntegrationError, match="401"):
        GmailSender("tok", "me@co.com", bad).send(EmailMessage("a@b.com", "Hi", "Body"))


# ------------------------------------------------------------------ calendar
def test_google_calendar_freebusy_and_events():
    def handler(req):
        if req.url.path.endswith("/freeBusy"):
            return httpx.Response(200, json={"calendars": {"clinic@x": {"busy": [
                {"start": "2030-01-07T10:00:00Z", "end": "2030-01-07T11:00:00Z"}]}}})
        if req.method == "POST":
            return httpx.Response(200, json={"id": "evt123"})
        return httpx.Response(204)

    c, seen = mock_client(handler)
    cal = GoogleCalendar("clinic@x", "tok", tz="UTC", http=c)
    busy = cal.busy(datetime(2030, 1, 7), datetime(2030, 1, 8))
    assert busy == [(datetime(2030, 1, 7, 10), datetime(2030, 1, 7, 11))]
    eid = cal.create_event("Consult", datetime(2030, 1, 7, 9), datetime(2030, 1, 7, 9, 30), attendee="p@x.com")
    cal.cancel_event(eid)
    assert eid == "evt123" and seen[1].url.params["sendUpdates"] == "all"
    assert json.loads(seen[1].content)["attendees"] == [{"email": "p@x.com"}]
    assert seen[2].method == "DELETE"


def test_appointment_book_respects_and_mirrors_external_calendar():
    from support_agent.booking import AppointmentBook
    from support_agent.industries import INDUSTRIES

    cal = MemoryCalendar()
    ind = INDUSTRIES["clinic"]
    day = date.today() + timedelta(days=1)
    while not ind.hours.get(day.weekday()):
        day += timedelta(days=1)
    open_h = ind.hours[day.weekday()][0]
    cal.blocked.append((datetime.combine(day, datetime.min.time()).replace(hour=open_h),
                        datetime.combine(day, datetime.min.time()).replace(hour=open_h + 1)))
    book = AppointmentBook(ind, calendar=cal)
    svc = ind.services[0].name
    slots = book.available_slots(svc, day, limit=50)
    assert not any(s.endswith(f"{open_h:02d}:00") for s in slots)  # blocked hour is not offered
    b = book.book(svc, slots[0], "Ana Lima", "ana@example.com")
    assert len(cal.events) == 1 and book.all()[0]["event_id"]
    book.cancel(b["reference"])
    assert cal.events == {}


# ------------------------------------------------------------------ CRM
def test_hubspot_upsert_log_and_stage():
    state = {"created": False}

    def handler(req):
        p = req.url.path
        if p.endswith("/contacts/search"):
            return httpx.Response(200, json={"results": [{"id": "77"}] if state["created"] else []})
        if p.endswith("/objects/contacts") and req.method == "POST":
            state["created"] = True
            return httpx.Response(201, json={"id": "77"})
        if p.endswith("/objects/emails"):
            return httpx.Response(201, json={"id": "e1"})
        return httpx.Response(200, json={})

    c, seen = mock_client(handler)
    hs = HubSpotSync("pat", c)
    assert hs.upsert_lead(email="jo@acme.io", name="Jo Park", company="Acme", title="COO") == "77"
    assert hs.log_email(email="jo@acme.io", subject="Hi", body="...") == "e1"
    hs.set_stage(email="jo@acme.io", stage="contacted")
    email_req = next(r for r in seen if r.url.path.endswith("/objects/emails"))
    assoc = json.loads(email_req.content)["associations"][0]
    assert assoc["to"]["id"] == "77" and assoc["types"][0]["associationTypeId"] == 198
    assert json.loads(seen[-1].content)["properties"]["hs_lead_status"] == "ATTEMPTED_TO_CONTACT"


def test_sdr_mirrors_into_crm_sync_and_sends_via_sender(tmp_path):
    from ai_sdr.pipeline import Outbox, SDRPipeline

    class Recorder:
        def __init__(self):
            self.events = []

        def upsert_lead(self, **kw):
            self.events.append(("lead", kw["email"]))

        def log_email(self, **kw):
            self.events.append(("email", kw["email"]))

        def set_stage(self, **kw):
            self.events.append(("stage", kw["stage"]))

    rec = Recorder()
    p = SDRPipeline(crm_sync=rec, outbox=Outbox(sender=FileOutbox(tmp_path)))
    results = p.run(limit=2)
    sent = [r for r in results if r.status == "sent"]
    assert sent and len(list(tmp_path.glob("*.eml"))) == len(sent)
    assert ("stage", "contacted") in rec.events and any(e[0] == "lead" for e in rec.events)


def test_sdr_sends_only_after_dashboard_approval(tmp_path):
    from agentkit import ApprovalQueue, QueueApprover
    from ai_sdr.pipeline import SDRPipeline

    q = ApprovalQueue(tmp_path / "ops.sqlite3", "ai_sdr")
    p = SDRPipeline(approver=QueueApprover(q))
    results = p.run(limit=1)
    assert results[0].status == "pending_approval" and p.outbox.sent() == []
    item = q.list()[0]
    q.resolve(item.id, "approved", reviewer="sam")
    assert p.send_approved(q)[0]["queue_id"] == item.id
    assert len(p.outbox.sent()) == 1 and p.send_approved(q) == []  # not sent twice


# ------------------------------------------------------------------ messaging
def test_twilio_send_and_signature():
    c, seen = mock_client(lambda r: httpx.Response(201, json={"sid": "SM1"}))
    tw = TwilioMessenger("AC1", "secret", "+15550001111", c)
    assert tw.send("whatsapp:+15552223333", "hello") == "SM1"
    form = dict(x.split("=") for x in seen[0].content.decode().split("&"))
    assert form["From"].startswith("whatsapp%3A")
    sig = twilio_signature("https://x.io/sms", {"Body": "hi", "From": "+1555"}, "secret")
    assert valid_twilio_request("https://x.io/sms", {"From": "+1555", "Body": "hi"}, sig, "secret")
    assert not valid_twilio_request("https://x.io/sms", {"Body": "tampered", "From": "+1555"}, sig, "secret")


def test_slack_blocks():
    c, seen = mock_client(lambda r: httpx.Response(200, text="ok"))
    SlackNotifier("https://hooks.slack.com/x", c).notify("NOVA drawdown", "-12% below cost", fields={"severity": "high"})
    body = json.loads(seen[0].content)
    assert body["blocks"][0]["text"]["text"] == "NOVA drawdown" and body["blocks"][2]["fields"]


# ------------------------------------------------------------------ inbox
def test_folder_inbox_returns_each_file_once(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    (tmp_path / "skip.exe").write_bytes(b"x")
    inbox = FolderInbox(tmp_path)
    assert [p.name for p in inbox.fetch()] == ["a.pdf"] and inbox.fetch() == []


def test_imap_inbox_saves_attachments(tmp_path):
    from email.message import EmailMessage as Mime

    m = Mime()
    m["Subject"] = "Invoice"
    m.set_content("see attached")
    m.add_attachment(b"Invoice #9", maintype="text", subtype="plain", filename="inv 9.txt")

    class FakeIMAP:
        def __init__(self, host, port):
            self.flags = []

        def login(self, u, p):
            pass

        def select(self, f):
            pass

        def search(self, *_):
            return "OK", [b"1"]

        def fetch(self, num, _):
            return "OK", [(b"1", bytes(m))]

        def store(self, num, op, flag):
            self.flags.append(flag)

        def logout(self):
            pass

    paths = IMAPInbox("imap.x", "u", "p", tmp_path, connect=FakeIMAP).fetch()
    assert paths[0].name == "mail1-inv_9.txt" and paths[0].read_text() == "Invoice #9"


# ------------------------------------------------------------------ market data
def test_alphavantage_history_news_and_rate_limit():
    def handler(req):
        fn = req.url.params["function"]
        if fn == "TIME_SERIES_DAILY":
            return httpx.Response(200, json={"Time Series (Daily)": {
                "2030-01-02": {"4. close": "11"}, "2030-01-01": {"4. close": "10"}}})
        if fn == "NEWS_SENTIMENT":
            return httpx.Response(200, json={"feed": [{"title": "X beats", "overall_sentiment_label": "Somewhat-Bullish",
                                                       "time_published": "20300102T120000"}]})
        return httpx.Response(200, json={"Note": "rate limit"})

    c, seen = mock_client(handler)
    m = AlphaVantageMarket(["xyz"], api_key="k", http=c)
    assert list(m.history("XYZ", 5)) == [10.0, 11.0]
    assert m.news("XYZ")[0] == {"date": "2030-01-02", "headline": "X beats", "label": "positive", "url": ""}
    m.history("XYZ", 5)
    assert len(seen) == 2  # cached
    with pytest.raises(IntegrationError, match="rate limit"):
        m.fundamentals("XYZ")
