"""Outbound email: file outbox (default), SMTP, SendGrid or the Gmail API.

Every message carries ``List-Unsubscribe`` headers (one-click, RFC 8058) because
bulk senders are required to support them by Gmail and Yahoo.
"""
from __future__ import annotations

import base64
import mimetypes
import os
import smtplib
import time
import uuid
from dataclasses import dataclass, field
from email.message import EmailMessage as MIMEMessage
from email.utils import make_msgid
from pathlib import Path
from typing import Protocol

import httpx

from ._http import check, client


@dataclass
class EmailMessage:
    to: str
    subject: str
    body: str
    sender: str = ""
    reply_to: str = ""
    attachments: list[Path] = field(default_factory=list)
    unsubscribe: str = ""  # mailto: or https: URL for one-click unsubscribe
    headers: dict[str, str] = field(default_factory=dict)

    def to_mime(self, default_sender: str = "") -> MIMEMessage:
        m = MIMEMessage()
        m["From"] = self.sender or default_sender or os.getenv("EMAIL_FROM", "agent@example.com")
        m["To"] = self.to
        m["Subject"] = self.subject
        m["Message-ID"] = make_msgid(domain=m["From"].split("@")[-1].strip(">") or "localhost")
        if self.reply_to:
            m["Reply-To"] = self.reply_to
        if self.unsubscribe:
            m["List-Unsubscribe"] = f"<{self.unsubscribe}>"
            if self.unsubscribe.startswith("https:"):
                m["List-Unsubscribe-Post"] = "List-Unsubscribe=One-Click"
        for k, v in self.headers.items():
            m[k] = v
        m.set_content(self.body)
        for p in self.attachments:
            ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
            main, sub = ctype.split("/", 1)
            m.add_attachment(Path(p).read_bytes(), maintype=main, subtype=sub, filename=Path(p).name)
        return m


class EmailSender(Protocol):
    def send(self, msg: EmailMessage) -> str: ...


class FileOutbox:
    """Writes each message as an .eml file - open it in any mail client to review."""

    def __init__(self, folder: str | Path = "outbox") -> None:
        self.folder = Path(folder)

    def send(self, msg: EmailMessage) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        mime = msg.to_mime()
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.eml"
        (self.folder / name).write_bytes(bytes(mime))
        return mime["Message-ID"]


class SMTPSender:
    def __init__(self, host: str, port: int = 587, user: str = "", password: str = "", starttls: bool = True,
                 sender: str = "") -> None:
        self.host, self.port, self.user, self.password, self.starttls, self.sender = host, port, user, password, starttls, sender

    def send(self, msg: EmailMessage) -> str:
        mime = msg.to_mime(self.sender)
        with smtplib.SMTP(self.host, self.port, timeout=30) as s:
            if self.starttls:
                s.starttls()
            if self.user:
                s.login(self.user, self.password)
            s.send_message(mime)
        return mime["Message-ID"]


class SendGridSender:
    URL = "https://api.sendgrid.com/v3/mail/send"

    def __init__(self, api_key: str, sender: str, http: httpx.Client | None = None) -> None:
        self.api_key, self.sender, self.http = api_key, sender, client(http)

    def send(self, msg: EmailMessage) -> str:
        headers = dict(msg.headers)
        if msg.unsubscribe:
            headers["List-Unsubscribe"] = f"<{msg.unsubscribe}>"
            if msg.unsubscribe.startswith("https:"):
                headers["List-Unsubscribe-Post"] = "List-Unsubscribe=One-Click"
        payload: dict = {
            "personalizations": [{"to": [{"email": msg.to}]}],
            "from": {"email": msg.sender or self.sender},
            "subject": msg.subject,
            "content": [{"type": "text/plain", "value": msg.body}],
        }
        if headers:
            payload["headers"] = headers
        if msg.reply_to:
            payload["reply_to"] = {"email": msg.reply_to}
        if msg.attachments:
            payload["attachments"] = [{"content": base64.b64encode(Path(p).read_bytes()).decode(),
                                       "filename": Path(p).name,
                                       "type": mimetypes.guess_type(str(p))[0] or "application/octet-stream"}
                                      for p in msg.attachments]
        r = check(self.http.post(self.URL, json=payload, headers={"Authorization": f"Bearer {self.api_key}"}),
                  "SendGrid send")
        return r.headers.get("X-Message-Id", "")


class GmailSender:
    """Gmail API ``users.messages.send``. ``token`` is an OAuth access token (or a callable returning one)."""

    URL = "https://gmail.googleapis.com/gmail/v1/users/me/messages/send"

    def __init__(self, token, sender: str = "", http: httpx.Client | None = None) -> None:
        self.token, self.sender, self.http = token, sender, client(http)

    def send(self, msg: EmailMessage) -> str:
        raw = base64.urlsafe_b64encode(bytes(msg.to_mime(self.sender))).decode()
        tok = self.token() if callable(self.token) else self.token
        r = check(self.http.post(self.URL, json={"raw": raw}, headers={"Authorization": f"Bearer {tok}"}),
                  "Gmail send")
        return r.json().get("id", "")


def email_from_env(default_folder: str | Path = "outbox") -> EmailSender:
    backend = os.getenv("EMAIL_BACKEND", "file").lower()
    sender = os.getenv("EMAIL_FROM", "")
    if backend == "smtp":
        return SMTPSender(os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587")), os.getenv("SMTP_USER", ""),
                          os.getenv("SMTP_PASSWORD", ""), os.getenv("SMTP_STARTTLS", "1") != "0", sender)
    if backend == "sendgrid":
        return SendGridSender(os.environ["SENDGRID_API_KEY"], sender)
    if backend == "gmail":
        return GmailSender(os.environ["GMAIL_ACCESS_TOKEN"], sender)
    return FileOutbox(os.getenv("EMAIL_OUTBOX_DIR", str(default_folder)))
