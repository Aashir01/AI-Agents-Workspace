"""Inbound documents: a watched folder (default) or an IMAP mailbox.

Both yield file paths saved into ``dest``; the document workflow processes each one.
"""
from __future__ import annotations

import email
import imaplib
import json
import os
import re
from email.message import Message
from pathlib import Path
from typing import Iterator, Protocol

ACCEPTED = {".pdf", ".png", ".jpg", ".jpeg", ".txt", ".md", ".webp"}


class Inbox(Protocol):
    def fetch(self) -> list[Path]: ...


class FolderInbox:
    """New files dropped into ``folder`` (e.g. a synced Drive/SharePoint/Dropbox folder)."""

    def __init__(self, folder: str | Path, state_file: str | Path | None = None) -> None:
        self.folder = Path(folder)
        self.state_file = Path(state_file) if state_file else self.folder / ".processed.json"

    def _seen(self) -> set[str]:
        return set(json.loads(self.state_file.read_text())) if self.state_file.exists() else set()

    def fetch(self) -> list[Path]:
        seen = self._seen()
        new = sorted(p for p in self.folder.glob("*") if p.suffix.lower() in ACCEPTED and p.name not in seen)
        if new:
            self.state_file.write_text(json.dumps(sorted(seen | {p.name for p in new})))
        return new


class IMAPInbox:
    """Unread messages in an IMAP folder; attachments are saved and the message is marked read."""

    def __init__(self, host: str, user: str, password: str, dest: str | Path, folder: str = "INBOX",
                 port: int = 993, connect=imaplib.IMAP4_SSL) -> None:
        self.host, self.user, self.password, self.folder, self.port = host, user, password, folder, port
        self.dest = Path(dest)
        self._connect = connect

    def fetch(self) -> list[Path]:
        self.dest.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        conn = self._connect(self.host, self.port)
        try:
            conn.login(self.user, self.password)
            conn.select(self.folder)
            _, data = conn.search(None, "UNSEEN")
            for num in (data[0] or b"").split():
                _, parts = conn.fetch(num, "(RFC822)")
                msg = email.message_from_bytes(parts[0][1])
                saved += list(self._attachments(msg, num.decode()))
                conn.store(num, "+FLAGS", "\\Seen")
        finally:
            try:
                conn.logout()
            except Exception:
                pass
        return saved

    def _attachments(self, msg: Message, num: str) -> Iterator[Path]:
        for part in msg.walk():
            name = part.get_filename()
            if not name or Path(name).suffix.lower() not in ACCEPTED:
                continue
            safe = re.sub(r"[^\w.\-]", "_", Path(name).name)
            path = self.dest / f"mail{num}-{safe}"
            path.write_bytes(part.get_payload(decode=True) or b"")
            yield path


def inbox_from_env(folder: str | Path) -> Inbox:
    if os.getenv("INBOX_BACKEND", "").lower() == "imap":
        return IMAPInbox(os.environ["IMAP_HOST"], os.environ["IMAP_USER"], os.environ["IMAP_PASSWORD"], folder,
                         os.getenv("IMAP_FOLDER", "INBOX"))
    return FolderInbox(folder)
