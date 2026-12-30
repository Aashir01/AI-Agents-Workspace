"""Notifications to people: console (default), Slack incoming webhook, or any webhook."""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Protocol

import httpx

from ._http import check, client


class Notifier(Protocol):
    def notify(self, title: str, text: str, *, link: str = "", fields: dict[str, Any] | None = None) -> None: ...


class ConsoleNotifier:
    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stdout
        self.sent: list[dict[str, Any]] = []

    def notify(self, title, text, *, link="", fields=None):
        self.sent.append({"title": title, "text": text, "link": link, "fields": fields or {}})
        print(f"[notify] {title}\n{text}" + (f"\n{link}" if link else ""), file=self.stream)


class SlackNotifier:
    """Slack incoming webhook with Block Kit formatting."""

    def __init__(self, webhook_url: str, http: httpx.Client | None = None) -> None:
        self.url, self.http = webhook_url, client(http)

    def notify(self, title, text, *, link="", fields=None):
        blocks: list[dict[str, Any]] = [
            {"type": "header", "text": {"type": "plain_text", "text": title[:150]}},
            {"type": "section", "text": {"type": "mrkdwn", "text": text[:2900]}},
        ]
        if fields:
            blocks.append({"type": "section", "fields": [{"type": "mrkdwn", "text": f"*{k}*\n{v}"}
                                                          for k, v in list(fields.items())[:10]]})
        if link:
            blocks.append({"type": "context", "elements": [{"type": "mrkdwn", "text": f"<{link}|Open>"}]})
        check(self.http.post(self.url, json={"text": f"{title}: {text[:200]}", "blocks": blocks}), "Slack webhook")


class WebhookNotifier:
    def __init__(self, url: str, http: httpx.Client | None = None) -> None:
        self.url, self.http = url, client(http)

    def notify(self, title, text, *, link="", fields=None):
        body = {"title": title, "text": text, "link": link, "fields": fields or {}}
        check(self.http.post(self.url, content=json.dumps(body, default=str),
                             headers={"Content-Type": "application/json"}), "webhook")


def notifier_from_env() -> Notifier:
    backend = os.getenv("NOTIFY_BACKEND", "").lower()
    if backend == "slack" or (not backend and os.getenv("SLACK_WEBHOOK_URL")):
        return SlackNotifier(os.environ["SLACK_WEBHOOK_URL"])
    if backend == "webhook":
        return WebhookNotifier(os.environ["NOTIFY_WEBHOOK_URL"])
    return ConsoleNotifier()
