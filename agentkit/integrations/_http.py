"""Shared HTTP helpers for connectors."""
from __future__ import annotations

from typing import Any

import httpx


class IntegrationError(RuntimeError):
    """A connector call failed; the message is safe to show to an agent or operator."""


def client(c: httpx.Client | None = None, **kw: Any) -> httpx.Client:
    return c or httpx.Client(timeout=kw.pop("timeout", 20.0), **kw)


def check(resp: httpx.Response, what: str) -> httpx.Response:
    if resp.status_code >= 400:
        body = resp.text[:300].replace("\n", " ")
        raise IntegrationError(f"{what} failed: HTTP {resp.status_code} {body}")
    return resp
