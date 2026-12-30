"""API security for the HTTP services: API keys mapped to tenants, roles and rate limits.

Configure with ``AGENTKIT_API_KEYS`` (comma-separated ``key:tenant[:role]``)::

    AGENTKIT_API_KEYS="sk_live_abc:brightside:admin,sk_live_def:keystone"

* No keys configured -> development mode: every request is the ``default`` tenant.
* Keys configured -> every request needs ``Authorization: Bearer <key>`` (or ``X-API-Key``).
* Keys are compared as SHA-256 digests in constant time; plaintext keys are not kept.
* ``AGENTKIT_RATE_LIMIT`` = requests per minute per key (default 60), token bucket.

Public web widgets can't hold a secret, so services expose them on routes that take a
*publishable* tenant id and are rate limited per client IP instead (see support_agent.server).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request


@dataclass(frozen=True)
class Principal:
    tenant: str
    role: str = "member"  # member | admin
    key_id: str = "dev"


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


class KeyStore:
    def __init__(self, spec: str | None = None) -> None:
        self._keys: dict[str, Principal] = {}
        for item in (spec if spec is not None else os.getenv("AGENTKIT_API_KEYS", "")).split(","):
            parts = [p.strip() for p in item.split(":")]
            if len(parts) >= 2 and parts[0]:
                d = _digest(parts[0])
                self._keys[d] = Principal(parts[1], parts[2] if len(parts) > 2 else "member", d[:8])

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def lookup(self, key: str | None) -> Principal | None:
        if not key:
            return None
        d = _digest(key)
        for known, p in self._keys.items():  # constant-time compare against every key
            if hmac.compare_digest(known, d):
                return p
        return None


class RateLimiter:
    """Token bucket per identity: ``rate`` requests per ``per`` seconds, bursts up to ``rate``."""

    def __init__(self, rate: int | None = None, per: float = 60.0) -> None:
        self.rate = rate if rate is not None else int(os.getenv("AGENTKIT_RATE_LIMIT", "60"))
        self.per = per
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, identity: str) -> tuple[bool, float]:
        """Returns (allowed, seconds until a token is available)."""
        if self.rate <= 0:
            return True, 0.0
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(identity, (float(self.rate), now))
            tokens = min(self.rate, tokens + (now - last) * self.rate / self.per)
            if tokens >= 1:
                self._buckets[identity] = (tokens - 1, now)
                return True, 0.0
            self._buckets[identity] = (tokens, now)
            return False, (1 - tokens) * self.per / self.rate


class Security:
    """FastAPI dependencies: ``Depends(sec.principal)`` and ``Depends(sec.admin)``."""

    def __init__(self, keys: KeyStore | None = None, limiter: RateLimiter | None = None) -> None:
        self.keys = keys or KeyStore()
        self.limiter = limiter or RateLimiter()

    def _limit(self, identity: str) -> None:
        ok, wait = self.limiter.allow(identity)
        if not ok:
            raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(max(1, round(wait)))})

    def principal(self, request: Request, authorization: str | None = Header(None),
                  x_api_key: str | None = Header(None)) -> Principal:
        if not self.keys.enabled:
            self._limit(f"ip:{request.client.host if request.client else '?'}")
            return Principal("default", "admin")
        token = x_api_key or (authorization[7:] if authorization and authorization.lower().startswith("bearer ")
                              else None)
        p = self.keys.lookup(token)
        if p is None:
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
        self._limit(f"key:{p.key_id}")
        return p

    def admin(self, request: Request, authorization: str | None = Header(None),
              x_api_key: str | None = Header(None)) -> Principal:
        p = self.principal(request, authorization, x_api_key)
        if p.role != "admin":
            raise HTTPException(403, "admin role required")
        return p

    def public(self, request: Request) -> str:
        """For unauthenticated public routes (web widget): rate limit per client IP."""
        ip = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
            request.client.host if request.client else "?")
        self._limit(f"public:{ip}")
        return ip
