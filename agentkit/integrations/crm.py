"""HubSpot CRM sync.

The agents keep using the local CRM MCP server as their working copy (fast, auditable,
works offline). ``HubSpotSync`` mirrors the same events into HubSpot so the sales
team sees leads, emails and stage changes in the CRM they already use.
"""
from __future__ import annotations

import os
from typing import Any, Protocol

import httpx

from ._http import check, client

# Map our pipeline stages onto HubSpot's default lead status values.
STAGE_TO_LEAD_STATUS = {"new": "NEW", "researched": "OPEN", "contacted": "ATTEMPTED_TO_CONTACT",
                        "replied": "CONNECTED", "meeting": "IN_PROGRESS", "won": "OPEN_DEAL",
                        "lost": "UNQUALIFIED", "unsubscribed": "UNQUALIFIED"}


class CRMSync(Protocol):
    def upsert_lead(self, *, email: str, name: str, company: str, title: str = "", domain: str = "") -> str: ...
    def log_email(self, *, email: str, subject: str, body: str) -> str: ...
    def set_stage(self, *, email: str, stage: str) -> None: ...


class NullSync:
    def upsert_lead(self, **kw):
        return ""

    def log_email(self, **kw):
        return ""

    def set_stage(self, **kw):
        return None


class HubSpotSync:
    BASE = "https://api.hubapi.com"

    def __init__(self, token: str, http: httpx.Client | None = None) -> None:
        self.http = client(http)
        self.headers = {"Authorization": f"Bearer {token}"}
        self._ids: dict[str, str] = {}

    def _post(self, path: str, body: dict[str, Any], what: str) -> dict[str, Any]:
        return check(self.http.post(self.BASE + path, json=body, headers=self.headers), what).json()

    def find(self, email: str) -> str | None:
        if email in self._ids:
            return self._ids[email]
        res = self._post("/crm/v3/objects/contacts/search", {
            "filterGroups": [{"filters": [{"propertyName": "email", "operator": "EQ", "value": email}]}],
            "properties": ["email"], "limit": 1}, "HubSpot contact search")
        if res.get("results"):
            self._ids[email] = res["results"][0]["id"]
            return self._ids[email]
        return None

    def upsert_lead(self, *, email, name, company, title="", domain=""):
        first, _, last = name.partition(" ")
        props = {"email": email, "firstname": first, "lastname": last, "company": company, "jobtitle": title,
                 "website": domain}
        cid = self.find(email)
        if cid:
            check(self.http.patch(f"{self.BASE}/crm/v3/objects/contacts/{cid}", json={"properties": props},
                                  headers=self.headers), "HubSpot contact update")
        else:
            cid = self._post("/crm/v3/objects/contacts", {"properties": props}, "HubSpot contact create")["id"]
            self._ids[email] = cid
        return cid

    def log_email(self, *, email, subject, body):
        cid = self.find(email)
        if not cid:
            raise ValueError(f"no HubSpot contact for {email}")
        import time

        res = self._post("/crm/v3/objects/emails", {
            "properties": {"hs_timestamp": int(time.time() * 1000), "hs_email_direction": "EMAIL",
                           "hs_email_subject": subject, "hs_email_text": body, "hs_email_status": "SENT"},
            "associations": [{"to": {"id": cid}, "types": [
                {"associationCategory": "HUBSPOT_DEFINED", "associationTypeId": 198}]}],
        }, "HubSpot log email")
        return res["id"]

    def set_stage(self, *, email, stage):
        cid = self.find(email)
        if not cid:
            return
        check(self.http.patch(f"{self.BASE}/crm/v3/objects/contacts/{cid}",
                              json={"properties": {"hs_lead_status": STAGE_TO_LEAD_STATUS.get(stage, "OPEN")}},
                              headers=self.headers), "HubSpot stage update")


def crm_sync_from_env() -> CRMSync:
    if os.getenv("CRM_BACKEND", "").lower() == "hubspot":
        return HubSpotSync(os.environ["HUBSPOT_TOKEN"])
    return NullSync()
