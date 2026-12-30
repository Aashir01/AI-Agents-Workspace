"""External calendars for appointment booking.

The support agent's ``AppointmentBook`` stays the source of truth for references and
the conversation, and mirrors every booking into an external calendar so staff see
it where they already work. Busy times in that calendar (meetings, leave, bookings
made by phone) are removed from the slots the agent offers.
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Callable, Protocol
from zoneinfo import ZoneInfo

import httpx

from ._http import check, client


class CalendarBackend(Protocol):
    def busy(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]: ...
    def create_event(self, summary: str, start: datetime, end: datetime, *, attendee: str = "",
                     description: str = "") -> str: ...
    def cancel_event(self, event_id: str) -> None: ...


class MemoryCalendar:
    """In-process calendar for tests and demos (behaves like an external one)."""

    def __init__(self) -> None:
        self.events: dict[str, dict] = {}
        self.blocked: list[tuple[datetime, datetime]] = []

    def busy(self, start, end):
        spans = self.blocked + [(e["start"], e["end"]) for e in self.events.values()]
        return [(a, b) for a, b in spans if a < end and b > start]

    def create_event(self, summary, start, end, *, attendee="", description=""):
        eid = f"evt{len(self.events) + 1}"
        self.events[eid] = {"summary": summary, "start": start, "end": end, "attendee": attendee,
                            "description": description}
        return eid

    def cancel_event(self, event_id):
        self.events.pop(event_id, None)


class GoogleCalendar:
    """Google Calendar API v3 (freeBusy + events). ``token`` is an OAuth access token or a callable.

    Use a service account with domain-wide delegation, or a user token with the
    ``calendar.events`` and ``calendar.freebusy`` scopes.
    """

    BASE = "https://www.googleapis.com/calendar/v3"

    def __init__(self, calendar_id: str, token: str | Callable[[], str], tz: str = "UTC",
                 http: httpx.Client | None = None) -> None:
        self.calendar_id, self.token, self.tz, self.http = calendar_id, token, ZoneInfo(tz), client(http)

    def _h(self) -> dict[str, str]:
        tok = self.token() if callable(self.token) else self.token
        return {"Authorization": f"Bearer {tok}"}

    def _iso(self, d: datetime) -> str:
        return (d if d.tzinfo else d.replace(tzinfo=self.tz)).isoformat()

    def busy(self, start, end):
        body = {"timeMin": self._iso(start), "timeMax": self._iso(end), "items": [{"id": self.calendar_id}]}
        r = check(self.http.post(f"{self.BASE}/freeBusy", json=body, headers=self._h()), "Google freeBusy")
        spans = r.json().get("calendars", {}).get(self.calendar_id, {}).get("busy", [])
        local = (lambda d: d.astimezone(self.tz).replace(tzinfo=None)) if start.tzinfo is None else (lambda d: d)
        return [(local(_parse(s["start"])), local(_parse(s["end"]))) for s in spans]

    def create_event(self, summary, start, end, *, attendee="", description=""):
        body = {"summary": summary, "description": description,
                "start": {"dateTime": self._iso(start)}, "end": {"dateTime": self._iso(end)}}
        if attendee and "@" in attendee:
            body["attendees"] = [{"email": attendee}]
        r = check(self.http.post(f"{self.BASE}/calendars/{self.calendar_id}/events", params={"sendUpdates": "all"},
                                 json=body, headers=self._h()), "Google create event")
        return r.json()["id"]

    def cancel_event(self, event_id):
        check(self.http.delete(f"{self.BASE}/calendars/{self.calendar_id}/events/{event_id}",
                               params={"sendUpdates": "all"}, headers=self._h()), "Google cancel event")


def _parse(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def calendar_from_env() -> CalendarBackend | None:
    if os.getenv("CALENDAR_BACKEND", "").lower() == "google":
        return GoogleCalendar(os.environ["GOOGLE_CALENDAR_ID"], os.environ["GOOGLE_ACCESS_TOKEN"],
                              os.getenv("CALENDAR_TZ", "UTC"))
    return None
