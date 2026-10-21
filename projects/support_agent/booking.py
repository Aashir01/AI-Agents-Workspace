"""Appointment book backed by SQLite: availability, booking, cancellation, conflict checks."""
from __future__ import annotations

import re
import secrets
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

from .industries import Industry

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def parse_date(text: str, today: date | None = None) -> date | None:
    """Understands ISO dates, 'today', 'tomorrow', weekday names and 'next <weekday>'."""
    today = today or date.today()
    t = text.lower()
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    if "day after tomorrow" in t:
        return today + timedelta(days=2)
    if "tomorrow" in t:
        return today + timedelta(days=1)
    if re.search(r"\btoday\b", t):
        return today
    for i, name in enumerate(WEEKDAYS):
        if re.search(rf"\b{name}\b", t):
            delta = (i - today.weekday()) % 7 or 7
            return today + timedelta(days=delta)
    return None


def parse_time(text: str) -> str | None:
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text.lower())
    if not m:
        m24 = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text)
        return f"{int(m24[1]):02d}:{m24[2]}" if m24 else None
    h = int(m[1]) % 12 + (12 if m[3] == "pm" else 0)
    return f"{h:02d}:{m[2] or '00'}"


class AppointmentBook:
    def __init__(self, industry: Industry, path: str | Path = ":memory:", slot_minutes: int = 30) -> None:
        self.industry = industry
        self.slot = slot_minutes
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS appointments (
            ref TEXT PRIMARY KEY, service TEXT, start TEXT, end TEXT, name TEXT, contact TEXT,
            notes TEXT, status TEXT DEFAULT 'booked')""")
        self.db.commit()

    def _booked(self, day: date) -> list[tuple[datetime, datetime]]:
        rows = self.db.execute("SELECT start, end FROM appointments WHERE status='booked' AND start LIKE ?",
                               (f"{day.isoformat()}%",)).fetchall()
        return [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in rows]

    def available_slots(self, service: str, day: date, limit: int = 6, now: datetime | None = None,
                        after: str | None = None) -> list[str]:
        svc = self.industry.service(service)
        if svc is None:
            raise ValueError(f"Unknown service '{service}'. Options: {[s.name for s in self.industry.services]}")
        hours = self.industry.hours.get(day.weekday())
        if not hours:
            return []
        now = now or datetime.now()
        start = datetime.combine(day, datetime.min.time()).replace(hour=hours[0])
        close = start.replace(hour=hours[1])
        if after:
            h, m = (int(x) for x in after.split(":"))
            start = max(start, start.replace(hour=h, minute=m))
        taken = self._booked(day)
        out = []
        while start + timedelta(minutes=svc.minutes) <= close and len(out) < limit:
            end = start + timedelta(minutes=svc.minutes)
            if start > now and all(end <= a or start >= b for a, b in taken):
                out.append(start.strftime("%Y-%m-%d %H:%M"))
            start += timedelta(minutes=self.slot)
        return out

    def book(self, service: str, start: str, name: str, contact: str, notes: str = "") -> dict:
        svc = self.industry.service(service)
        if svc is None:
            raise ValueError(f"Unknown service '{service}'")
        begin = datetime.strptime(start, "%Y-%m-%d %H:%M")
        if start not in self.available_slots(svc.name, begin.date(), limit=100):
            raise ValueError(f"{start} is not available for {svc.name}")
        end = begin + timedelta(minutes=svc.minutes)
        ref = "BK-" + secrets.token_hex(3).upper()
        self.db.execute("INSERT INTO appointments(ref,service,start,end,name,contact,notes) VALUES (?,?,?,?,?,?,?)",
                        (ref, svc.name, begin.isoformat(), end.isoformat(), name, contact, notes))
        self.db.commit()
        return {"reference": ref, "service": svc.name, "start": start, "duration_min": svc.minutes, "name": name}

    def cancel(self, reference: str) -> dict:
        cur = self.db.execute("UPDATE appointments SET status='cancelled' WHERE ref=? AND status='booked'", (reference,))
        self.db.commit()
        if cur.rowcount == 0:
            raise ValueError(f"No active booking with reference {reference}")
        return {"reference": reference, "status": "cancelled"}

    def all(self) -> list[dict]:
        cols = ["ref", "service", "start", "end", "name", "contact", "notes", "status"]
        return [dict(zip(cols, r)) for r in self.db.execute("SELECT * FROM appointments ORDER BY start")]


# Demo order data for the e-commerce vertical.
ORDERS = {
    "1001": {"status": "delivered", "items": ["Aero wireless earbuds"], "delivered": "2026-10-12", "total": 79.0},
    "1002": {"status": "shipped", "items": ["Volt 65W charger", "USB-C cable"], "eta": "2026-10-24",
             "carrier": "UPS", "tracking": "1Z999AA10123456784", "total": 44.5},
    "1003": {"status": "processing", "items": ["Nimbus 4K webcam"], "eta": "2026-10-28", "total": 129.0},
}
