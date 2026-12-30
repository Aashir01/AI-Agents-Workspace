"""Twilio messaging: send SMS / WhatsApp and verify inbound webhooks."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
from typing import Mapping

import httpx

from ._http import check, client


def twilio_signature(url: str, params: Mapping[str, str], auth_token: str) -> str:
    """Compute ``X-Twilio-Signature``: HMAC-SHA1 of the URL + sorted POST params, base64."""
    data = url + "".join(f"{k}{params[k]}" for k in sorted(params))
    return base64.b64encode(hmac.new(auth_token.encode(), data.encode(), hashlib.sha1).digest()).decode()


def valid_twilio_request(url: str, params: Mapping[str, str], signature: str, auth_token: str) -> bool:
    return hmac.compare_digest(twilio_signature(url, params, auth_token), signature or "")


class TwilioMessenger:
    def __init__(self, account_sid: str, auth_token: str, sender: str, http: httpx.Client | None = None) -> None:
        self.sid, self.token, self.sender, self.http = account_sid, auth_token, sender, client(http)

    def send(self, to: str, body: str) -> str:
        """``to`` may be ``+15551234567`` (SMS) or ``whatsapp:+15551234567`` (WhatsApp)."""
        sender = self.sender
        if to.startswith("whatsapp:") and not sender.startswith("whatsapp:"):
            sender = f"whatsapp:{sender}"
        r = check(self.http.post(f"https://api.twilio.com/2010-04-01/Accounts/{self.sid}/Messages.json",
                                 data={"To": to, "From": sender, "Body": body[:1600]}, auth=(self.sid, self.token)),
                  "Twilio send")
        return r.json().get("sid", "")


def messenger_from_env() -> TwilioMessenger | None:
    if os.getenv("TWILIO_ACCOUNT_SID") and os.getenv("TWILIO_AUTH_TOKEN") and os.getenv("TWILIO_FROM"):
        return TwilioMessenger(os.environ["TWILIO_ACCOUNT_SID"], os.environ["TWILIO_AUTH_TOKEN"],
                               os.environ["TWILIO_FROM"])
    return None
