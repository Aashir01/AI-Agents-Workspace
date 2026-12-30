"""Connectors to real business systems.

Every connector has a local default that needs no account (file outbox, local
calendar, local CRM, console notifier), and a real backend switched on by
environment variables. All HTTP connectors accept an ``httpx.Client`` so tests can
inject a mock transport.

=============  ===================================  ==========================
area           backends                             selected by
=============  ===================================  ==========================
email          file, smtp, sendgrid, gmail          ``EMAIL_BACKEND``
calendar       local (SQLite), google               ``CALENDAR_BACKEND``
crm            local MCP CRM, hubspot               ``CRM_BACKEND``
messaging      twilio (SMS, WhatsApp, voice)        ``TWILIO_*``
notify         console, slack, webhook              ``NOTIFY_BACKEND``
inbox          folder, imap                         ``INBOX_BACKEND``
market data    sample, yfinance, alphavantage       ``MARKET_BACKEND``
=============  ===================================  ==========================
"""
from .mail import EmailMessage, FileOutbox, GmailSender, SendGridSender, SMTPSender, email_from_env
from .notify import ConsoleNotifier, SlackNotifier, WebhookNotifier, notifier_from_env

__all__ = ["EmailMessage", "FileOutbox", "SMTPSender", "SendGridSender", "GmailSender", "email_from_env",
           "ConsoleNotifier", "SlackNotifier", "WebhookNotifier", "notifier_from_env"]
