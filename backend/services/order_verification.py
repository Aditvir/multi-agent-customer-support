"""
Order-ownership verification (opt-in: ORDER_VERIFICATION=email).

The problem it closes: without it, anyone who types an order ID gets that order's product, status,
dates and refund state. Order IDs are short and sequential (ORD10001, ORD10002, ...), so that is
an enumeration and privacy hole, and the earlier security hardening pass (API key, rate limit) did
not address it.

With ORDER_VERIFICATION=email the customer must give the email address on the order before any
detail is disclosed. Two properties matter:

  - No enumeration oracle. A non-existent order and an existing order with the wrong email produce
    the SAME outcome ("verification_failed"), and asking for verification happens before anything
    is looked up. Otherwise the reply would reveal which order IDs exist.
  - It works across turns. The usual flow is "where is ORD10007?" -> "please confirm the email on
    the order" -> "it's rohan.verma@example.com". The second message has no order ID, so the ID is
    recovered from the earlier customer turns of the same conversation.

Honest limits (docs/LIMITATIONS.md #21): an email is a weak secret (people guess names + a common
domain), so this stops casual disclosure and scripted ID-sweeping, not a determined attacker who
knows the victim's address; the rate limiter bounds guessing but does not remove it. Real
authentication (a logged-in session tied to the account) would replace this check.
"""
from __future__ import annotations

import re

from backend.core.config import settings
from backend.services.intent_classifier import extract_order_id

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")


def verification_enabled() -> bool:
    return settings.order_verification == "email"


def extract_email(text: str | None) -> str | None:
    match = _EMAIL_RE.search(text or "")
    return match.group(0).lower() if match else None


def last_order_id_from_history(history: list[dict[str, str]] | None) -> str | None:
    """The most recent order ID the CUSTOMER mentioned earlier in this conversation."""
    for turn in reversed(history or []):
        if turn.get("role") == "customer":
            order_id = extract_order_id(turn.get("text", ""))
            if order_id:
                return order_id
    return None
