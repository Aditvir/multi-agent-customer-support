"""
Detects a customer explicitly asking for a person ("I want to talk to a human agent").

Why: found in a live test, the model answered "I'll connect you with a human" but nothing was escalated, so the
customer was promised something the system did not do. An explicit request now creates an escalation ticket
(reason "customer_requested_human"). Switch off with HUMAN_HANDOFF=off.

Deliberately narrow: it matches a request verb followed closely by a person word, or the phrases "human agent",
"real person", "live agent", "customer care". Complaints alone ("this is terrible service") do not match; those are
sentiment, handled elsewhere. Hindi is matched on the original text and on the translated working text.
"""
from __future__ import annotations

import re

_EN_REQUEST = re.compile(
    r"\b(?:talk|speak|chat|connect|transfer|escalate|put|get|hand)\b[^.!?\n]{0,25}?"
    r"\b(?:human|person|agent|representative|manager|supervisor|someone|somebody|executive)\b",
    re.IGNORECASE,
)
_EN_PHRASE = re.compile(
    r"\b(?:human|live|real)\s+(?:agent|person|being|representative|support)\b|"
    r"\b(?:need|want|get|give\s+me|prefer|require)\s+(?:a\s+|an\s+|the\s+)?(?:human|person)\b|\bcustomer\s+(?:care|service)\s+"
    r"(?:agent|executive|representative|number)\b|\bspeak\s+to\s+(?:a|an|the)\s+(?:human|person)\b",
    re.IGNORECASE,
)
_HI = re.compile(
    r"(?:इंसान|इंसानी|असली\s+व्यक्ति|किसी\s+व्यक्ति|एजेंट|प्रतिनिधि|मैनेजर|कस्टमर\s*केयर)\s*(?:से|को)?\s*(?:बात|संपर्क)"
)


def asks_for_human(*texts: str | None) -> bool:
    for text in texts:
        if text and (_EN_REQUEST.search(text) or _EN_PHRASE.search(text) or _HI.search(text)):
            return True
    return False
