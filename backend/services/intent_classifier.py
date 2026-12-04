"""
Intent classification for orchestrator routing (report block diagram: "Orchestrator Agent -
Intent Classification, Task Routing (LangGraph), State Management").

This is a deliberately simple keyword-based classifier, not a learned model. In the full
year-long vision, this responsibility partly falls to the fine-tuned LLM itself; we don't
have that fine-tuned model in this prototype (see docs/LIMITATIONS.md), so intent
classification is isolated behind this one function. Swapping in a real classifier
(a small fine-tuned model, or a call to the LLM provider with a classification prompt)
means changing only this file - backend/agents/orchestrator.py just calls classify_intent().
"""
from __future__ import annotations

import re

from backend.core.config import settings

INTENTS = ("refund", "delay", "cancellation", "wrong_item", "policy", "order_status", "general")

_KEYWORDS: dict[str, list[str]] = {
    "refund": ["refund", "money back", "reimburse", "credited", "store credit"],
    "delay": ["delay", "late", "not arrived", "still waiting", "where is my order",
              "not delivered", "taking longer", "nobody was home", "attempted delivery",
              "redelivery"],
    "cancellation": ["cancel", "cancelled", "cancellation"],
    "wrong_item": ["wrong item", "wrong product", "wrong size", "different item", "missing item",
                   "missing an item", "not as described", "incorrect item", "looks completely different",
                   "not even close to what i ordered"],
    "policy": ["policy", "how long", "what languages", "support hours", "gst", "invoice",
               "warranty", "available on weekends", "return window", "loyalty",
               "escalate my complaint", "senior agent"],
    "order_status": ["order status", "track", "tracking", "where is my package", "when will",
                     "delivery status"],
}

_ORDER_ID_RE = re.compile(r"\bORD\d{4,}\b", re.IGNORECASE)


def _compile_keyword_patterns() -> dict[str, list[re.Pattern]]:
    """Word-boundary-anchored patterns, not naive substring checks. Naive `keyword in text`
    matching produces real false positives - e.g. the keyword 'late' matches inside
    'escalate', which misclassified 'How do I escalate my complaint' as delay-intent during
    Day 5 evaluation testing. \\b boundaries prevent a keyword from matching mid-word."""
    return {
        intent: [re.compile(r"\b" + re.escape(kw) + r"\b") for kw in keywords]
        for intent, keywords in _KEYWORDS.items()
    }


_KEYWORD_PATTERNS = _compile_keyword_patterns()


def keyword_intent(message: str) -> str:
    """Returns the single best-matching intent, or 'general' if nothing matches. Checks
    intents in a fixed priority order so a message mentioning both 'cancel' and 'refund'
    (e.g. 'I cancelled my order, when's my refund') resolves predictably to refund - the
    thing the customer is actually asking about."""
    lowered = message.lower()
    priority = ["wrong_item", "refund", "delay", "cancellation", "order_status", "policy"]
    for intent in priority:
        if any(pattern.search(lowered) for pattern in _KEYWORD_PATTERNS[intent]):
            return intent
    return "general"


def classify_intent(message: str) -> str:
    """Public entry point; the strategy is chosen by INTENT_CLASSIFIER (see config).

      keyword - the rules above, unchanged.
      learned - the trained model when it is confident, else the rules.
      hybrid  - the rules first (high precision), and the trained model only where the rules
                found nothing and "general" would otherwise skip retrieval and the order lookup.

    If the model file is unavailable every strategy degrades to the rules."""
    rule_intent = keyword_intent(message)
    strategy = settings.intent_classifier
    if strategy == "keyword":
        return rule_intent

    from backend.services import intent_model

    prediction = intent_model.predict(message)
    if prediction is None:
        return rule_intent
    learned_intent, confidence = prediction
    confident = confidence >= settings.intent_confidence_threshold
    if strategy == "learned":
        return learned_intent if confident else rule_intent
    if rule_intent != "general":
        return rule_intent
    return learned_intent if confident else "general"


def extract_order_id(message: str) -> str | None:
    match = _ORDER_ID_RE.search(message)
    return match.group(0).upper() if match else None
