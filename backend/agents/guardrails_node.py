"""
Guardrails node: validates response_agent's output before confidence scoring. If validation
fails, the response is replaced with a safe fallback and the query is force-escalated -
better to admit a problem than to deliver a response we've flagged as unsafe.
"""
from __future__ import annotations

from backend.agents.response_agent import _SYSTEM_PROMPT
from backend.agents.state import SupportState
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.guardrails.fact_check import check_reply_facts
from backend.guardrails.validators import validate_response

logger = get_logger(__name__)

_SAFE_FALLBACK = (
    "I'm having trouble generating a reliable response to this. "
    "I've flagged this for a human support agent to follow up with you shortly."
)


def guardrails_node(state: SupportState) -> dict:
    # The real system prompt, so the leak check actually runs. (It used to be passed as "",
    # which silently disabled the report's "leaked system instructions" check in production.)
    result = validate_response(state["response_text"], system_prompt=_SYSTEM_PROMPT)

    if result.passed:
        if settings.reply_fact_check == "on":
            problems = check_reply_facts(state)
            if problems:
                logger.warning("reply_fact_check_failed", issues=problems)
                return {
                    "response_text": _SAFE_FALLBACK,
                    "confidence_score": 0.0,
                    "escalated": True,
                    "escalation_reason": "reply_fact_check_failed",
                }
        return {}

    logger.warning("guardrails_validation_failed", issues=result.issues)
    return {
        "response_text": _SAFE_FALLBACK,
        "confidence_score": 0.0,
        "escalated": True,
        "escalation_reason": "guardrails_validation_failed",
    }
