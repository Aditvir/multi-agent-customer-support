"""Final graph node: combines retrieval + LLM confidence signals into the response's
confidence score and escalation decision (FR-11, FR-12)."""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.guardrails.handoff import asks_for_human
from backend.services.confidence import compute_confidence

logger = get_logger(__name__)


def confidence_node(state: SupportState) -> dict:
    result = compute_confidence(
        retrieval_confidence=state.get("retrieval_confidence"),
        llm_confidence=state.get("llm_confidence_hint"),
    )

    escalated, reason = result.escalated, result.escalation_reason
    if state.get("llm_fallback") == "mock":
        # No real model produced this answer (the primary LLM failed and only the deterministic
        # provider was left). It can read the order data but cannot answer policy questions, so a
        # human takes over rather than the customer receiving a canned reply as if it were normal.
        escalated, reason = True, "llm_unavailable"
    else:
        similarity = state.get("retrieval_top_similarity")
        # A reply backed by a real order record is grounded however poorly the (translated) text matches a policy
        # document: found in a live test, where the Hindi order query was wrongly escalated without this exception.
        grounded_by_order = bool(state.get("action_result"))
        if (settings.escalation_min_similarity > 0 and similarity is not None
                and similarity < settings.escalation_min_similarity and not grounded_by_order):
            # The relative confidence score cannot flag this (it is never below 0.6 with a live model); an
            # absolute similarity can: the best document we have is simply not about this question.
            escalated, reason = True, "no_relevant_knowledge"

    if settings.human_handoff == "on" and asks_for_human(state.get("original_message"), state.get("working_message")):
        # The customer asked for a person; the reply usually promises one, so the ticket must actually be created.
        escalated, reason = True, "customer_requested_human"

    logger.info(
        "confidence_scored",
        score=round(result.score, 3),
        escalated=escalated,
        reason=reason,
    )

    return {
        "confidence_score": result.score,
        "escalated": escalated,
        "escalation_reason": reason,
    }
