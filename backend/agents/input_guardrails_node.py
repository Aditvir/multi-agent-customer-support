"""
Input guardrails node: the first stop in the graph (see backend/agents/graph.py).

Screens the raw customer message (backend/guardrails/input_validators.py). A message that
fails never reaches language detection, retrieval, or the LLM: the graph routes straight to
`blocked_response_node`, which fills in every field the API layer, the metrics, and the
conversation store expect, so a blocked turn is logged, counted and persisted exactly like any
other turn.
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.logging import get_logger
from backend.guardrails.input_validators import BLOCKED_REPLY, check_input

logger = get_logger(__name__)


def input_guardrails_node(state: SupportState) -> dict:
    verdict = check_input(state["original_message"])
    if not verdict.passed:
        # Log the rule names and length, not the message: it may contain personal data.
        logger.warning(
            "input_guardrail_blocked", issues=verdict.issues, message_length=len(state["original_message"])
        )
    return {"input_blocked": not verdict.passed, "input_guardrail_issues": verdict.issues}


def route_after_input_guardrails(state: SupportState) -> str:
    return "blocked" if state.get("input_blocked") else "ok"


def blocked_response_node(state: SupportState) -> dict:
    return {
        "detected_language": "en",
        "working_message": state["original_message"],
        "sentiment_label": "neutral",
        "sentiment_score": 0.0,
        "intent": "blocked",
        "extracted_order_id": None,
        "retrieved_documents": [],
        "retrieval_confidence": None,
        "action_result": None,
        "action_error": None,
        "response_text": BLOCKED_REPLY,
        "response_localized": BLOCKED_REPLY,
        # Deterministic reply: no model was involved, and it is not an escalation.
        "llm_provider": "guardrail",
        "llm_model": "input-guardrail-v1",
        "llm_latency_ms": 0.0,
        "confidence_score": 1.0,
        "escalated": False,
        "escalation_reason": None,
    }
