"""
Orchestrator Agent (report block diagram: "Intent Classification, Task Routing, State
Management").

Decides, for a given message, whether the Retrieval Agent and/or Action Agent need to run
before the Response Agent can produce an answer. Both downstream agents run unconditionally
in the graph (see backend/agents/graph.py) and check needs_retrieval/needs_action themselves
- this keeps the graph topology simple (a fixed fan-out/fan-in) while still skipping real
work for intents that don't need it, rather than encoding routing logic in the graph edges
themselves.
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.logging import get_logger
from backend.services.intent_classifier import classify_intent, extract_order_id
from backend.services.order_verification import (
    extract_email,
    last_order_id_from_history,
    verification_enabled,
)

logger = get_logger(__name__)

# Intents where checking a specific order (status, refund, delivery date) is central to
# answering well - the action agent should attempt a lookup even without an explicit order ID
# in the message (in which case it reports back that an order ID is needed).
_ACTION_RELEVANT_INTENTS = {"refund", "delay", "cancellation", "wrong_item", "order_status"}


def orchestrator_node(state: SupportState) -> dict:
    message = state.get("working_message") or state["original_message"]

    intent = classify_intent(message)
    order_id = extract_order_id(message)
    if order_id is None and verification_enabled() and (
        state.get("customer_email") or extract_email(state["original_message"])
    ):
        # The customer is answering "please confirm the email on the order": the order ID was in an
        # earlier turn. Only done when verification is on and an email is present, so the normal
        # flow is unchanged.
        order_id = last_order_id_from_history(state.get("conversation_history"))

    needs_retrieval = intent != "general" and not state.get("ablation_disable_retrieval", False)
    needs_action = (
        intent in _ACTION_RELEVANT_INTENTS or order_id is not None
    ) and not state.get("ablation_disable_action", False)

    logger.info(
        "orchestrator_routed",
        intent=intent,
        order_id=order_id,
        needs_retrieval=needs_retrieval,
        needs_action=needs_action,
    )

    return {
        "intent": intent,
        "extracted_order_id": order_id,
        "needs_retrieval": needs_retrieval,
        "needs_action": needs_action,
    }
