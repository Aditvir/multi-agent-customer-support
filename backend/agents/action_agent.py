"""
Action Agent (report block diagram: "FastAPI Calls, Order Status, Refund Check").

Looks up the extracted order ID via backend/services/order_lookup.py. If the orchestrator
flagged this as action-relevant but no order ID was found in the message, that's reported
back as `action_error` rather than silently skipped - the Response Agent uses this to ask
the customer for their order ID instead of guessing.
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.logging import get_logger
from backend.services.order_lookup import OrderLookupUnavailable, lookup_order, verify_order_owner
from backend.services.order_verification import extract_email, verification_enabled

logger = get_logger(__name__)


def action_node(state: SupportState) -> dict:
    if not state.get("needs_action"):
        return {"action_result": None, "action_error": None}

    order_id = state.get("extracted_order_id")
    if not order_id:
        logger.info("action_agent_skipped_no_order_id")
        return {"action_result": None, "action_error": "no_order_id_provided"}

    if verification_enabled():
        # Ask for verification BEFORE looking anything up, and give a non-existent order and a
        # wrong email the same outcome, so this cannot be used to discover which order IDs exist.
        email = state.get("customer_email") or extract_email(state.get("original_message"))
        if not email:
            logger.info("action_agent_verification_required", order_id=order_id)
            return {"action_result": None, "action_error": "verification_required"}
        try:
            owner_matches = verify_order_owner(order_id, email)
        except OrderLookupUnavailable:
            logger.warning("action_agent_lookup_unavailable", order_id=order_id)
            return {"action_result": None, "action_error": "lookup_temporarily_unavailable"}
        if not owner_matches:
            logger.info("action_agent_verification_failed", order_id=order_id)
            return {"action_result": None, "action_error": "verification_failed"}

    try:
        order = lookup_order(order_id)
    except OrderLookupUnavailable:
        logger.warning("action_agent_lookup_unavailable", order_id=order_id)
        return {"action_result": None, "action_error": "lookup_temporarily_unavailable"}

    if order is None:
        logger.info("action_agent_order_not_found", order_id=order_id)
        return {"action_result": None, "action_error": "order_not_found"}

    logger.info("action_agent_completed", order_id=order_id, status=order["status"])
    return {"action_result": order, "action_error": None}
