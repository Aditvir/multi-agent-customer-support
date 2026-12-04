"""
Response Agent (report block diagram: "Context Fusion, Prompt Construction", feeding the
LLM Layer). Builds a grounded prompt from whatever the Retrieval and Action agents produced,
calls the configured LLMProvider, and returns the generated response plus generation
metadata (provider/model/latency/confidence hint) for downstream confidence scoring.
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.llm_provider import LLMProvider
from backend.core.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are a customer support agent for an Indian e-commerce platform.
Answer the customer's question using ONLY the policy information and order details provided
below. Be concise, empathetic, and specific. If the provided information doesn't cover the
question, say so honestly and offer to escalate rather than guessing.
Never invent an order status, refund amount, or delivery date that wasn't given to you.
If a previous conversation is shown below, use it to understand what the customer means -
for example, a short reply like "phone" may be answering a question you (the agent) asked
earlier. Do not treat the current message as if it's the start of a brand new conversation
when earlier turns are present."""

_NEGATIVE_SENTIMENT_INSTRUCTION = (
    "\n\nThe customer's message reads as frustrated or upset (negative sentiment detected). "
    "Open your response with a brief, genuine acknowledgment of their frustration before "
    "addressing their question - don't just launch into policy details."
)

# Asking a live LLM to answer directly in the customer's language gets genuinely fluent
# output (verified: natural, grammatically correct Hindi, not word-salad) at zero added
# latency - it's the same single generation call, not a second translation call afterward.
# This only works for providers that can actually follow a natural-language instruction
# (a real LLM); MockProvider's fixed templates can't, so backend/agents/localization_node.py
# independently checks whether the response actually came back in the target script rather
# than trusting this instruction was followed, and falls back to the existing dictionary/
# live-translation path when it wasn't - see that module for why. See docs/DECISIONS.md.
_RESPONSE_LANGUAGE_NAMES = {"hi": "Hindi"}


def _respond_in_language_instruction(language_code: str) -> str:
    name = _RESPONSE_LANGUAGE_NAMES[language_code]
    return (
        f"\n\nIMPORTANT: Respond entirely in natural, fluent {name} (native script). "
        f"Do not mix in English words or write in English."
    )


def _format_context(state: SupportState) -> str:
    parts = []

    docs = state.get("retrieved_documents") or []
    if docs:
        policy_lines = "\n".join(f"- {d['title']}: {d['content']}" for d in docs[:3])
        parts.append(f"Relevant policy information:\n{policy_lines}")

    order = state.get("action_result")
    if order:
        parts.append(
            "Order details:\n"
            f"- Order ID: {order['order_id']}\n"
            f"- Product: {order['product_name']}\n"
            f"- Status: {order['status']}\n"
            f"- Order date: {order['order_date']}\n"
            f"- Expected delivery: {order.get('expected_delivery_date') or 'N/A'}\n"
            f"- Refund eligible: {order['refund_eligible']}\n"
            f"- Refund status: {order['refund_status']}"
        )
    elif state.get("action_error") == "no_order_id_provided":
        parts.append(
            "No order ID was found in the customer's message. If their question depends on "
            "a specific order, politely ask them to share their order ID."
        )
    elif state.get("action_error") == "order_not_found":
        parts.append(
            f"The customer referenced order {state.get('extracted_order_id')}, but no such "
            "order exists in our records. Let them know and ask them to double-check the ID."
        )
    elif state.get("action_error") == "verification_required":
        parts.append(
            f"The customer is asking about order {state.get('extracted_order_id')}. To protect their "
            "privacy you must not reveal ANY detail about this order, including whether it exists, until "
            "they verify ownership. Ask them to reply with the email address used to place the order. "
            "Do not mention status, product, dates or refund information."
        )
    elif state.get("action_error") == "verification_failed":
        parts.append(
            f"The email the customer gave could not be verified for order {state.get('extracted_order_id')}. "
            "Do not reveal any detail about the order or say whether it exists. Tell them you could not "
            "verify it, ask them to check the email address and order ID, and offer to escalate to a "
            "human agent."
        )
    elif state.get("action_error") == "lookup_temporarily_unavailable":
        parts.append(
            "Our order lookup system is temporarily unavailable. Apologize for the "
            "inconvenience, let the customer know you cannot check their specific order "
            "right now, and offer to escalate or have them try again shortly. Do not say "
            "or imply that the order doesn't exist - this is a system issue, not a missing order."
        )

    return "\n\n".join(parts) if parts else "No additional context was retrieved for this query."


def _format_history(state: SupportState) -> str:
    history = state.get("conversation_history") or []
    if not history:
        return ""
    lines = [
        f"{'Customer' if turn['role'] == 'customer' else 'Agent'}: {turn['text']}"
        for turn in history
    ]
    return "Previous conversation in this session:\n" + "\n".join(lines) + "\n\n"


def make_response_node(llm_provider: LLMProvider):
    def response_node(state: SupportState) -> dict:
        message = state.get("working_message") or state["original_message"]
        context = _format_context(state)
        history_block = _format_history(state)
        user_prompt = f"{history_block}Customer message: {message}\n\n{context}"

        system_prompt = _SYSTEM_PROMPT
        sentiment_applied = False
        if (
            state.get("sentiment_label") == "negative"
            and not state.get("ablation_disable_sentiment_prompt", False)
        ):
            system_prompt += _NEGATIVE_SENTIMENT_INSTRUCTION
            sentiment_applied = True

        detected_language = state.get("detected_language", "en")
        if detected_language in _RESPONSE_LANGUAGE_NAMES:
            system_prompt += _respond_in_language_instruction(detected_language)

        result = llm_provider.generate(system_prompt, user_prompt)

        logger.info(
            "response_agent_completed",
            provider=result.provider,
            model=result.model,
            latency_ms=round(result.latency_ms, 2),
            sentiment_instruction_applied=sentiment_applied,
        )

        return {
            "response_text": result.text,
            "llm_provider": result.provider,
            "llm_model": result.model,
            "llm_latency_ms": result.latency_ms,
            "llm_confidence_hint": result.raw_confidence_hint,
            "llm_fallback": result.provider if result.metadata.get("fallback_used") else None,
        }

    return response_node
