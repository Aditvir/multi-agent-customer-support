"""
Conversation persistence (report FR-13: "maintain conversation history and logs").

Called from the API layer (backend/api/chat.py) after the graph finishes running, rather
than from inside a graph node - persistence is a side effect of handling a request, not
part of the agent reasoning pipeline itself, and keeping it out of the graph means the
graph (and all its tests) can run without a database connection at all.
"""
from __future__ import annotations

from backend.db.models import Conversation, Escalation, Message, MessageRole
from backend.db.session import SessionLocal

# How many prior turns (customer+agent pairs) to feed back into the LLM prompt. Bounded
# deliberately - unbounded history would grow the prompt (and cost/latency) without limit
# over a long conversation, and older turns matter less for maintaining short-term context
# than they do for the permanent audit record already covered by the full messages table.
DEFAULT_HISTORY_TURNS = 3


def get_or_create_conversation(session_id: str | None) -> Conversation:
    db = SessionLocal()
    try:
        if session_id:
            existing = db.query(Conversation).filter(Conversation.session_id == session_id).first()
            if existing:
                return existing
        conversation = Conversation(session_id=session_id) if session_id else Conversation()
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
        return conversation
    finally:
        db.close()


def get_recent_history(
    conversation_id: int, limit_turns: int = DEFAULT_HISTORY_TURNS
) -> list[dict[str, str]]:
    """Returns the last `limit_turns` customer/agent message pairs for this conversation,
    oldest first, as the response agent's prompt expects them. Called BEFORE the current
    turn is saved, so this never includes the message currently being answered - only what
    was actually said earlier in the same session (FR-1/FR-13's conversational-history
    intent; see backend/agents/response_agent.py for where this gets woven into the prompt).
    """
    db = SessionLocal()
    try:
        rows = (
            db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.id.desc())
            .limit(limit_turns * 2)  # each turn is one customer + one agent row
            .all()
        )
        rows.reverse()  # query above is newest-first; the prompt wants oldest-first
        return [
            {"role": "customer" if row.role == MessageRole.CUSTOMER else "agent", "text": row.original_text}
            for row in rows
        ]
    finally:
        db.close()


def save_turn(conversation_id: int, graph_result: dict) -> Message:
    """Persists the customer message and the agent's response as two Message rows, and
    opens an Escalation ticket if the response was escalated."""
    db = SessionLocal()
    try:
        customer_message = Message(
            conversation_id=conversation_id,
            role=MessageRole.CUSTOMER,
            original_text=graph_result["original_message"],
            detected_language=graph_result.get("detected_language"),
            translated_text=graph_result.get("working_message"),
            sentiment_label=graph_result.get("sentiment_label"),
            sentiment_score=graph_result.get("sentiment_score"),
            intent=graph_result.get("intent"),
        )
        db.add(customer_message)
        db.flush()  # assigns customer_message.id without committing yet

        agent_message = Message(
            conversation_id=conversation_id,
            role=MessageRole.AGENT,
            original_text=graph_result["response_text"],
            translated_text=graph_result.get("response_localized"),
            confidence_score=graph_result.get("confidence_score"),
            escalated=graph_result.get("escalated", False),
            llm_provider=graph_result.get("llm_provider"),
            llm_model=graph_result.get("llm_model"),
            latency_ms=graph_result.get("llm_latency_ms"),
        )
        db.add(agent_message)
        db.flush()

        if graph_result.get("escalated"):
            db.add(
                Escalation(
                    conversation_id=conversation_id,
                    message_id=agent_message.id,
                    reason=graph_result.get("escalation_reason") or "unspecified",
                )
            )

        db.commit()
        db.refresh(agent_message)
        return agent_message
    finally:
        db.close()
