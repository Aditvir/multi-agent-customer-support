"""
Human-agent escalation queue.

The pipeline escalates low-confidence or guardrail-failed responses (FR-12) by writing an
`escalations` row (backend/services/conversation_store.save_turn). Until now nothing could
read those rows: a "handoff to a human" ended at a database table. These endpoints are the
human side of that handoff: list the queue, read the full conversation behind a ticket, and
mark it resolved.

Gated by require_api_key like the knowledge-base admin API: ticket contents are customer
conversations, so this surface is secure-by-default (503 until API_KEY is configured).
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.core.logging import get_logger
from backend.core.security import require_api_key
from backend.db.models import Conversation, Escalation, EscalationStatus, Message, MessageRole, _utcnow
from backend.db.session import SessionLocal
from backend.schemas.escalations import (
    EscalationDetail,
    EscalationSummary,
    EscalationUpdate,
    TranscriptMessage,
)

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/admin/escalations",
    tags=["admin"],
    dependencies=[Depends(require_api_key)],
)


def _summary(db, escalation: Escalation) -> dict:
    agent_message = db.get(Message, escalation.message_id)
    conversation = db.get(Conversation, escalation.conversation_id)
    # save_turn() writes the customer's message immediately before the agent's reply, so the
    # question that triggered this ticket is the latest customer message before that reply.
    customer_message = (
        db.query(Message)
        .filter(
            Message.conversation_id == escalation.conversation_id,
            Message.role == MessageRole.CUSTOMER,
            Message.id < escalation.message_id,
        )
        .order_by(Message.id.desc())
        .first()
    )
    return {
        "id": escalation.id,
        "status": escalation.status.value,
        "reason": escalation.reason,
        "created_at": escalation.created_at,
        "resolved_at": escalation.resolved_at,
        "conversation_id": escalation.conversation_id,
        "session_id": conversation.session_id if conversation else "",
        "customer_message": customer_message.original_text if customer_message else None,
        "agent_response": agent_message.original_text if agent_message else "",
        "detected_language": customer_message.detected_language if customer_message else None,
        "intent": customer_message.intent if customer_message else None,
        "sentiment_label": customer_message.sentiment_label if customer_message else None,
        "confidence_score": agent_message.confidence_score if agent_message else None,
    }


@router.get("", response_model=list[EscalationSummary])
def list_escalations(
    status: Literal["open", "resolved", "all"] = "open",
    limit: int = Query(50, ge=1, le=200),
) -> list[dict]:
    """Open tickets are returned oldest first (the customer who has waited longest is at the
    top of the queue); resolved and all-status listings are newest first."""
    db = SessionLocal()
    try:
        query = db.query(Escalation)
        if status != "all":
            query = query.filter(Escalation.status == EscalationStatus(status))
        query = query.order_by(Escalation.id.asc() if status == "open" else Escalation.id.desc())
        return [_summary(db, e) for e in query.limit(limit).all()]
    finally:
        db.close()


@router.get("/{escalation_id}", response_model=EscalationDetail)
def get_escalation(escalation_id: int) -> dict:
    db = SessionLocal()
    try:
        escalation = db.get(Escalation, escalation_id)
        if escalation is None:
            raise HTTPException(status_code=404, detail="Escalation not found.")
        messages = (
            db.query(Message)
            .filter(Message.conversation_id == escalation.conversation_id)
            .order_by(Message.id.asc())
            .all()
        )
        return {
            **_summary(db, escalation),
            "transcript": [
                TranscriptMessage(
                    id=m.id, role=m.role.value, text=m.original_text,
                    created_at=m.created_at, escalated=bool(m.escalated),
                )
                for m in messages
            ],
        }
    finally:
        db.close()


@router.patch("/{escalation_id}", response_model=EscalationSummary)
def update_escalation(escalation_id: int, payload: EscalationUpdate) -> dict:
    """Resolve a ticket, or reopen one that was closed by mistake."""
    db = SessionLocal()
    try:
        escalation = db.get(Escalation, escalation_id)
        if escalation is None:
            raise HTTPException(status_code=404, detail="Escalation not found.")
        escalation.status = EscalationStatus(payload.status)
        escalation.resolved_at = _utcnow() if payload.status == "resolved" else None
        db.commit()
        db.refresh(escalation)
        logger.info("escalation_status_changed", escalation_id=escalation_id, status=payload.status)
        return _summary(db, escalation)
    finally:
        db.close()
