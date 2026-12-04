"""Schemas for the human-agent escalation queue (backend/api/escalations.py)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class EscalationSummary(BaseModel):
    id: int
    status: Literal["open", "resolved"]
    reason: str
    created_at: datetime
    resolved_at: datetime | None
    conversation_id: int
    session_id: str
    # What the customer asked, and what the system replied before it handed the case over.
    customer_message: str | None
    agent_response: str
    detected_language: str | None
    intent: str | None
    sentiment_label: str | None
    confidence_score: float | None


class TranscriptMessage(BaseModel):
    id: int
    role: Literal["customer", "agent", "system"]
    text: str
    created_at: datetime
    escalated: bool


class EscalationDetail(EscalationSummary):
    transcript: list[TranscriptMessage]


class EscalationUpdate(BaseModel):
    status: Literal["open", "resolved"]
