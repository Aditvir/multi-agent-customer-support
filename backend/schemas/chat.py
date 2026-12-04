"""Request/response schemas for POST /api/chat."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None, description="Existing conversation session ID. Omit to start a new one."
    )
    customer_email: str | None = Field(
        default=None, max_length=254,
        description="Email on the order, used when ORDER_VERIFICATION=email. May instead be written in the message.",
    )


class RetrievedDocumentOut(BaseModel):
    title: str
    category: str
    combined_score: float


class OrderOut(BaseModel):
    order_id: str
    product_name: str
    status: str
    order_date: str
    expected_delivery_date: str | None
    refund_eligible: bool
    refund_status: str


class ChatResponse(BaseModel):
    response: str
    response_localized: str
    detected_language: str
    sentiment_label: str
    intent: str
    confidence_score: float
    escalated: bool
    escalation_reason: str | None
    retrieved_documents: list[RetrievedDocumentOut]
    action_result: OrderOut | None
    llm_provider: str
    llm_model: str
    llm_latency_ms: float
    session_id: str
    # True when the input guardrails stopped the message before it reached the model.
    guardrail_blocked: bool = False
