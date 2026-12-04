"""POST /api/chat - runs a customer message through the full multi-agent pipeline."""
from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Request
from sqlalchemy.exc import OperationalError

from backend.core.logging import get_logger
from backend.core.metrics import REQUEST_LATENCY_SECONDS, record_chat_request
from backend.core.rate_limit import enforce_chat_rate_limit
from backend.core.security import optional_api_key
from backend.schemas.chat import ChatRequest, ChatResponse
from backend.services.conversation_store import get_or_create_conversation, get_recent_history, save_turn

logger = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(optional_api_key), Depends(enforce_chat_rate_limit)],
)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    start = time.perf_counter()
    app_graph = request.app.state.support_graph

    # Persistence failures are logged but never cost the customer their answer: the graph
    # has already computed a real response by this point, and NFR-9 ("tolerate failures
    # without complete shutdown") means a transient DB issue during the save step shouldn't
    # turn a successful interaction into a 500.
    session_id = payload.session_id
    conversation_id = None
    history: list[dict[str, str]] = []
    try:
        conversation = get_or_create_conversation(session_id)
        session_id = conversation.session_id
        conversation_id = conversation.id
        # Fetched BEFORE save_turn() runs below, so this is genuinely "what was said
        # before now" - not including the message this request is currently answering.
        history = get_recent_history(conversation_id)
    except OperationalError:
        logger.error("conversation_lookup_failed", exc_info=True)
        session_id = session_id or "unsaved-session"

    result = app_graph.invoke(
        {
            "original_message": payload.message,
            "conversation_history": history,
            "customer_email": payload.customer_email,
        }
    )

    if conversation_id is not None:
        try:
            save_turn(conversation_id, result)
        except OperationalError:
            logger.error("conversation_save_failed", exc_info=True)

    logger.info(
        "chat_request_handled",
        session_id=session_id,
        intent=result["intent"],
        detected_language=result["detected_language"],
        confidence=round(result["confidence_score"], 3),
        escalated=result["escalated"],
    )

    record_chat_request(result)
    REQUEST_LATENCY_SECONDS.observe(time.perf_counter() - start)

    return ChatResponse(
        response=result["response_text"],
        response_localized=result["response_localized"],
        detected_language=result["detected_language"],
        sentiment_label=result["sentiment_label"],
        intent=result["intent"],
        confidence_score=result["confidence_score"],
        escalated=result["escalated"],
        escalation_reason=result.get("escalation_reason"),
        retrieved_documents=[
            {"title": d["title"], "category": d["category"], "combined_score": d["combined_score"]}
            for d in result.get("retrieved_documents", [])
        ],
        action_result=result.get("action_result"),
        llm_provider=result["llm_provider"],
        llm_model=result["llm_model"],
        llm_latency_ms=result["llm_latency_ms"],
        session_id=session_id,
        guardrail_blocked=result.get("input_blocked", False),
    )
