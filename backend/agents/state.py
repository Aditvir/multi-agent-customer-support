"""
Shared state schema for the multi-agent LangGraph (report FR-7: "orchestrator agent shall
route tasks to specialized agents").

Fields are grouped by which pipeline stage populates them. Language/sentiment fields exist
here now but are populated by services wired in on Day 4 (backend/services/language.py,
sentiment.py) - `working_message` defaults to the original message until then, so every
downstream node can already depend on it existing.
"""
from __future__ import annotations

from typing import Any, TypedDict


class SupportState(TypedDict, total=False):
    # --- input ---
    original_message: str
    # Email the customer supplied to prove they own the order (ORDER_VERIFICATION=email). Optional:
    # it may also be found in the message text itself.
    customer_email: str | None
    conversation_id: int | None
    session_id: str | None
    # Prior turns in this session, oldest first, as [{"role": "customer"/"agent", "text": ...}].
    # Populated by the API layer (backend/api/chat.py) before graph.invoke(), from
    # conversation_store.get_recent_history() - NOT by a graph node, since it depends on a
    # DB read that predates this request's own turn even existing yet.
    conversation_history: list[dict[str, str]]

    # --- input guardrails (first node; see backend/agents/input_guardrails_node.py) ---
    input_blocked: bool
    input_guardrail_issues: list[str]

    # --- language / sentiment (Day 4) ---
    detected_language: str
    working_message: str  # English-normalized text that agents actually operate on
    sentiment_label: str
    sentiment_score: float

    # --- orchestrator output ---
    intent: str
    extracted_order_id: str | None
    needs_retrieval: bool
    needs_action: bool

    # --- ablation overrides (evaluation/ablation.py) ---
    # When set, these force a component off regardless of what the orchestrator would
    # normally decide, so the evaluation harness can measure each component's contribution
    # without maintaining separate graph definitions per variant.
    ablation_disable_retrieval: bool
    ablation_disable_action: bool
    ablation_disable_sentiment_prompt: bool

    # --- retrieval agent output ---
    retrieved_documents: list[dict[str, Any]]
    retrieval_confidence: float | None
    # raw cosine similarity of the best document (absolute, unlike retrieval_confidence); None when not computed
    retrieval_top_similarity: float | None

    # --- action agent output ---
    action_result: dict[str, Any] | None
    action_error: str | None

    # --- response agent output ---
    response_text: str
    response_localized: str
    llm_provider: str
    llm_model: str
    llm_latency_ms: float
    llm_confidence_hint: float | None
    # Set when the primary LLM call failed and a fallback answered: the fallback's provider name
    # ("mock" or a model). A "mock" answer is escalated to a human (confidence_node).
    llm_fallback: str | None

    # --- confidence / escalation ---
    confidence_score: float
    escalated: bool
    escalation_reason: str | None
