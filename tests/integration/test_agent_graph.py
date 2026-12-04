"""
Integration tests for the compiled LangGraph agent pipeline.

Run against the real (small) knowledge base and real (seeded) order data - these are
integration tests, not unit tests, and require Postgres to be up and scripts/seed_db.py +
scripts/build_index.py to have already been run.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.core.llm_provider import get_llm_provider  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402


@pytest.fixture(scope="module")
def app_graph():
    documents = load_active_documents()
    retriever = HybridRetriever()
    retriever.build(documents)
    llm = get_llm_provider("mock")
    return build_support_graph(retriever, llm)


class TestAgentGraph:
    def test_order_specific_query_grounds_response_in_real_order_data(self, app_graph):
        """Regression test for the bug where MockProvider ignored the action agent's
        context entirely and returned a generic template even with full order data
        available."""
        result = app_graph.invoke(
            {"original_message": "My package is delayed, can I get a refund? My order ID is ORD10007"}
        )
        assert result["intent"] == "refund"
        assert result["action_result"] is not None
        assert result["action_result"]["order_id"] == "ORD10007"
        # the response must actually mention the real order ID and status, not just a
        # generic refund policy blurb
        assert "ORD10007" in result["response_text"]
        assert "delayed" in result["response_text"].lower()

    def test_response_matches_customer_intent_not_retrieved_context_keywords(self, app_graph):
        """Regression test for the bug where template selection scanned the entire prompt
        (including retrieved KB context) instead of just the customer's message, causing a
        cancellation-intent query to receive a refund-template response because a retrieved
        document happened to mention 'refund'."""
        result = app_graph.invoke(
            {"original_message": "How do I cancel an order before it ships?"}
        )
        assert result["intent"] == "cancellation"
        assert "cancel" in result["response_text"].lower()
        assert "refund" not in result["response_text"].lower().split("could you")[0]

    def test_nonexistent_order_is_reported_not_fabricated(self, app_graph):
        result = app_graph.invoke({"original_message": "I want to cancel my order ORD10099"})
        assert result["action_error"] == "order_not_found"
        assert result["action_result"] is None
        # must not claim to have found order data it doesn't have
        assert "eligible" not in result["response_text"].lower()

    def test_low_confidence_general_query_is_escalated(self, app_graph):
        result = app_graph.invoke({"original_message": "hello"})
        assert result["intent"] == "general"
        assert result["escalated"] is True
        assert result["confidence_score"] < 0.55

    def test_high_confidence_grounded_query_is_not_escalated(self, app_graph):
        result = app_graph.invoke(
            {"original_message": "My package is delayed, can I get a refund? My order ID is ORD10007"}
        )
        assert result["escalated"] is False
        assert result["confidence_score"] >= 0.55

    def test_retrieval_and_action_agents_both_ran_in_parallel_and_fanned_in(self, app_graph):
        """Confirms the fan-out/fan-in graph topology actually works: both parallel
        branches' outputs are present in the state response_agent received."""
        result = app_graph.invoke(
            {"original_message": "My package is delayed, can I get a refund? My order ID is ORD10007"}
        )
        assert len(result["retrieved_documents"]) > 0  # retrieval_agent branch ran
        assert result["action_result"] is not None  # action_agent branch ran
        # response_agent's output proves it received both
        assert "ORD10007" in result["response_text"]

    def test_full_hindi_demo_scenario_end_to_end(self, app_graph):
        """The project PPT's flagship demo scenario: a Hindi query about a delayed order's
        refund eligibility should flow through language detection, translation, intent
        classification, order lookup, grounded response generation, guardrails, and
        response localization back to Hindi - all in one graph invocation."""
        demo_message = "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है? मेरा ऑर्डर ORD10007 है"
        result = app_graph.invoke({"original_message": demo_message})

        assert result["detected_language"] == "hi"
        assert "delayed" in result["working_message"].lower()
        assert result["sentiment_label"] == "negative"
        assert result["intent"] == "refund"
        assert result["extracted_order_id"] == "ORD10007"
        assert result["action_result"]["status"] == "delayed"
        assert "ORD10007" in result["response_text"]
        assert result["response_localized"] != ""
        assert result["response_localized"] != result["response_text"]  # was actually translated
        assert result["confidence_score"] >= 0.55
        assert result["escalated"] is False
