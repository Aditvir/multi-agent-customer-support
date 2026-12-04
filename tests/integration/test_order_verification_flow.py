"""
End-to-end order verification against the real database and the real graph: ORD10007 is seeded as
Rohan Verma's delayed Wireless Bluetooth Earbuds order (rohan.verma@example.com).

Requires Postgres with scripts/seed_db.py applied (same as tests/integration/test_agent_graph.py).
Checks what actually reaches the customer: a reply that merely *looks* privacy-preserving in a unit
test could still leak through the real pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.core.llm_provider import get_llm_provider  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402

OWNER = "rohan.verma@example.com"
SECRETS = ("wireless", "earbuds", "delayed", "2026-08", "refund eligible", "refund-eligible")


@pytest.fixture(scope="module")
def graph():
    retriever = HybridRetriever()
    retriever.build(load_active_documents())
    return build_support_graph(retriever, get_llm_provider("mock"))


@pytest.fixture(autouse=True)
def verification_on(monkeypatch):
    monkeypatch.setattr(settings, "order_verification", "email")


def leaked(result) -> list[str]:
    text = result["response_text"].lower()
    return [s for s in SECRETS if s in text]


class TestVerificationEndToEnd:
    def test_no_email_nothing_is_disclosed(self, graph):
        result = graph.invoke({"original_message": "Where is my order ORD10007?"})
        assert result["action_error"] == "verification_required" and result["action_result"] is None
        assert leaked(result) == []
        assert "email" in result["response_text"].lower()

    def test_wrong_email_nothing_is_disclosed(self, graph):
        result = graph.invoke({"original_message": "Where is ORD10007? my email is mallory@example.com"})
        assert result["action_error"] == "verification_failed" and result["action_result"] is None
        assert leaked(result) == []

    def test_correct_email_in_the_message_discloses_the_order(self, graph):
        result = graph.invoke({"original_message": f"Where is ORD10007? my email is {OWNER}"})
        assert result["action_result"]["order_id"] == "ORD10007"
        assert "ORD10007" in result["response_text"] and "delayed" in result["response_text"].lower()

    def test_correct_email_in_the_request_field_discloses_the_order(self, graph):
        result = graph.invoke({"original_message": "Where is my order ORD10007?", "customer_email": OWNER})
        assert result["action_result"]["product_name"] == "Wireless Bluetooth Earbuds"

    def test_the_two_turn_flow_recovers_the_order_id_from_history(self, graph):
        history = [{"role": "customer", "text": "Where is my order ORD10007?"},
                   {"role": "agent", "text": "To protect your privacy, please confirm the email on the order."}]
        result = graph.invoke({"original_message": f"it's {OWNER}", "conversation_history": history})
        assert result["extracted_order_id"] == "ORD10007"
        assert result["action_result"]["order_id"] == "ORD10007"

    def test_a_real_order_with_the_wrong_email_and_a_missing_order_get_the_same_reply(self, graph):
        """The enumeration check, through the whole pipeline: an attacker sweeping order IDs must not
        be able to tell the existing ones from the rest."""
        real = graph.invoke({"original_message": "Where is ORD10007?", "customer_email": "x@example.com"})
        missing = graph.invoke({"original_message": "Where is ORD10099?", "customer_email": "x@example.com"})
        assert real["action_error"] == missing["action_error"] == "verification_failed"
        assert real["response_text"] == missing["response_text"]
        asked_real = graph.invoke({"original_message": "Where is ORD10007?"})
        asked_missing = graph.invoke({"original_message": "Where is ORD10099?"})
        assert asked_real["response_text"] == asked_missing["response_text"]

    def test_the_owner_email_never_appears_in_the_graph_result(self, graph):
        result = graph.invoke({"original_message": "Where is ORD10007?", "customer_email": OWNER})
        assert OWNER not in str(result["action_result"])

    def test_questions_that_involve_no_order_are_unaffected(self, graph):
        result = graph.invoke({"original_message": "How long is the return window for loyalty members?"})
        assert result["action_error"] is None and result["escalated"] is False


class TestVerificationOffKeepsTheDemoWorking:
    def test_the_open_demo_contract_is_unchanged(self, graph, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "off")
        result = graph.invoke({"original_message": "My package is delayed, can I get a refund? My order ID is ORD10007"})
        assert result["action_result"]["order_id"] == "ORD10007" and "ORD10007" in result["response_text"]
