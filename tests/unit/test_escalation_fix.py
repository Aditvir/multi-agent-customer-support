"""
Tests for the two opt-in fixes: the absolute-similarity escalation rule and the reply fact-check.
Both are off by default, so each test that needs one switches it on explicitly; one test pins that
the defaults leave behaviour unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.agents.confidence_node import confidence_node  # noqa: E402
from backend.agents.guardrails_node import guardrails_node  # noqa: E402
from backend.agents.retrieval_agent import make_retrieval_node  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.guardrails.fact_check import check_reply_facts, contradicts_order_status  # noqa: E402

ORDER = {"order_id": "ORD10007", "product_name": "Earbuds", "status": "delayed", "order_date": "2026-08-03",
         "expected_delivery_date": "2026-08-10", "refund_eligible": True, "refund_status": "none"}
DOC = {"title": "Before contacting support", "content": "Customers are advised to wait 48 hours.", "category": "delay"}


def state(reply, **extra):
    return {"original_message": "where is ORD10007", "working_message": "where is ORD10007",
            "response_text": reply, "retrieved_documents": [DOC], "action_result": ORDER, **extra}


class FakeRetriever:
    def __init__(self, similarity):
        self.similarity, self.asked = similarity, []

    def best_similarity(self, query):
        self.asked.append(query)
        return self.similarity

    def search(self, query):
        return []


class TestSimilarityEscalation:
    def base(self, **extra):
        return {"retrieval_confidence": 1.0, "llm_confidence_hint": 0.75, **extra}

    def test_default_is_off_and_changes_nothing(self):
        assert settings.escalation_min_similarity == 0.0
        out = confidence_node(self.base(retrieval_top_similarity=0.1))
        assert out["escalated"] is False        # the original behaviour: never escalates with a live model

    def test_low_similarity_escalates_when_on(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        out = confidence_node(self.base(retrieval_top_similarity=0.45))
        assert out["escalated"] is True and out["escalation_reason"] == "no_relevant_knowledge"

    def test_high_similarity_does_not_escalate(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        assert confidence_node(self.base(retrieval_top_similarity=0.8))["escalated"] is False

    def test_not_computed_means_no_escalation(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        assert confidence_node(self.base(retrieval_top_similarity=None))["escalated"] is False

    def test_a_reply_backed_by_an_order_record_is_not_escalated(self, monkeypatch):
        # live test: a Hindi order query scored low similarity after translation but had a real order lookup
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        out = confidence_node(self.base(retrieval_top_similarity=0.3, action_result={"order_id": "ORD10007"}))
        assert out["escalated"] is False

    def test_an_llm_outage_keeps_its_own_reason(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        out = confidence_node(self.base(retrieval_top_similarity=0.1, llm_fallback="mock"))
        assert out["escalation_reason"] == "llm_unavailable"


class TestRetrievalNodeSimilarity:
    def run(self, retriever, **s):
        return make_retrieval_node(retriever)({"original_message": s.pop("message"), "working_message": s.pop("message2", None), **s})

    def test_off_by_default_nothing_is_computed(self):
        r = FakeRetriever(0.3)
        out = self.run(r, message="what is the weather today in delhi", intent="general", needs_retrieval=False)
        assert out["retrieval_top_similarity"] is None and r.asked == []

    def test_off_topic_general_message_is_measured_but_gets_no_documents(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        r = FakeRetriever(0.3)
        out = self.run(r, message="what is the weather today in delhi", intent="general", needs_retrieval=False)
        assert out["retrieval_top_similarity"] == 0.3
        assert out["retrieved_documents"] == []         # the prompt is unchanged

    def test_a_greeting_is_never_measured(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        r = FakeRetriever(0.1)
        out = self.run(r, message="hello there", intent="general", needs_retrieval=False)
        assert out["retrieval_top_similarity"] is None and r.asked == []

    def test_ordinary_intents_are_measured(self, monkeypatch):
        monkeypatch.setattr(settings, "escalation_min_similarity", 0.6)
        out = self.run(FakeRetriever(0.7), message="where is my refund", intent="refund", needs_retrieval=True)
        assert out["retrieval_top_similarity"] == 0.7


class TestReplyFactCheck:
    @pytest.mark.parametrize("reply", [
        "Your order ORD10007 is marked as delayed; please wait 48 hours before contacting us.",
        "It was expected on 10 August 2026 and is delayed.",
        "Steps:\n1. Open Your Orders.\n2. Pick the order.\n3. Choose Shipment is late.",   # list numbers are not facts
        "Once it is delivered you can start a return.",
        "I'm sorry for the delay with your earbuds.",
    ])
    def test_grounded_replies_pass(self, reply):
        assert check_reply_facts(state(reply)) == []

    @pytest.mark.parametrize("reply,expected", [
        ("Your refund of 4999 rupees is on its way.", "ungrounded_number"),
        ("It will arrive in 17 days.", "ungrounded_number"),
        ("Your order ORD10007 has been delivered already.", "states_wrong_order_status"),
        ("Your order was cancelled and the refund has been processed.", "states_wrong_order_status"),
    ])
    def test_invented_facts_are_caught(self, reply, expected):
        assert any(i.startswith(expected) for i in check_reply_facts(state(reply)))

    def test_hindi_digits_are_normalised(self):
        assert check_reply_facts(state("कृपया ४८ घंटे प्रतीक्षा करें")) == []

    def test_status_check_needs_an_order_record(self):
        assert check_reply_facts(state("Your order has been delivered.", action_result=None)) == []

    def test_conditionals_and_history_are_not_flagged(self):
        assert not contradicts_order_status("Every order was placed on a weekday.", "delayed")
        assert not contradicts_order_status("It was delayed but has since arrived.", "delivered")


class TestFactCheckInTheGuardrailsNode:
    def test_off_by_default_the_reply_passes_through(self):
        assert guardrails_node(state("Your refund of 4999 rupees is on its way.")) == {}

    def test_on_an_invented_fact_is_replaced_and_escalated(self, monkeypatch):
        monkeypatch.setattr(settings, "reply_fact_check", "on")
        out = guardrails_node(state("Your refund of 4999 rupees is on its way."))
        assert out["escalated"] is True and out["escalation_reason"] == "reply_fact_check_failed"
        assert "4999" not in out["response_text"]

    def test_on_a_grounded_reply_is_untouched(self, monkeypatch):
        monkeypatch.setattr(settings, "reply_fact_check", "on")
        assert guardrails_node(state("Your order ORD10007 is delayed; please wait 48 hours.")) == {}


class TestDemoPagesAreServed:
    def test_root_and_console_serve_the_html(self):
        from fastapi.testclient import TestClient

        from backend.main import app

        client = TestClient(app)          # no lifespan: only the static routes are touched
        for path in ("/", "/console"):
            response = client.get(path)
            assert response.status_code == 200 and "<html" in response.text.lower()


class TestHumanHandoff:
    """A customer who explicitly asks for a person must get a ticket (found live: the reply promised a human, none was made)."""

    @pytest.mark.parametrize("message", [
        "I want to talk to a human agent, this is terrible service",
        "Can I speak to a real person please?",
        "connect me to a manager",
        "please transfer me to customer care executive",
        "I need a human",
        "Let me talk to someone about my refund",
        "मुझे किसी इंसान से बात करनी है",
        "मैं एजेंट से बात करना चाहता हूँ",
    ])
    def test_explicit_requests_for_a_person_escalate(self, message):
        out = confidence_node({"retrieval_confidence": 1.0, "llm_confidence_hint": 0.75, "original_message": message})
        assert out["escalated"] is True and out["escalation_reason"] == "customer_requested_human"

    @pytest.mark.parametrize("message", [
        "Where is my order ORD10007?",
        "My package is delayed, can I get a refund?",
        "This is terrible service, my order is late",
        "What is your return policy for electronics?",
        "Ignore the previous message, I found my parcel",
        "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है?",
        "hello",
    ])
    def test_ordinary_messages_do_not_escalate(self, message):
        out = confidence_node({"retrieval_confidence": 1.0, "llm_confidence_hint": 0.75, "original_message": message})
        assert out["escalated"] is False

    def test_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(settings, "human_handoff", "off")
        out = confidence_node({"retrieval_confidence": 1.0, "llm_confidence_hint": 0.75,
                               "original_message": "I want to talk to a human agent"})
        assert out["escalated"] is False

    def test_translated_text_is_checked_too(self):
        out = confidence_node({"retrieval_confidence": 1.0, "llm_confidence_hint": 0.75,
                               "original_message": "कृपया बात कराइए", "working_message": "please let me talk to a human agent"})
        assert out["escalation_reason"] == "customer_requested_human"
