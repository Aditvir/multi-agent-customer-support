"""
Unit tests for order-ownership verification (backend/services/order_verification.py and its use in
the orchestrator, action agent and response prompt). No database: the lookup functions are replaced
with recorders, so these tests also prove WHEN the database is and is not consulted.

The two properties that matter most are pinned explicitly:
  - verification is asked for BEFORE anything is looked up, and
  - a non-existent order and an existing order with the wrong email are indistinguishable.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.agents import action_agent  # noqa: E402
from backend.agents.orchestrator import orchestrator_node  # noqa: E402
from backend.agents.response_agent import _format_context  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.core.llm_provider import MockProvider  # noqa: E402
from backend.services import order_verification as ov  # noqa: E402
from backend.services.order_lookup import OrderLookupUnavailable  # noqa: E402

ORDER = {"order_id": "ORD10007", "product_name": "Wireless Bluetooth Earbuds", "status": "delayed",
         "order_date": "2026-08-03", "expected_delivery_date": "2026-08-10", "refund_eligible": True,
         "refund_status": "none", "amount_inr": 1499.0}
OWNER = "rohan.verma@example.com"


@pytest.fixture
def db(monkeypatch):
    """Replaces the two database functions the action agent uses; records every call."""
    calls = {"verify": [], "lookup": []}

    def verify(order_id, email):
        calls["verify"].append((order_id, email))
        return order_id == "ORD10007" and email.lower() == OWNER

    def lookup(order_id):
        calls["lookup"].append(order_id)
        return dict(ORDER) if order_id == "ORD10007" else None

    monkeypatch.setattr(action_agent, "verify_order_owner", verify)
    monkeypatch.setattr(action_agent, "lookup_order", lookup)
    return calls


def state(message="where is ORD10007?", **extra):
    return {"original_message": message, "needs_action": True, "extracted_order_id": "ORD10007", **extra}


class TestHelpers:
    @pytest.mark.parametrize("text,expected", [
        ("my email is Rohan.Verma@Example.com thanks", "rohan.verma@example.com"),
        ("it's a+b@sub.example.co.in.", "a+b@sub.example.co.in"),
        ("no email here, just ORD10007", None),
        ("", None),
        (None, None),
    ])
    def test_extract_email(self, text, expected):
        assert ov.extract_email(text) == expected

    def test_last_order_id_comes_from_the_customer_not_the_agent(self):
        history = [{"role": "customer", "text": "where is ORD10007?"},
                   {"role": "agent", "text": "I found ORD10099 in our notes"}]
        assert ov.last_order_id_from_history(history) == "ORD10007"

    def test_most_recent_customer_order_id_wins(self):
        history = [{"role": "customer", "text": "ORD10001"}, {"role": "agent", "text": "ok"},
                   {"role": "customer", "text": "sorry, I meant ORD10002"}]
        assert ov.last_order_id_from_history(history) == "ORD10002"

    def test_no_history(self):
        assert ov.last_order_id_from_history(None) is None
        assert ov.last_order_id_from_history([]) is None


class TestActionAgentWithVerificationOff:
    def test_behaves_exactly_as_before_and_never_verifies(self, db, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "off")
        result = action_agent.action_node(state())
        assert result["action_result"]["order_id"] == "ORD10007" and result["action_error"] is None
        assert db["verify"] == []


class TestActionAgentWithVerificationOn:
    @pytest.fixture(autouse=True)
    def enable(self, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "email")

    def test_asks_for_verification_before_looking_anything_up(self, db):
        result = action_agent.action_node(state())
        assert result == {"action_result": None, "action_error": "verification_required"}
        assert db["verify"] == [] and db["lookup"] == []      # the database was not touched

    def test_correct_email_in_the_request_field_discloses_the_order(self, db):
        result = action_agent.action_node(state(customer_email=OWNER))
        assert result["action_result"]["product_name"] == "Wireless Bluetooth Earbuds"

    def test_correct_email_written_in_the_message_works_and_is_case_insensitive(self, db):
        result = action_agent.action_node(state("it's ROHAN.VERMA@Example.com"))
        assert result["action_result"]["order_id"] == "ORD10007"

    def test_wrong_email_is_refused_and_the_order_is_never_loaded(self, db):
        result = action_agent.action_node(state(customer_email="someone.else@example.com"))
        assert result == {"action_result": None, "action_error": "verification_failed"}
        assert db["lookup"] == []

    def test_nonexistent_order_and_wrong_email_are_indistinguishable(self, db):
        """If these differed, the bot would reveal which order IDs exist."""
        wrong_email_on_real_order = action_agent.action_node(state(customer_email="x@example.com"))
        nonexistent_order = action_agent.action_node(
            state(extracted_order_id="ORD99999", customer_email="x@example.com"))
        asked_for_nonexistent = action_agent.action_node(state(extracted_order_id="ORD99999"))
        asked_for_real = action_agent.action_node(state())
        assert wrong_email_on_real_order == nonexistent_order
        assert asked_for_nonexistent == asked_for_real          # same ask, whether or not it exists

    def test_database_outage_is_reported_as_an_outage_not_a_failed_verification(self, monkeypatch):
        def boom(*args):
            raise OrderLookupUnavailable("down")

        monkeypatch.setattr(action_agent, "verify_order_owner", boom)
        result = action_agent.action_node(state(customer_email=OWNER))
        assert result["action_error"] == "lookup_temporarily_unavailable"

    def test_missing_order_id_is_still_asked_for_first(self, db):
        result = action_agent.action_node({"original_message": "where is my order", "needs_action": True})
        assert result["action_error"] == "no_order_id_provided"


class TestOrchestratorRecoversTheOrderIdFromEarlierTurns:
    HISTORY = [{"role": "customer", "text": "Where is my order ORD10007?"},
               {"role": "agent", "text": "Please confirm the email on the order."}]

    def reply_state(self, **extra):
        return {"original_message": f"it's {OWNER}", "conversation_history": self.HISTORY, **extra}

    def test_on_and_email_present_the_id_is_recovered_and_the_action_agent_runs(self, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "email")
        out = orchestrator_node(self.reply_state())
        assert out["extracted_order_id"] == "ORD10007" and out["needs_action"] is True

    def test_off_the_flow_is_unchanged(self, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "off")
        assert orchestrator_node(self.reply_state())["extracted_order_id"] is None

    def test_no_email_in_the_message_means_no_recovery(self, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "email")
        out = orchestrator_node({"original_message": "thanks", "conversation_history": self.HISTORY})
        assert out["extracted_order_id"] is None


class TestPromptsAndReplies:
    def test_verification_required_prompt_forbids_revealing_anything(self):
        text = _format_context({"action_error": "verification_required", "extracted_order_id": "ORD10007"})
        assert "must not reveal ANY detail" in text and "email address used to place the order" in text
        assert "Wireless" not in text                      # no order data can have reached the prompt

    def test_verification_failed_prompt_does_not_confirm_the_order_exists(self):
        text = _format_context({"action_error": "verification_failed", "extracted_order_id": "ORD10007"})
        assert "could not be verified" in text and "or say whether it exists" in text

    @pytest.mark.parametrize("error", ["verification_required", "verification_failed"])
    def test_mock_reply_discloses_no_order_detail(self, error):
        prompt = _format_context({"action_error": error, "extracted_order_id": "ORD10007"})
        reply = MockProvider().generate("sys", f"Customer message: where is ORD10007?\n\n{prompt}").text.lower()
        for secret in ("wireless", "earbuds", "delayed", "2026-08", "refund-eligible", "status"):
            assert secret not in reply
        assert "email" in reply
