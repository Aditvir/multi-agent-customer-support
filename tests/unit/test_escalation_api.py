"""
Tests for the human-agent escalation queue (backend/api/escalations.py).

Runs against an in-memory SQLite database so it needs neither Postgres nor Redis. Tickets are
created through the real conversation_store.save_turn(), the same code path production uses,
not by inserting rows by hand, so the tests also pin the assumption the API relies on: the
customer's message is stored immediately before the agent's reply.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from backend.api import escalations  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.db.session import Base  # noqa: E402
from backend.services import conversation_store  # noqa: E402

KEY = {"X-API-Key": "test-admin-key"}


def _turn(message: str, response: str, *, escalated: bool, reason: str | None = None, **extra) -> dict:
    return {
        "original_message": message, "working_message": message, "response_text": response,
        "response_localized": response, "detected_language": "en", "sentiment_label": "negative",
        "sentiment_score": -0.5, "intent": "refund", "confidence_score": 0.31 if escalated else 0.9,
        "escalated": escalated, "escalation_reason": reason, "llm_provider": "mock",
        "llm_model": "mock", "llm_latency_ms": 1.0, **extra,
    }


@pytest.fixture
def env(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    monkeypatch.setattr(escalations, "SessionLocal", session_factory)
    monkeypatch.setattr(conversation_store, "SessionLocal", session_factory)
    monkeypatch.setattr(settings, "api_key", "test-admin-key")

    app = FastAPI()
    app.include_router(escalations.router)
    yield TestClient(app)
    engine.dispose()


def _make_ticket(first_question="Where is my refund?", escalated_question="This is unacceptable, fix it now") -> int:
    """One conversation: a normal turn, then an escalated turn. Returns the conversation id."""
    conversation = conversation_store.get_or_create_conversation(None)
    conversation_store.save_turn(conversation.id, _turn(first_question, "It takes 5-7 days.", escalated=False))
    conversation_store.save_turn(
        conversation.id,
        _turn(escalated_question, "I'm unable to help with that.", escalated=True, reason="low_confidence_response"),
    )
    return conversation.id


class TestAuth:
    def test_503_when_no_api_key_is_configured(self, env, monkeypatch):
        monkeypatch.setattr(settings, "api_key", None)
        assert env.get("/api/admin/escalations", headers=KEY).status_code == 503

    def test_401_without_or_with_a_wrong_key(self, env):
        assert env.get("/api/admin/escalations").status_code == 401
        assert env.get("/api/admin/escalations", headers={"X-API-Key": "nope"}).status_code == 401

    def test_every_route_is_protected(self, env):
        assert env.get("/api/admin/escalations/1").status_code == 401
        assert env.patch("/api/admin/escalations/1", json={"status": "resolved"}).status_code == 401


class TestQueue:
    def test_empty_queue(self, env):
        assert env.get("/api/admin/escalations", headers=KEY).json() == []

    def test_ticket_shows_the_question_that_caused_it_and_the_reply(self, env):
        _make_ticket()
        tickets = env.get("/api/admin/escalations", headers=KEY).json()
        assert len(tickets) == 1
        t = tickets[0]
        assert t["status"] == "open" and t["resolved_at"] is None
        assert t["reason"] == "low_confidence_response"
        # the escalated turn's question, not the earlier turn's
        assert t["customer_message"] == "This is unacceptable, fix it now"
        assert t["agent_response"] == "I'm unable to help with that."
        assert t["intent"] == "refund" and t["sentiment_label"] == "negative"
        assert t["confidence_score"] == pytest.approx(0.31)
        assert t["session_id"]

    def test_non_escalated_turns_create_no_ticket(self, env):
        conversation = conversation_store.get_or_create_conversation(None)
        conversation_store.save_turn(conversation.id, _turn("hi", "hello", escalated=False))
        assert env.get("/api/admin/escalations", headers=KEY).json() == []

    def test_open_is_oldest_first_and_resolved_listing_is_newest_first(self, env):
        _make_ticket(escalated_question="first")
        _make_ticket(escalated_question="second")
        _make_ticket(escalated_question="third")
        open_order = [t["customer_message"] for t in env.get("/api/admin/escalations", headers=KEY).json()]
        assert open_order == ["first", "second", "third"]
        for ticket_id in (1, 2, 3):
            env.patch(f"/api/admin/escalations/{ticket_id}", headers=KEY, json={"status": "resolved"})
        resolved = [t["customer_message"] for t in
                    env.get("/api/admin/escalations?status=resolved", headers=KEY).json()]
        assert resolved == ["third", "second", "first"]

    def test_status_filter_and_limit(self, env):
        for q in ("a", "b", "c"):
            _make_ticket(escalated_question=q)
        env.patch("/api/admin/escalations/1", headers=KEY, json={"status": "resolved"})
        assert len(env.get("/api/admin/escalations?status=all", headers=KEY).json()) == 3
        assert len(env.get("/api/admin/escalations?status=open", headers=KEY).json()) == 2
        assert len(env.get("/api/admin/escalations?status=all&limit=2", headers=KEY).json()) == 2

    def test_invalid_parameters_are_rejected(self, env):
        assert env.get("/api/admin/escalations?status=bogus", headers=KEY).status_code == 422
        assert env.get("/api/admin/escalations?limit=0", headers=KEY).status_code == 422
        assert env.get("/api/admin/escalations?limit=201", headers=KEY).status_code == 422


class TestDetailAndResolution:
    def test_detail_includes_the_whole_conversation_in_order(self, env):
        _make_ticket(first_question="Where is my refund?")
        detail = env.get("/api/admin/escalations/1", headers=KEY).json()
        assert [(m["role"], m["text"]) for m in detail["transcript"]] == [
            ("customer", "Where is my refund?"),
            ("agent", "It takes 5-7 days."),
            ("customer", "This is unacceptable, fix it now"),
            ("agent", "I'm unable to help with that."),
        ]
        assert [m["escalated"] for m in detail["transcript"]] == [False, False, False, True]

    def test_resolve_then_reopen(self, env):
        _make_ticket()
        resolved = env.patch("/api/admin/escalations/1", headers=KEY, json={"status": "resolved"}).json()
        assert resolved["status"] == "resolved" and resolved["resolved_at"] is not None
        assert env.get("/api/admin/escalations", headers=KEY).json() == []        # gone from the open queue

        reopened = env.patch("/api/admin/escalations/1", headers=KEY, json={"status": "open"}).json()
        assert reopened["status"] == "open" and reopened["resolved_at"] is None
        assert len(env.get("/api/admin/escalations", headers=KEY).json()) == 1

    def test_unknown_ticket_is_404_for_read_and_update(self, env):
        assert env.get("/api/admin/escalations/999", headers=KEY).status_code == 404
        assert env.patch("/api/admin/escalations/999", headers=KEY, json={"status": "resolved"}).status_code == 404

    def test_bad_status_value_is_rejected(self, env):
        _make_ticket()
        assert env.patch("/api/admin/escalations/1", headers=KEY, json={"status": "deleted"}).status_code == 422
