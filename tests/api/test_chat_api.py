"""
API-level tests: exercise the real FastAPI app (including its lifespan startup, which
builds the retriever and agent graph) via TestClient, not just the graph directly.

Requires Postgres to be running and the knowledge base / order data to be seeded
(scripts/seed_db.py) - these are integration/API tests, not isolated unit tests.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:  # triggers lifespan startup/shutdown
        yield test_client


class TestHealthEndpoint:
    def test_health_returns_ok_after_startup(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["agent_graph_ready"] is True
        # Real dependency checks (backend/api/health.py), not just the in-memory graph flag -
        # Postgres and Redis are both actually running for this test (see module docstring).
        assert body["database"] == "ok"
        assert body["redis"] == "ok"


class TestChatEndpoint:
    def test_order_query_returns_grounded_response(self, client):
        response = client.post(
            "/api/chat",
            json={"message": "My package is delayed, can I get a refund? My order ID is ORD10007"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["intent"] == "refund"
        assert body["action_result"]["order_id"] == "ORD10007"
        assert "ORD10007" in body["response"]
        assert body["escalated"] is False
        assert body["detected_language"] == "en"
        assert body["session_id"]  # a session was created and returned

    def test_hindi_query_is_detected_translated_and_localized(self, client):
        response = client.post(
            "/api/chat",
            json={"message": "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है? मेरा ऑर्डर ORD10007 है"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["detected_language"] == "hi"
        assert body["intent"] == "refund"
        assert "ORD10007" in body["response"]
        assert body["response_localized"] != body["response"]

    def test_reusing_a_session_id_continues_the_same_conversation(self, client):
        first = client.post("/api/chat", json={"message": "hello"})
        session_id = first.json()["session_id"]

        second = client.post(
            "/api/chat", json={"message": "cancel my order ORD10099", "session_id": session_id}
        )
        assert second.status_code == 200
        assert second.json()["session_id"] == session_id

    def test_empty_message_is_rejected_with_422(self, client):
        response = client.post("/api/chat", json={"message": ""})
        assert response.status_code == 422  # pydantic min_length validation

    def test_missing_message_field_is_rejected_with_422(self, client):
        response = client.post("/api/chat", json={})
        assert response.status_code == 422

    def test_general_query_is_escalated(self, client):
        response = client.post("/api/chat", json={"message": "hello"})
        assert response.status_code == 200
        body = response.json()
        assert body["escalated"] is True
