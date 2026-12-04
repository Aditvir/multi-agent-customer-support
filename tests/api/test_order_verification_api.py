"""
API-level test of order verification through POST /api/chat on the real app (lifespan, Postgres,
Redis). Requires the same services as tests/api/test_chat_api.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.core.config import settings  # noqa: E402
from backend.main import app  # noqa: E402

OWNER = "rohan.verma@example.com"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def verification_on(monkeypatch):
    monkeypatch.setattr(settings, "order_verification", "email")


class TestChatEndpointVerification:
    def test_without_an_email_the_response_carries_no_order_data(self, client, verification_on):
        body = client.post("/api/chat", json={"message": "Where is my order ORD10007?"}).json()
        assert body["action_result"] is None
        assert "wireless" not in body["response"].lower() and "delayed" not in body["response"].lower()
        assert "email" in body["response"].lower()

    def test_customer_email_field_unlocks_the_order(self, client, verification_on):
        body = client.post("/api/chat", json={"message": "Where is my order ORD10007?", "customer_email": OWNER}).json()
        assert body["action_result"]["order_id"] == "ORD10007"

    def test_wrong_customer_email_field_is_refused(self, client, verification_on):
        body = client.post("/api/chat", json={"message": "Where is my order ORD10007?", "customer_email": "x@example.com"}).json()
        assert body["action_result"] is None

    def test_two_turns_in_one_session(self, client, verification_on):
        first = client.post("/api/chat", json={"message": "Where is my order ORD10007?"}).json()
        assert first["action_result"] is None
        second = client.post("/api/chat", json={"message": f"it's {OWNER}", "session_id": first["session_id"]}).json()
        assert second["action_result"]["order_id"] == "ORD10007"

    def test_overlong_email_field_is_rejected(self, client):
        response = client.post("/api/chat", json={"message": "hi", "customer_email": "a" * 300})
        assert response.status_code == 422

    def test_default_behaviour_is_the_open_demo(self, client, monkeypatch):
        monkeypatch.setattr(settings, "order_verification", "off")
        body = client.post("/api/chat", json={"message": "Where is my order ORD10007?"}).json()
        assert body["action_result"]["order_id"] == "ORD10007"
