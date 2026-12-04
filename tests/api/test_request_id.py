"""API-level tests for backend/core/request_context.py's correlation-id middleware."""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


class TestRequestIDMiddleware:
    def test_response_includes_a_generated_request_id_when_none_was_sent(self, client):
        response = client.post("/api/chat", json={"message": "hello"})
        request_id = response.headers.get("X-Request-ID")
        assert request_id
        uuid.UUID(request_id)  # a real UUID, not a placeholder string

    def test_an_incoming_request_id_is_honored_not_overwritten(self, client):
        response = client.post(
            "/api/chat", json={"message": "hello"}, headers={"X-Request-ID": "caller-supplied-trace-id"}
        )
        assert response.headers.get("X-Request-ID") == "caller-supplied-trace-id"

    def test_two_requests_get_two_different_generated_ids(self, client):
        first = client.post("/api/chat", json={"message": "hello"})
        second = client.post("/api/chat", json={"message": "hello"})
        assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]

    def test_health_endpoint_also_gets_a_request_id(self, client):
        response = client.get("/api/health")
        assert response.headers.get("X-Request-ID")
