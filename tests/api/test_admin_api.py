"""
API-level tests for the knowledge-base admin endpoints (backend/api/admin.py) and the
Redis Streams re-indexing event they publish (backend/services/kb_events.py).

Requires Postgres and Redis running (see tests/api/test_chat_api.py's docstring - same
requirement), since these exercise the real FastAPI app via its lifespan startup.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
import redis  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.core.config import settings  # noqa: E402
from backend.main import app  # noqa: E402

TEST_API_KEY = "test-admin-key"


@pytest.fixture(scope="module")
def client():
    # These tests create documents and the API only ever soft-deletes them, so without cleanup
    # every run leaves more inactive rows in the real knowledge_documents table (130 had piled up
    # before this was added). Remove exactly the rows created during this module: anything with an
    # id above the highest one that existed beforehand.
    from backend.db.models import KnowledgeDocument
    from backend.db.session import SessionLocal

    with TestClient(app) as test_client:
        db = SessionLocal()
        try:
            highest_before = max((row.id for row in db.query(KnowledgeDocument.id).all()), default=0)
        finally:
            db.close()
        yield test_client
        db = SessionLocal()
        try:
            db.query(KnowledgeDocument).filter(KnowledgeDocument.id > highest_before).delete()
            db.commit()
        finally:
            db.close()


@pytest.fixture
def with_api_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "api_key", TEST_API_KEY)
    yield TEST_API_KEY


@pytest.fixture
def without_api_key_configured(monkeypatch):
    monkeypatch.setattr(settings, "api_key", None)


class TestAdminAuth:
    def test_admin_api_refuses_all_requests_when_unconfigured(self, client, without_api_key_configured):
        response = client.get(
            "/api/admin/knowledge-documents", headers={"X-API-Key": "irrelevant"}
        )
        assert response.status_code == 503

    def test_admin_api_rejects_missing_key_when_configured(self, client, with_api_key_configured):
        response = client.get("/api/admin/knowledge-documents")
        assert response.status_code == 401

    def test_admin_api_rejects_wrong_key_when_configured(self, client, with_api_key_configured):
        response = client.get(
            "/api/admin/knowledge-documents", headers={"X-API-Key": "wrong-key"}
        )
        assert response.status_code == 401

    def test_admin_api_accepts_correct_key(self, client, with_api_key_configured):
        response = client.get(
            "/api/admin/knowledge-documents", headers={"X-API-Key": TEST_API_KEY}
        )
        assert response.status_code == 200
        assert isinstance(response.json(), list)


class TestKnowledgeDocumentCrud:
    def test_create_update_and_deactivate_round_trip(self, client, with_api_key_configured):
        headers = {"X-API-Key": TEST_API_KEY}

        created = client.post(
            "/api/admin/knowledge-documents",
            headers=headers,
            json={
                "category": "policy",
                "title": "Test-only warranty policy",
                "content": "Products are covered for 30 days from delivery.",
            },
        )
        assert created.status_code == 201
        document = created.json()
        assert document["title"] == "Test-only warranty policy"
        assert document["is_active"] is True
        document_id = document["id"]

        updated = client.patch(
            f"/api/admin/knowledge-documents/{document_id}",
            headers=headers,
            json={"content": "Products are covered for 45 days from delivery."},
        )
        assert updated.status_code == 200
        assert "45 days" in updated.json()["content"]

        deactivated = client.delete(
            f"/api/admin/knowledge-documents/{document_id}", headers=headers
        )
        assert deactivated.status_code == 204

        listing = client.get("/api/admin/knowledge-documents", headers=headers).json()
        test_doc = next(d for d in listing if d["id"] == document_id)
        assert test_doc["is_active"] is False

    def test_updating_a_missing_document_returns_404(self, client, with_api_key_configured):
        response = client.patch(
            "/api/admin/knowledge-documents/999999",
            headers={"X-API-Key": TEST_API_KEY},
            json={"title": "doesn't matter"},
        )
        assert response.status_code == 404

    def test_create_publishes_a_kb_update_event(self, client, with_api_key_configured):
        """Verifies the write path actually reaches Redis (backend/services/kb_events.py),
        independent of whether the background consumer has processed it yet - the consumer
        itself is covered by its own rebuild-on-event behaviour being observable through the
        retrieval index, which is slower and flakier to assert on here."""
        redis_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        before_id = redis_client.xrevrange(settings.kb_updates_stream, count=1)
        last_id_before = before_id[0][0] if before_id else "0"

        response = client.post(
            "/api/admin/knowledge-documents",
            headers={"X-API-Key": TEST_API_KEY},
            json={"category": "policy", "title": "Event test doc", "content": "Content."},
        )
        assert response.status_code == 201
        document_id = response.json()["id"]

        try:
            new_entries = redis_client.xrange(settings.kb_updates_stream, min=f"({last_id_before}")
            assert len(new_entries) >= 1
            _entry_id, fields = new_entries[-1]
            assert fields["reason"] == "document_created"
        finally:
            # Not just test hygiene: a document left active here would permanently pollute
            # the real retrieval/evaluation corpus this same database backs, which is
            # exactly how a prior run of this suite skewed evaluation/run_comparison.py's
            # retrieval-relevance numbers (see docs/DECISIONS.md).
            client.delete(
                f"/api/admin/knowledge-documents/{document_id}", headers={"X-API-Key": TEST_API_KEY}
            )

    def test_reindex_consumer_picks_up_a_new_document(self, client, with_api_key_configured):
        """End-to-end: a document created via the admin API becomes searchable through the
        live retriever without restarting the app, once the background consumer (started in
        backend/main.py's lifespan) has processed the event."""
        unique_phrase = f"unique-marker-{time.time_ns()}"
        response = client.post(
            "/api/admin/knowledge-documents",
            headers={"X-API-Key": TEST_API_KEY},
            json={
                "category": "policy",
                "title": "Marker document",
                "content": f"This document exists only to contain {unique_phrase}.",
            },
        )
        assert response.status_code == 201
        document_id = response.json()["id"]

        try:
            retriever = app.state.retriever
            deadline = time.monotonic() + 15  # generous margin under load (observed flaky at 10s)
            found = False
            while time.monotonic() < deadline:
                results = retriever.search(unique_phrase, top_k=5)
                if any(unique_phrase in r.content for r in results):
                    found = True
                    break
                time.sleep(0.5)
            assert found, "background consumer did not re-index the new document in time"
        finally:
            # Deactivating here publishes a second kb:updates event, which re-triggers the
            # consumer and removes this marker doc from the live index too - this test
            # doesn't just avoid DB pollution, it also leaves the retrieval corpus as it
            # found it, which the next test run's own assertions depend on.
            client.delete(
                f"/api/admin/knowledge-documents/{document_id}", headers={"X-API-Key": TEST_API_KEY}
            )
