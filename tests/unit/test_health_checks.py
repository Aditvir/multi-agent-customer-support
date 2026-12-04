"""
Unit tests for backend/api/health.py's dependency checks. Mocked, not live outages -
deterministic and fast for CI; the real degraded-detection behavior was also verified by
actually stopping the Redis container and confirming the endpoint correctly reported
"degraded" rather than a false "ok" (see docs/DECISIONS.md), which isn't something to
re-run on every CI invocation.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.health import _check_database, _check_redis  # noqa: E402


class TestCheckDatabase:
    def test_returns_true_when_query_succeeds(self):
        with patch("backend.api.health.SessionLocal") as mock_session_factory:
            mock_db = MagicMock()
            mock_session_factory.return_value = mock_db
            assert _check_database() is True
            mock_db.execute.assert_called_once()
            mock_db.close.assert_called_once()

    def test_returns_false_when_connection_fails(self):
        with patch("backend.api.health.SessionLocal") as mock_session_factory:
            mock_db = MagicMock()
            mock_db.execute.side_effect = Exception("connection refused")
            mock_session_factory.return_value = mock_db
            assert _check_database() is False
            mock_db.close.assert_called_once()  # cleaned up even on failure


class TestCheckRedis:
    def test_returns_true_when_ping_succeeds(self):
        with patch("backend.api.health.redis.Redis.from_url") as mock_from_url:
            mock_from_url.return_value.ping.return_value = True
            assert _check_redis() is True

    def test_returns_false_when_ping_fails(self):
        with patch("backend.api.health.redis.Redis.from_url") as mock_from_url:
            mock_from_url.return_value.ping.side_effect = Exception("connection refused")
            assert _check_redis() is False
