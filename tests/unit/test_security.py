"""Unit tests for backend/core/security.py - pure function tests, no DB/Redis needed."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from backend.core import security  # noqa: E402


class TestRequireApiKey:
    def test_rejects_with_503_when_unconfigured(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", None)
        with pytest.raises(HTTPException) as exc_info:
            security.require_api_key(x_api_key="anything")
        assert exc_info.value.status_code == 503

    def test_rejects_with_401_on_wrong_key(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", "secret123")
        with pytest.raises(HTTPException) as exc_info:
            security.require_api_key(x_api_key="wrong")
        assert exc_info.value.status_code == 401

    def test_rejects_with_401_on_missing_key(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", "secret123")
        with pytest.raises(HTTPException) as exc_info:
            security.require_api_key(x_api_key=None)
        assert exc_info.value.status_code == 401

    def test_allows_correct_key(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", "secret123")
        security.require_api_key(x_api_key="secret123")  # does not raise


class TestOptionalApiKey:
    def test_allows_any_request_when_unconfigured(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", None)
        security.optional_api_key(x_api_key=None)  # does not raise

    def test_rejects_wrong_key_when_configured(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", "secret123")
        with pytest.raises(HTTPException) as exc_info:
            security.optional_api_key(x_api_key="wrong")
        assert exc_info.value.status_code == 401

    def test_allows_correct_key_when_configured(self, monkeypatch):
        monkeypatch.setattr(security.settings, "api_key", "secret123")
        security.optional_api_key(x_api_key="secret123")  # does not raise
