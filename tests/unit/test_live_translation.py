"""
Unit tests for the live-MT-backed translation providers (backend/services/translation.py).

The live backends themselves (MyMemory, Google) are mocked throughout - these tests verify
this module's own logic (direction routing, timeout/failure fallback), not a third-party
free API's availability. Hitting the real network here would make the suite flaky and
dependent on an external rate limit (see docs/DECISIONS.md for why that specific risk is
real, not hypothetical) - exactly the kind of dependency tests/api/test_chat_api.py's own
docstring convention (real Postgres/Redis, no live LLM) already avoids elsewhere.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.translation import (  # noqa: E402
    GoogleTranslateProvider,
    MyMemoryTranslationProvider,
)


class TestLiveTranslationRouting:
    def test_incoming_hindi_query_uses_the_live_backend_when_it_succeeds(self):
        provider = MyMemoryTranslationProvider()
        with patch.object(provider, "_live_call", return_value="When will my order arrive"):
            result = provider.translate("मेरा ऑर्डर कब आएगा", "hi", "en")
        assert result.text == "When will my order arrive"
        assert result.provider == "mymemory"
        assert result.fully_covered is True

    def test_incoming_hindi_query_falls_back_to_dictionary_on_live_failure(self):
        provider = MyMemoryTranslationProvider()
        with patch.object(provider, "_live_call", side_effect=TimeoutError("too slow")):
            result = provider.translate("मुझे मदद चाहिए", "hi", "en")
        assert result.provider == "dictionary"  # the fallback, not "mymemory"
        assert "help" in result.text.lower()

    def test_outgoing_response_localization_never_calls_the_live_backend(self):
        """The asymmetric design's whole point: en->hi must stay on the fast, zero-latency-
        risk dictionary path regardless of whether the live backend is reachable - see the
        module docstring's PR-1 latency-budget reasoning."""
        provider = MyMemoryTranslationProvider()
        with patch.object(provider, "_live_call") as mock_live:
            result = provider.translate("Thank you for your patience.", "en", "hi")
        mock_live.assert_not_called()
        assert result.provider == "dictionary"

    def test_same_language_is_a_passthrough_without_calling_the_live_backend(self):
        provider = MyMemoryTranslationProvider()
        with patch.object(provider, "_live_call") as mock_live:
            result = provider.translate("hello", "en", "en")
        mock_live.assert_not_called()
        assert result.text == "hello"

    def test_google_provider_follows_the_same_routing(self):
        provider = GoogleTranslateProvider()
        with patch.object(provider, "_live_call", return_value="cancel my order"):
            result = provider.translate("मैं अपना ऑर्डर रद्द करना चाहता हूं", "hi", "en")
        assert result.text == "cancel my order"
        assert result.provider == "google_translate"


class TestGetTranslationProvider:
    def test_deep_translator_default_resolves_to_mymemory(self):
        from backend.services.translation import get_translation_provider

        provider = get_translation_provider("deep_translator")
        assert isinstance(provider, MyMemoryTranslationProvider)

    def test_explicit_google_translate_resolves_to_google_provider(self):
        from backend.services.translation import get_translation_provider

        provider = get_translation_provider("google_translate")
        assert isinstance(provider, GoogleTranslateProvider)
