"""
Unit tests for the "respond directly in the customer's language" path added to
backend/agents/response_agent.py and backend/agents/localization_node.py.

Covers: the script-detection helper itself, and localization_node's branching - does it
correctly skip translation for a response already in Devanagari, and correctly fall back to
the existing translation path when it isn't (e.g. MockProvider, which can't follow a
natural-language instruction and always answers in English).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.agents.localization_node import response_localization_node  # noqa: E402
from backend.services.translation import is_predominantly_devanagari  # noqa: E402


class TestIsPredominantlyDevanagari:
    def test_pure_hindi_text_is_devanagari(self):
        assert is_predominantly_devanagari("आपकी सहायता करने के लिये धन्यवाद।") is True

    def test_pure_english_text_is_not_devanagari(self):
        assert is_predominantly_devanagari("Thank you for your patience.") is False

    def test_mostly_english_with_one_hindi_word_is_not_devanagari(self):
        assert is_predominantly_devanagari("Thank you for your ऑर्डर and patience today.") is False

    def test_mostly_hindi_with_a_couple_english_words_is_devanagari(self):
        assert is_predominantly_devanagari("आपकी सहायता के लिये धन्यवाद, team!") is True

    def test_empty_text_is_not_devanagari(self):
        assert is_predominantly_devanagari("") is False


class TestResponseLocalizationNode:
    def test_response_already_in_hindi_is_passed_through_without_translation(self):
        state = {
            "detected_language": "hi",
            "response_text": "आपकी सहायता करने के लिये हमें खेद है। कृपया अपना ऑर्डर नंबर साझा करें।",
        }
        result = response_localization_node(state)
        assert result["response_localized"] == state["response_text"]

    def test_english_response_for_hindi_customer_still_gets_translated(self):
        """MockProvider (and any provider that can't follow a natural-language instruction)
        always answers in English regardless of backend/agents/response_agent.py's
        respond-in-language instruction - this must still fall back to the existing
        translation path, not silently return untranslated English to a Hindi speaker."""
        state = {
            "detected_language": "hi",
            "response_text": "Thank you for reaching out. Let me look into this for you.",
        }
        result = response_localization_node(state)
        assert result["response_localized"] != state["response_text"]

    def test_english_customer_is_unaffected(self):
        state = {"detected_language": "en", "response_text": "Your refund is on its way."}
        result = response_localization_node(state)
        assert result["response_localized"] == state["response_text"]
