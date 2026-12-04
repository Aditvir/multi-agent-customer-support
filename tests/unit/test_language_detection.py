from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.language import detect_language  # noqa: E402


class TestLanguageDetection:
    def test_devanagari_hindi_is_detected_reliably(self):
        result = detect_language("मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है?")
        assert result.language == "hi"
        assert result.reliable is True
        assert result.confidence > 0.9

    def test_plain_english_is_detected_reliably(self):
        result = detect_language("My package is delayed, can I get a refund?")
        assert result.language == "en"
        assert result.reliable is True

    def test_romanized_hindi_is_unreliable_and_falls_back_to_english(self):
        """Documents a real, verified limitation (see docs/LIMITATIONS.md): langdetect
        cannot reliably identify romanized Hindi ('Hinglish'). We assert the fallback
        behavior explicitly rather than assert incorrect confident detection."""
        result = detect_language("Mera package delay ho gaya hai, kya mujhe refund mil sakta hai?")
        assert result.language == "en"  # fallback, not necessarily correct
        assert result.reliable is False

    def test_short_ascii_text_confidently_misdetected_as_other_language_is_corrected(self):
        """Regression test for a real bug found during Day 6 QA: 'cancel my order' detects
        as Spanish at 99.99% confidence - not merely low-confidence, but confidently wrong.
        A pure confidence threshold doesn't catch this; the ASCII+out-of-scope-language
        override does."""
        result = detect_language("cancel my order")
        assert result.language == "en"
        assert result.reliable is False  # honestly flagged as an override, not a real detection
