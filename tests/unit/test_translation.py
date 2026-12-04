from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.translation import DictionaryTranslationProvider  # noqa: E402

provider = DictionaryTranslationProvider()


class TestHindiToEnglish:
    def test_exact_demo_phrase_translates_fluently(self):
        result = provider.translate(
            "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है?",
            source_lang="hi",
            target_lang="en",
        )
        assert result.fully_covered is True
        assert result.text == "My package is delayed, can I get a refund?"

    def test_order_id_is_extracted_and_reattached_without_breaking_phrase_match(self):
        result = provider.translate(
            "मेरा पैकेज देर हो गया है, क्या मुझे रिफंड मिल सकता है? मेरा ऑर्डर ORD10007 है",
            source_lang="hi",
            target_lang="en",
        )
        assert "ORD10007" in result.text
        assert result.fully_covered is True
        assert "My package is delayed" in result.text

    def test_novel_word_combination_falls_back_to_word_substitution(self):
        result = provider.translate(
            "मेरा ऑर्डर रद्द करना है, मदद चाहिए", source_lang="hi", target_lang="en"
        )
        assert "order" in result.text
        assert "cancel" in result.text
        assert "help" in result.text

    def test_unknown_word_is_left_untranslated_and_flagged_as_partial(self):
        result = provider.translate("असामान्यशब्द", source_lang="hi", target_lang="en")
        assert result.fully_covered is False


class TestEnglishToHindi:
    def test_known_vocabulary_is_translated(self):
        result = provider.translate("my order refund", source_lang="en", target_lang="hi")
        assert "ऑर्डर" in result.text
        assert "रिफंड" in result.text

    def test_live_llm_style_response_has_majority_coverage(self):
        """Regression test: the dictionary was originally tuned for MockProvider's fixed
        templates and measured at only ~10% word coverage against a real live-LLM-generated
        response (see docs/DECISIONS.md) - this confirms the extension actually moved that
        number, not just that it compiles. Majority coverage, not full coverage: this is
        still an honestly-scoped dictionary translator, not general-purpose MT."""
        live_style_response = (
            "I'm really sorry to hear that you're disappointed with the support you've "
            "received. Could you please share your order number or any specific details "
            "about the issue you're facing?"
        )
        result = provider.translate(live_style_response, source_lang="en", target_lang="hi")
        import re

        words = re.findall(r"[a-zA-Z']+", live_style_response.lower())
        translated_words = re.findall(r"[a-zA-Z']+", result.text.lower())
        untranslated_remaining = len(set(words) & set(translated_words))
        coverage = 1 - (untranslated_remaining / len(words))
        assert coverage >= 0.5, f"coverage dropped to {coverage:.0%}, expected >= 50%"


class TestPassthroughAndUnsupported:
    def test_same_source_and_target_language_is_a_passthrough(self):
        result = provider.translate("hello world", source_lang="en", target_lang="en")
        assert result.text == "hello world"
        assert result.fully_covered is True

    def test_unsupported_language_pair_returns_original_text(self):
        result = provider.translate("bonjour", source_lang="fr", target_lang="de")
        assert result.text == "bonjour"
        assert result.fully_covered is False
