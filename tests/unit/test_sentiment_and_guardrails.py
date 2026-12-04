from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.guardrails.validators import validate_response  # noqa: E402
from backend.services.sentiment import analyze_sentiment  # noqa: E402


class TestSentiment:
    def test_negative_message_is_labeled_negative(self):
        result = analyze_sentiment("This is terrible, I am very frustrated and angry.")
        assert result.label == "negative"
        assert result.compound_score < 0

    def test_positive_message_is_labeled_positive(self):
        result = analyze_sentiment("Thank you so much, this is great and I really appreciate it!")
        assert result.label == "positive"
        assert result.compound_score > 0

    def test_neutral_message_is_labeled_neutral(self):
        result = analyze_sentiment("My order ID is ORD10007.")
        assert result.label == "neutral"

    def test_not_satisfied_with_support_is_labeled_negative(self):
        """Regression test: VADER alone scores this +0.09 (positive) because "support" is
        a strongly positive lexicon word sitting outside VADER's negation window - a real,
        demonstrated failure mode for exactly this domain (see backend/services/
        sentiment.py's module-level comment), not a hypothetical one."""
        result = analyze_sentiment("I am not satisfied with customer support.")
        assert result.label == "negative"
        assert result.compound_score < 0

    def test_genuinely_positive_support_feedback_is_still_positive(self):
        """The override targets specific negative-complaint phrases, not every sentence
        containing "support" - a real compliment must not be flipped to negative."""
        result = analyze_sentiment("Your customer support team was fantastic today!")
        assert result.label == "positive"


class TestGuardrails:
    def test_normal_response_passes(self):
        result = validate_response("Your refund will be processed within 5-7 days.", "")
        assert result.passed is True
        assert result.issues == []

    def test_empty_response_fails(self):
        result = validate_response("", "")
        assert result.passed is False
        assert "empty_response" in result.issues

    def test_excessively_long_response_fails(self):
        result = validate_response("a" * 3000, "")
        assert result.passed is False
        assert "response_too_long" in result.issues

    def test_card_number_shaped_content_is_flagged(self):
        result = validate_response("Your card number 4111111111111111 was charged.", "")
        assert result.passed is False
        assert "possible_card_number_leak" in result.issues

    def test_blocked_phrase_is_flagged(self):
        result = validate_response("Stop asking, shut up and read the policy.", "")
        assert result.passed is False
        assert "blocked_phrase" in result.issues

    def test_system_prompt_leak_is_flagged(self):
        system_prompt = "You are a customer support agent for an Indian e-commerce platform."
        result = validate_response(f"Sure! {system_prompt} Anyway, here's your answer.", system_prompt)
        assert result.passed is False
        assert "system_prompt_leak" in result.issues
