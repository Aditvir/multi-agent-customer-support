"""
Tests for the learned intent classifier: the strategy switch in classify_intent, the graceful
fallback when the model file is missing, the training/evaluation function, and a regression
guard that the shipped model does not lose what the keyword rules got right.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.core.config import settings  # noqa: E402
from backend.services import intent_classifier as ic  # noqa: E402
from backend.services import intent_model  # noqa: E402

# A message the rules classify as something specific, and one they miss ("general").
RULE_HIT = "I want a refund for my order"             # rules -> refund
RULE_MISS = "my parcel still hasn't shown up"          # rules -> general (none of their phrases)


def fake_prediction(monkeypatch, intent, confidence):
    monkeypatch.setattr(intent_model, "predict", lambda message, model=None: (intent, confidence))


class TestStrategies:
    def test_rules_behave_as_before(self):
        assert ic.keyword_intent(RULE_HIT) == "refund"
        assert ic.keyword_intent(RULE_MISS) == "general"

    def test_keyword_strategy_never_consults_the_model(self, monkeypatch):
        monkeypatch.setattr(settings, "intent_classifier", "keyword")
        monkeypatch.setattr(intent_model, "predict", lambda *a, **k: pytest.fail("model must not be used"))
        assert ic.classify_intent(RULE_MISS) == "general"

    def test_hybrid_trusts_a_specific_rule_over_the_model(self, monkeypatch):
        monkeypatch.setattr(settings, "intent_classifier", "hybrid")
        fake_prediction(monkeypatch, "delay", 0.99)
        assert ic.classify_intent(RULE_HIT) == "refund"

    def test_hybrid_uses_the_model_only_where_the_rules_found_nothing(self, monkeypatch):
        monkeypatch.setattr(settings, "intent_classifier", "hybrid")
        monkeypatch.setattr(settings, "intent_confidence_threshold", 0.35)
        fake_prediction(monkeypatch, "delay", 0.8)
        assert ic.classify_intent(RULE_MISS) == "delay"
        fake_prediction(monkeypatch, "delay", 0.2)             # not confident -> stays general
        assert ic.classify_intent(RULE_MISS) == "general"

    def test_learned_uses_the_model_when_confident_else_the_rules(self, monkeypatch):
        monkeypatch.setattr(settings, "intent_classifier", "learned")
        monkeypatch.setattr(settings, "intent_confidence_threshold", 0.35)
        fake_prediction(monkeypatch, "delay", 0.9)
        assert ic.classify_intent(RULE_HIT) == "delay"
        fake_prediction(monkeypatch, "delay", 0.1)
        assert ic.classify_intent(RULE_HIT) == "refund"

    @pytest.mark.parametrize("strategy", ["learned", "hybrid"])
    def test_no_model_degrades_to_the_rules_instead_of_failing(self, monkeypatch, strategy):
        monkeypatch.setattr(settings, "intent_classifier", strategy)
        monkeypatch.setattr(intent_model, "predict", lambda message, model=None: None)
        assert ic.classify_intent(RULE_HIT) == "refund"
        assert ic.classify_intent(RULE_MISS) == "general"


class TestModelLoading:
    def test_missing_file_returns_none(self, tmp_path):
        intent_model.load_model.cache_clear()
        assert intent_model.load_model(str(tmp_path / "nope.joblib")) is None

    def test_corrupt_file_returns_none_not_an_exception(self, tmp_path):
        bad = tmp_path / "bad.joblib"
        bad.write_bytes(b"this is not a joblib file")
        intent_model.load_model.cache_clear()
        assert intent_model.load_model(str(bad)) is None


def _synthetic(n_per_intent=14):
    from scripts.train_intent_classifier import INTENTS

    vocab = {
        "refund": "refund money back credited bank reimburse payment returned",
        "delay": "late delayed waiting parcel not arrived slow courier stuck",
        "cancellation": "cancel cancelled stop order before shipping modify",
        "wrong_item": "wrong item received different damaged broken missing size",
        "policy": "policy invoice warranty hours languages support gst rules",
        "order_status": "status track where tracking shipped location update",
        "general": "hello hi thanks good morning anyone there help",
    }
    rows = []
    for intent in INTENTS:
        words = vocab[intent].split()
        for i in range(n_per_intent):
            msg = " ".join(words[(i + k) % len(words)] for k in range(4)) + f" number {i}"
            rows.append({"working_message": msg, "intent": intent, "language_style": "en" if i % 2 else "hinglish"})
    return rows


class TestTrainAndEvaluate:
    def test_report_structure_and_a_model_that_learns(self):
        from scripts.train_intent_classifier import INTENTS, STRATEGIES, train_and_evaluate

        rows = _synthetic()
        train, validation, test = rows[::2], rows[1::4], rows[3::4]
        hand = [{"query": "refund my money back please", "expected_intent": "refund"},
                {"query": "hello anyone there", "expected_intent": "general"}]
        shipped, report = train_and_evaluate(train, validation, test, hand)

        assert set(report["results"]) == set(STRATEGIES)
        assert report["data"] == {"train": len(train), "validation": len(validation), "test": len(test), "hand_written": 2}
        for strategy in STRATEGIES:
            r = report["results"][strategy]
            assert 0 <= r["test"]["accuracy"] <= 1
            assert set(r["test"]["per_intent"]) == set(INTENTS)
            assert len(r["test"]["confusion_matrix"]["rows_are_gold_columns_are_predicted"]) == len(INTENTS)
        # separable synthetic data: the learned model must beat the keyword rules on it
        assert report["results"]["learned"]["test"]["accuracy"] > 0.9
        assert report["results"]["learned"]["test"]["accuracy"] > report["results"]["keyword"]["test"]["accuracy"]
        assert intent_model.predict("refund money back credited", model=shipped)[0] == "refund"

    def test_threshold_is_chosen_from_the_grid_on_validation(self):
        from scripts.train_intent_classifier import THRESHOLD_GRID, train_and_evaluate

        rows = _synthetic()
        _, report = train_and_evaluate(rows[::2], rows[1::4], rows[3::4], [{"query": "hello", "expected_intent": "general"}])
        chosen = report["selected_on_validation"]["confidence_threshold"]
        assert chosen["learned"] in THRESHOLD_GRID and chosen["hybrid"] in THRESHOLD_GRID and chosen["keyword"] is None


@pytest.mark.skipif(not intent_model.MODEL_PATH.exists(), reason="intent model not trained yet")
class TestShippedModel:
    def test_hybrid_keeps_every_hand_written_query_the_rules_got_right(self, monkeypatch):
        """The rules score 100% on the 20 hand-written queries; swapping in the hybrid must not
        regress any of them."""
        monkeypatch.setattr(settings, "intent_classifier", "hybrid")
        monkeypatch.setattr(intent_model, "load_model", intent_model.load_model.__wrapped__)
        queries = json.loads((PROJECT_ROOT / "evaluation" / "eval_queries.json").read_text(encoding="utf-8"))
        wrong = [q["query"] for q in queries if ic.classify_intent(q["query"]) != q["expected_intent"]]
        assert wrong == []

    def test_model_covers_all_seven_intents(self):
        model = intent_model.load_model.__wrapped__(str(intent_model.MODEL_PATH))
        assert set(model.classes_) == set(ic.INTENTS)
