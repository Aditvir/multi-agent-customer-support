from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import aggregate, score_query  # noqa: E402


def _fake_graph_result(**overrides) -> dict:
    base = {
        "intent": "refund",
        "retrieved_documents": [{"category": "refund", "title": "x"}],
        "response_text": "Your refund will be processed within 5-7 days.",
        "llm_latency_ms": 12.5,
        "confidence_score": 0.8,
        "escalated": False,
    }
    base.update(overrides)
    return base


class TestScoreQuery:
    def test_correct_intent_is_marked_correct(self):
        result = score_query("q", "refund", "refund", ["refund"], _fake_graph_result())
        assert result.intent_correct is True

    def test_incorrect_intent_is_marked_incorrect(self):
        result = score_query("q", "cancellation", "refund", [], _fake_graph_result())
        assert result.intent_correct is False

    def test_retrieval_relevant_when_top_category_matches_expected(self):
        result = score_query("q", "refund", "refund", [], _fake_graph_result())
        assert result.retrieval_relevant is True

    def test_retrieval_not_relevant_when_top_category_differs(self):
        result = score_query("q", "refund", "delay", [], _fake_graph_result())
        assert result.retrieval_relevant is False

    def test_no_expected_category_means_relevance_not_scored(self):
        result = score_query("q", "general", None, [], _fake_graph_result(retrieved_documents=[]))
        assert result.retrieval_relevant is None

    def test_keyword_coverage_reflects_partial_match(self):
        result = score_query(
            "q", "refund", "refund", ["refund", "nonexistentword"], _fake_graph_result()
        )
        assert result.keyword_coverage == 0.5

    def test_empty_expected_keywords_scores_full_coverage(self):
        result = score_query("q", "general", None, [], _fake_graph_result())
        assert result.keyword_coverage == 1.0


class TestAggregate:
    def test_aggregate_computes_correct_means(self):
        results = [
            score_query("q1", "refund", "refund", ["refund"], _fake_graph_result()),
            score_query("q2", "refund", "delay", ["missing"], _fake_graph_result()),
        ]
        agg = aggregate("test_variant", results)
        assert agg.query_count == 2
        assert agg.intent_accuracy == 1.0  # both used intent="refund" matching expected
        assert agg.retrieval_relevance == 0.5  # one matched, one didn't
        assert 0 <= agg.avg_keyword_coverage <= 1
