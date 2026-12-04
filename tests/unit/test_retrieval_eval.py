"""
Tests for evaluation/retrieval_eval.py. The most important one: the experiment's score
combination must rank documents exactly as the production HybridRetriever does, otherwise the
reported comparison is not about the system. Uses the offline LSA embeddings (no download).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from backend.core.config import settings  # noqa: E402
from backend.retrieval import embeddings as embedding_module  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from evaluation import retrieval_eval as re_eval  # noqa: E402


@pytest.fixture
def lsa_retriever(monkeypatch):
    monkeypatch.setattr(settings, "embedding_provider", "lsa")
    monkeypatch.setattr(embedding_module, "_provider", None)
    retriever = HybridRetriever()
    retriever.build(re_eval.load_documents())
    return retriever


QUERIES = ["where is my refund", "cancel my order before it ships", "the courier came but I was not home",
           "how do I get a GST invoice", "what languages does support speak", "hello there"]


class TestMatchesProduction:
    @pytest.mark.parametrize("alpha", [0.0, 0.5, 0.7, 1.0])
    def test_rank_reproduces_hybrid_retriever_search_exactly(self, lsa_retriever, alpha):
        for text in QUERIES:
            bm25, vector = re_eval.retrieve_signals(lsa_retriever, text)
            mine = re_eval.rank(bm25, vector, alpha)[:5]
            theirs = lsa_retriever.search(text, top_k=5, alpha=alpha)
            assert [d for d, _ in mine] == [r.id for r in theirs], (text, alpha)
            assert [s for _, s in mine] == pytest.approx([r.combined_score for r in theirs])

    def test_the_relative_score_floor_that_disables_escalation(self, lsa_retriever):
        """The finding, pinned: with alpha 0.5 the top combined score cannot drop below 0.5, even
        for nonsense, so a live LLM's confidence cannot fall below the 0.55 threshold."""
        for text in ["asdf qwerty zxcv", "what is the weather in Delhi", "write me a poem about the sea"]:
            bm25, vector = re_eval.retrieve_signals(lsa_retriever, text)
            top = re_eval.rank(bm25, vector, 0.5)[0][1]
            assert top >= 0.5
            assert re_eval.production_confidence(top) >= settings.escalation_confidence_threshold


class TestHelpers:
    def test_query_metrics(self):
        assert re_eval.query_metrics([5, 9, 2], {5}) == {"hit1": 1.0, "hit3": 1.0, "mrr5": 1.0}
        assert re_eval.query_metrics([9, 5, 2], {5}) == {"hit1": 0.0, "hit3": 1.0, "mrr5": 0.5}
        assert re_eval.query_metrics([1, 2, 3, 4, 5], {5}) == {"hit1": 0.0, "hit3": 0.0, "mrr5": 0.2}
        assert re_eval.query_metrics([1, 2, 3, 4, 6, 5], {5})["mrr5"] == 0.0   # beyond the top 5
        assert re_eval.query_metrics([], {1}) == {"hit1": 0.0, "hit3": 0.0, "mrr5": 0.0}

    def test_bootstrap_interval_contains_the_mean_and_is_deterministic(self):
        values = [1.0] * 70 + [0.0] * 30
        a, b = re_eval.bootstrap(values), re_eval.bootstrap(values)
        assert a == b and a["mean"] == 0.7 and a["lo"] < 0.7 < a["hi"]
        assert 0.55 < a["lo"] and a["hi"] < 0.85

    def test_split_is_stratified_disjoint_and_complete(self):
        items = [{"group": g, "i": f"{g}{i}"} for g in "abc" for i in range(10)]
        dev, test = re_eval.split_half(items)
        assert len(dev) == len(test) == 15
        assert {x["i"] for x in dev}.isdisjoint({x["i"] for x in test})
        for group in "abc":
            assert sum(x["group"] == group for x in dev) == 5

    def test_threshold_curve(self):
        curve = re_eval.threshold_curve([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], points=5)
        assert curve[0] == {"threshold": 0.1, "escalation_rate": 0.0, "answered_accuracy": 0.5}
        assert curve[-1]["answered_accuracy"] == 1.0


class TestLabels:
    labels = json.loads(re_eval.LABELS_PATH.read_text(encoding="utf-8"))
    titles = {d["title"] for d in re_eval.load_documents()}

    def test_every_labelled_title_exists_in_the_knowledge_base(self):
        used = [t for group in ("situations", "hand_written") for ts in self.labels[group].values() for t in ts]
        assert set(used) <= self.titles, set(used) - self.titles

    def test_every_generator_situation_that_needs_documents_has_a_label(self):
        from finetuning.generate_dataset_v2 import SITUATIONS

        needed = [s for intent, items in SITUATIONS.items() if intent not in ("general", "order_status") for s in items]
        assert [s for s in needed if s not in self.labels["situations"]] == []

    def test_every_hand_written_label_matches_an_evaluation_query(self):
        queries = {q["query"] for q in json.loads(
            (PROJECT_ROOT / "evaluation" / "eval_queries.json").read_text(encoding="utf-8"))}
        assert set(self.labels["hand_written"]) <= queries
