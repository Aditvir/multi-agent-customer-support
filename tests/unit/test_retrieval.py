"""
Unit tests for retrieval: BM25 tokenization/stemming and hybrid retriever behavior.

These run against small, in-memory synthetic documents (not the seeded knowledge base) so
they're fast, deterministic, and don't require Postgres/Qdrant storage to be present.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.retrieval.bm25_index import BM25Index, _tokenize  # noqa: E402

SAMPLE_DOCS = [
    {"id": 1, "category": "cancellation", "title": "Cancelling before shipment",
     "content": "Orders can be cancelled free of charge before they are shipped."},
    {"id": 2, "category": "refund", "title": "Refund processing time",
     "content": "Refunds are initiated within 2 business days of the return being received."},
    {"id": 3, "category": "delay", "title": "Standard delivery timelines",
     "content": "Standard delivery typically takes 3-7 business days."},
]


class TestTokenization:
    def test_stemming_normalizes_morphological_variants(self):
        # "cancel"/"cancelled"/"cancelling" must stem to the same root token, or a query
        # like "cancel my order" will score 0 against a document that only says "cancelled".
        assert _tokenize("cancelling")[0] == _tokenize("cancelled")[0] == _tokenize("cancel")[0]

    def test_tokenize_lowercases_and_strips_punctuation(self):
        tokens = _tokenize("Refund, please! ASAP.")
        assert "refund" in tokens
        assert all(t.isalnum() for t in tokens)


class TestBM25Index:
    def test_build_then_search_returns_relevant_doc(self):
        index = BM25Index()
        index.build(SAMPLE_DOCS)
        results = index.search("how do I cancel my order", top_k=3)
        assert 1 in results  # "Cancelling before shipment" should be found
        assert results[1] > 0

    def test_search_before_build_raises(self):
        index = BM25Index()
        try:
            index.search("anything")
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass

    def test_irrelevant_query_returns_no_high_noise_matches(self):
        index = BM25Index()
        index.build(SAMPLE_DOCS)
        # A query sharing no stems with any document should return an empty result set,
        # not a set of arbitrary documents with score 0 masquerading as "relevant".
        results = index.search("xylophone quantum bicycle", top_k=3)
        assert results == {}


if __name__ == "__main__":
    import traceback

    passed = failed = 0
    for cls in [TestTokenization, TestBM25Index]:
        instance = cls()
        for name in dir(instance):
            if name.startswith("test_"):
                try:
                    getattr(instance, name)()
                    print(f"PASS  {cls.__name__}.{name}")
                    passed += 1
                except Exception:
                    print(f"FAIL  {cls.__name__}.{name}")
                    traceback.print_exc()
                    failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
