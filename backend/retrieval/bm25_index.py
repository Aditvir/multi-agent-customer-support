"""
BM25 lexical/keyword retrieval - the "exact term matching" half of hybrid search
(FR-8, PR-2 in the project requirements doc).
"""
from __future__ import annotations

import re

from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

from backend.core.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STEMMER = PorterStemmer()


def _tokenize(text: str) -> list[str]:
    """Lowercases, splits on non-alphanumerics, and stems each token (Porter stemming).
    Stemming matters more than it might seem: without it, 'cancel my order' and 'orders
    cancelled' share zero tokens, and a genuinely relevant document scores exactly 0 on
    BM25. Confirmed empirically during Day 2 testing - see docs/DECISIONS.md."""
    return [_STEMMER.stem(tok) for tok in _TOKEN_RE.findall(text.lower())]


class BM25Index:
    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._doc_ids: list[int] = []

    def build(self, documents: list[dict]) -> None:
        """documents: list of dicts with at least 'id', 'title', 'content'."""
        self._doc_ids = [doc["id"] for doc in documents]
        corpus = [_tokenize(f"{doc['title']} {doc['content']}") for doc in documents]
        self._bm25 = BM25Okapi(corpus)
        logger.info("bm25_index_built", count=len(documents))

    def search(self, query: str, top_k: int = 5) -> dict[int, float]:
        """Returns {document_id: bm25_score} for the top_k highest-scoring documents with
        a nonzero score (zero-score docs share no terms with the query and are noise)."""
        if self._bm25 is None:
            raise RuntimeError("BM25Index.build() must be called before search()")
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self._doc_ids, scores), key=lambda pair: pair[1], reverse=True)
        return {doc_id: float(score) for doc_id, score in ranked[:top_k] if score > 0}
