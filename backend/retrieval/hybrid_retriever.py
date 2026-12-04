"""
Hybrid retrieval: combines BM25 (lexical) and vector (semantic) search.

Directly implements FR-8 from the project requirements doc: "The Retrieval Agent shall
retrieve relevant information using hybrid retrieval (BM25 + Vector Search)".

Score combination: each signal's scores are min-max normalized independently over the
candidate pool, then combined as `alpha * vector_score + (1 - alpha) * bm25_score`.
alpha is configurable (HYBRID_ALPHA) precisely so the ablation study can isolate each
signal's contribution: alpha=0.0 -> BM25-only, alpha=1.0 -> vector-only, alpha=0.5 -> even
blend. This is the same lever evaluation/ablation.py uses for the "without RAG" experiment.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.embeddings import get_embedding_provider, prepare_embedding_corpus
from backend.retrieval.vector_store import VectorStore

logger = get_logger(__name__)


@dataclass
class RetrievedDocument:
    id: int
    category: str
    title: str
    content: str
    bm25_score: float
    vector_score: float
    combined_score: float


def _normalize(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return dict.fromkeys(scores, 1.0)
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    def __init__(self) -> None:
        self._bm25 = BM25Index()
        self._vector_store = VectorStore()
        self._doc_by_id: dict[int, dict] = {}
        self._built = False

    def build(self, documents: list[dict]) -> None:
        """documents: list of dicts with 'id', 'category', 'title', 'content'."""
        self._doc_by_id = {doc["id"]: doc for doc in documents}
        self._bm25.build(documents)
        prepare_embedding_corpus([f"{doc['title']}. {doc['content']}" for doc in documents])
        self._vector_store.rebuild(documents)
        self._built = True
        logger.info("hybrid_retriever_built", document_count=len(documents))

    def best_similarity(self, query: str) -> float | None:
        """Raw cosine similarity of the closest document: an ABSOLUTE signal, unlike the per-query-normalised
        combined score. Only meaningful for the pretrained embeddings its threshold was chosen on, so it is
        None for the offline LSA fallback."""
        if not self._built or get_embedding_provider().name != "fastembed":
            return None
        hits = self._vector_store.search(query, top_k=1)
        return max(hits.values()) if hits else None

    def search(
        self, query: str, top_k: int | None = None, alpha: float | None = None
    ) -> list[RetrievedDocument]:
        if not self._built:
            raise RuntimeError("HybridRetriever.build() must be called before search()")

        k = top_k or settings.retrieval_top_k
        a = settings.hybrid_alpha if alpha is None else alpha

        # Pull a wider candidate pool from each signal than top_k so a document that ranks
        # well on only one signal still has a chance to surface in the combined top_k.
        pool_size = max(k * 4, 20)
        bm25_hits = self._bm25.search(query, top_k=pool_size)
        vector_hits = self._vector_store.search(query, top_k=pool_size)

        bm25_norm = _normalize(bm25_hits)
        vector_norm = _normalize(vector_hits)

        candidate_ids = set(bm25_hits) | set(vector_hits)
        results = []
        for doc_id in candidate_ids:
            doc = self._doc_by_id.get(doc_id)
            if doc is None:
                continue  # stale index entry for a document no longer in the KB
            bm25_s = bm25_norm.get(doc_id, 0.0)
            vector_s = vector_norm.get(doc_id, 0.0)
            results.append(
                RetrievedDocument(
                    id=doc_id,
                    category=doc["category"],
                    title=doc["title"],
                    content=doc["content"],
                    bm25_score=bm25_hits.get(doc_id, 0.0),
                    vector_score=vector_hits.get(doc_id, 0.0),
                    combined_score=a * vector_s + (1 - a) * bm25_s,
                )
            )
        results.sort(key=lambda r: r.combined_score, reverse=True)
        return results[:k]
