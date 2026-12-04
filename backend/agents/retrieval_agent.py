"""
Retrieval Agent (report FR-8: hybrid retrieval using BM25 + vector search).

Thin LangGraph wrapper around backend/retrieval/hybrid_retriever.py. The retriever itself
must already be built (see backend/agents/graph.py, which builds it once at graph-compile
time from the current knowledge_documents table) - this node just calls .search().
"""
from __future__ import annotations

from backend.agents.state import SupportState
from backend.core.config import settings
from backend.core.logging import get_logger
from backend.retrieval.hybrid_retriever import HybridRetriever

logger = get_logger(__name__)


def make_retrieval_node(retriever: HybridRetriever):
    """Factory, not a bare function: the node needs a reference to an already-built
    HybridRetriever (building one is expensive - it fits an embedder and indexes every
    document - so we build it once per process, not once per request)."""

    def top_similarity(state: SupportState) -> float | None:
        """Only when ESCALATION_MIN_SIMILARITY is on. Substantive messages routed to 'general' (off-topic questions)
        are measured too, though their documents are NOT added to the prompt; greetings (under 4 words) are not."""
        if settings.escalation_min_similarity <= 0 or state.get("ablation_disable_retrieval"):
            return None
        query = state.get("working_message") or state["original_message"]
        if state.get("intent") == "general" and len(query.split()) < 4:
            return None
        return retriever.best_similarity(query)

    def retrieval_node(state: SupportState) -> dict:
        similarity = top_similarity(state)
        if not state.get("needs_retrieval"):
            return {"retrieved_documents": [], "retrieval_confidence": None, "retrieval_top_similarity": similarity}

        query = state.get("working_message") or state["original_message"]
        results = retriever.search(query)

        logger.info(
            "retrieval_agent_completed",
            query=query,
            result_count=len(results),
            top_score=results[0].combined_score if results else None,
        )

        return {
            "retrieved_documents": [
                {
                    "id": r.id,
                    "category": r.category,
                    "title": r.title,
                    "content": r.content,
                    "combined_score": r.combined_score,
                }
                for r in results
            ],
            "retrieval_confidence": results[0].combined_score if results else None,
            "retrieval_top_similarity": similarity,
        }

    return retrieval_node
