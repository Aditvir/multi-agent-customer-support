"""
Evaluation metrics for the comparative harness.

These are honest proxy metrics, not the RAGAS/human-graded evaluation the report's full
year-long vision calls for (see docs/LIMITATIONS.md). Each one measures something real and
checkable without needing gold-standard human-written answers, which we don't have the time
or headcount to produce for a 6-day prototype:

  - intent_accuracy: does the orchestrator's classified intent match the query's labeled
    expected intent? Directly checkable, no ambiguity.
  - retrieval_relevance: does the top retrieved document's category match the query's
    expected category? A precision@1-style proxy for "did retrieval find the right kind
    of policy".
  - keyword_coverage: what fraction of a query's expected keywords appear in the generated
    response? A crude but real proxy for "did the response actually address the question",
    standing in for the semantic/LLM-graded accuracy scoring a full evaluation would use.

`latency_ms` (LLM-only) vs. `total_latency_ms` (full pipeline): kept as two distinct fields
rather than one, after the printed "Avg Latency (ms)" column was found to be read as if it
answered PR-1 ("average response time... below 3 seconds") when it only ever measured the
LLM provider's own generate() call - retrieval, action lookup, confidence scoring,
guardrails, and translation all happen outside that span. `total_latency_ms` wraps the whole
`graph.invoke()` call (see evaluation/run_comparison.py and evaluation/ablation.py) and is
the number PR-1 should actually be checked against - see docs/DECISIONS.md.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class QueryEvalResult:
    query: str
    expected_intent: str
    actual_intent: str
    intent_correct: bool
    expected_category: str | None
    top_retrieved_category: str | None
    retrieval_relevant: bool | None  # None when no category was expected (e.g. general chat)
    expected_keywords: list[str]
    keyword_coverage: float
    response_text: str
    latency_ms: float
    total_latency_ms: float
    confidence_score: float
    escalated: bool


def score_query(
    query: str,
    expected_intent: str,
    expected_category: str | None,
    expected_keywords: list[str],
    graph_result: dict,
    total_latency_ms: float = 0.0,
) -> QueryEvalResult:
    actual_intent = graph_result["intent"]
    intent_correct = actual_intent == expected_intent

    retrieved = graph_result.get("retrieved_documents") or []
    top_category = retrieved[0]["category"] if retrieved else None
    retrieval_relevant = (
        None if expected_category is None else top_category == expected_category
    )

    response_lower = graph_result["response_text"].lower()
    if expected_keywords:
        hits = sum(1 for kw in expected_keywords if kw.lower() in response_lower)
        coverage = hits / len(expected_keywords)
    else:
        coverage = 1.0  # nothing expected (e.g. general chat) -> trivially satisfied

    return QueryEvalResult(
        query=query,
        expected_intent=expected_intent,
        actual_intent=actual_intent,
        intent_correct=intent_correct,
        expected_category=expected_category,
        top_retrieved_category=top_category,
        retrieval_relevant=retrieval_relevant,
        expected_keywords=expected_keywords,
        keyword_coverage=coverage,
        response_text=graph_result["response_text"],
        latency_ms=graph_result.get("llm_latency_ms", 0.0),
        total_latency_ms=total_latency_ms,
        confidence_score=graph_result.get("confidence_score", 0.0),
        escalated=graph_result.get("escalated", False),
    )


@dataclass
class AggregateMetrics:
    variant: str
    query_count: int
    intent_accuracy: float
    retrieval_relevance: float | None
    avg_keyword_coverage: float
    avg_latency_ms: float  # LLM provider generate() call only - see module docstring
    avg_total_latency_ms: float  # full graph.invoke() - the PR-1 "response time" number
    avg_confidence: float
    escalation_rate: float


def aggregate(variant: str, results: list[QueryEvalResult]) -> AggregateMetrics:
    n = len(results)
    intent_acc = sum(r.intent_correct for r in results) / n

    relevance_results = [r.retrieval_relevant for r in results if r.retrieval_relevant is not None]
    retrieval_rel = sum(relevance_results) / len(relevance_results) if relevance_results else None

    return AggregateMetrics(
        variant=variant,
        query_count=n,
        intent_accuracy=intent_acc,
        retrieval_relevance=retrieval_rel,
        avg_keyword_coverage=sum(r.keyword_coverage for r in results) / n,
        avg_latency_ms=sum(r.latency_ms for r in results) / n,
        avg_total_latency_ms=sum(r.total_latency_ms for r in results) / n,
        avg_confidence=sum(r.confidence_score for r in results) / n,
        escalation_rate=sum(r.escalated for r in results) / n,
    )
