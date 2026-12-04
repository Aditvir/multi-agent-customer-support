"""
Confidence scoring (FR-11: "compute confidence scores for generated responses") and
escalation decisioning (FR-12: "escalate unresolved or low-confidence queries").

Combines two independent signals:
  - retrieval_confidence: how well the top retrieved document matched the query
    (HybridRetriever's combined_score, already normalized 0-1).
  - llm_confidence: the LLM provider's self-reported confidence hint (0-1).

Weighted toward retrieval (0.6) over the LLM's self-report (0.4) deliberately: an LLM
confidently generating an answer ungrounded in any retrieved policy document is exactly
the hallucination-risk case FR-12 exists to catch, so retrieval quality is treated as the
stronger signal.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.core.config import settings

RETRIEVAL_WEIGHT = 0.6
LLM_WEIGHT = 0.4


@dataclass
class ConfidenceResult:
    score: float
    escalated: bool
    escalation_reason: str | None


def compute_confidence(
    retrieval_confidence: float | None, llm_confidence: float | None
) -> ConfidenceResult:
    if retrieval_confidence is None and llm_confidence is None:
        score = 0.0
    elif retrieval_confidence is None:
        score = llm_confidence
    elif llm_confidence is None:
        score = retrieval_confidence
    else:
        score = RETRIEVAL_WEIGHT * retrieval_confidence + LLM_WEIGHT * llm_confidence

    score = max(0.0, min(1.0, score))
    threshold = settings.escalation_confidence_threshold

    if score < threshold:
        return ConfidenceResult(
            score=score, escalated=True, escalation_reason="low_confidence_response"
        )
    return ConfidenceResult(score=score, escalated=False, escalation_reason=None)
