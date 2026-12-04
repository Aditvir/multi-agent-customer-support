"""
Prometheus metrics (report tech stack: "Prometheus, Grafana - Metrics collection and
dashboard monitoring"; NFR-12: "support monitoring and observability mechanisms").

Metrics are updated once per completed /api/chat request from the already-computed graph
result (see backend/api/chat.py) - no extra instrumentation needed inside individual agent
nodes. Exposed at GET /metrics in Prometheus's text exposition format (backend/api/metrics.py),
scraped by the prometheus service in docker/docker-compose.yml, and visualized in the
pre-built Grafana dashboard at docker/grafana/dashboards/agentic_support_overview.json.

Every metric here reflects something the system actually computed - confidence scores,
detected languages, retrieval scores, real escalation reasons - not synthetic/decorative
data. An idle system shows an empty dashboard, not a fake demo trace.
"""
from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUESTS_TOTAL = Counter(
    "support_chat_requests_total",
    "Total customer support chat requests processed",
    ["intent", "escalated"],
)

REQUEST_LATENCY_SECONDS = Histogram(
    "support_chat_request_latency_seconds",
    "End-to-end latency of a /api/chat request, including persistence",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)

LLM_LATENCY_SECONDS = Histogram(
    "support_llm_latency_seconds",
    "LLM provider generation latency",
    ["provider"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2),
)

CONFIDENCE_SCORE = Histogram(
    "support_confidence_score",
    "Distribution of confidence scores across responses",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0),
)

ESCALATIONS_TOTAL = Counter(
    "support_escalations_total",
    "Total responses escalated to human support, by reason",
    ["reason"],
)

DETECTED_LANGUAGE_TOTAL = Counter(
    "support_detected_language_total",
    "Customer queries by detected language",
    ["language"],
)

RETRIEVAL_TOP_SCORE = Histogram(
    "support_retrieval_top_score",
    "Combined hybrid (BM25+vector) score of the top-ranked retrieved document",
    buckets=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
)

ACTION_AGENT_ERRORS_TOTAL = Counter(
    "support_action_agent_errors_total",
    "Action agent failures by reason (no_order_id_provided, order_not_found, lookup_temporarily_unavailable)",
    ["reason"],
)

GUARDRAILS_FAILURES_TOTAL = Counter(
    "support_guardrails_failures_total",
    "Responses that failed guardrails validation and were replaced with a safe fallback",
)


INPUT_GUARDRAIL_BLOCKS_TOTAL = Counter(
    "support_input_guardrail_blocks_total",
    "Customer messages stopped by the input guardrails before reaching the model, by rule",
    ["issue"],
)


LLM_FALLBACKS_TOTAL = Counter(
    "support_llm_fallbacks_total",
    "Requests answered by a fallback because the primary LLM call failed, by what answered",
    ["used"],
)


def record_chat_request(graph_result: dict) -> None:
    """Called once per completed /api/chat request with the full graph result dict."""
    intent = graph_result.get("intent", "unknown")
    escalated = str(bool(graph_result.get("escalated", False))).lower()
    REQUESTS_TOTAL.labels(intent=intent, escalated=escalated).inc()

    latency_ms = graph_result.get("llm_latency_ms")
    if latency_ms is not None:
        provider = graph_result.get("llm_provider", "unknown")
        LLM_LATENCY_SECONDS.labels(provider=provider).observe(latency_ms / 1000)

    confidence = graph_result.get("confidence_score")
    if confidence is not None:
        CONFIDENCE_SCORE.observe(confidence)

    if graph_result.get("escalated"):
        reason = graph_result.get("escalation_reason") or "unspecified"
        ESCALATIONS_TOTAL.labels(reason=reason).inc()

    language = graph_result.get("detected_language", "unknown")
    DETECTED_LANGUAGE_TOTAL.labels(language=language).inc()

    docs = graph_result.get("retrieved_documents") or []
    if docs:
        RETRIEVAL_TOP_SCORE.observe(docs[0]["combined_score"])

    action_error = graph_result.get("action_error")
    if action_error:
        ACTION_AGENT_ERRORS_TOTAL.labels(reason=action_error).inc()

    if graph_result.get("escalation_reason") == "guardrails_validation_failed":
        GUARDRAILS_FAILURES_TOTAL.inc()

    for issue in graph_result.get("input_guardrail_issues") or []:
        INPUT_GUARDRAIL_BLOCKS_TOTAL.labels(issue=issue).inc()

    if graph_result.get("llm_fallback"):
        LLM_FALLBACKS_TOTAL.labels(used=graph_result["llm_fallback"]).inc()
