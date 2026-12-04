"""
Tests for metrics recording. We assert against the actual prometheus_client collectors'
internal state (via .collect()) rather than mocking anything - these are real metric
objects, and the test confirms record_chat_request() actually updates them correctly.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.metrics import (  # noqa: E402
    ACTION_AGENT_ERRORS_TOTAL,
    ESCALATIONS_TOTAL,
    GUARDRAILS_FAILURES_TOTAL,
    REQUESTS_TOTAL,
    record_chat_request,
)


def _counter_value(counter, **labels) -> float:
    for metric in counter.collect():
        for sample in metric.samples:
            if sample.name.endswith("_total") and sample.labels == labels:
                return sample.value
    return 0.0


def _fake_result(**overrides) -> dict:
    base = {
        "intent": "refund",
        "escalated": False,
        "escalation_reason": None,
        "llm_latency_ms": 12.5,
        "llm_provider": "mock",
        "confidence_score": 0.85,
        "detected_language": "en",
        "retrieved_documents": [{"combined_score": 0.9}],
        "action_error": None,
    }
    base.update(overrides)
    return base


class TestRecordChatRequest:
    def test_records_a_request_with_correct_labels(self):
        before = _counter_value(REQUESTS_TOTAL, intent="refund", escalated="false")
        record_chat_request(_fake_result())
        after = _counter_value(REQUESTS_TOTAL, intent="refund", escalated="false")
        assert after == before + 1

    def test_escalated_request_increments_escalations_counter(self):
        before = _counter_value(ESCALATIONS_TOTAL, reason="low_confidence_response")
        record_chat_request(
            _fake_result(escalated=True, escalation_reason="low_confidence_response")
        )
        after = _counter_value(ESCALATIONS_TOTAL, reason="low_confidence_response")
        assert after == before + 1

    def test_non_escalated_request_does_not_increment_escalations(self):
        before = _counter_value(ESCALATIONS_TOTAL, reason="low_confidence_response")
        record_chat_request(_fake_result(escalated=False))
        after = _counter_value(ESCALATIONS_TOTAL, reason="low_confidence_response")
        assert after == before  # unchanged

    def test_action_error_increments_action_agent_errors(self):
        before = _counter_value(ACTION_AGENT_ERRORS_TOTAL, reason="order_not_found")
        record_chat_request(_fake_result(action_error="order_not_found"))
        after = _counter_value(ACTION_AGENT_ERRORS_TOTAL, reason="order_not_found")
        assert after == before + 1

    def test_guardrails_failure_reason_increments_guardrails_counter(self):
        samples_before = list(GUARDRAILS_FAILURES_TOTAL.collect())[0].samples
        before = next(s.value for s in samples_before if s.name == "support_guardrails_failures_total")
        record_chat_request(
            _fake_result(escalated=True, escalation_reason="guardrails_validation_failed")
        )
        samples_after = list(GUARDRAILS_FAILURES_TOTAL.collect())[0].samples
        after = next(s.value for s in samples_after if s.name == "support_guardrails_failures_total")
        assert after == before + 1

    def test_missing_optional_fields_does_not_raise(self):
        # A minimal result (e.g. no retrieved_documents) should not crash the recorder.
        record_chat_request({"intent": "general", "escalated": False})
