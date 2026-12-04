"""
LLM failure handling: per-request fallback, honest escalation, health visibility, metrics.

Found by running the real docker stack with the LLM quota exhausted: every customer message
returned HTTP 500 and /api/health still said "ok". The unit-style tests use stub providers; the
graph tests use the real pipeline with real order data, so they need Postgres seeded (same as
tests/integration/test_agent_graph.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.agents.graph import build_support_graph  # noqa: E402
from backend.api import chat, health  # noqa: E402
from backend.core import llm_provider as lp  # noqa: E402
from backend.core.config import settings  # noqa: E402
from backend.core.llm_provider import FallbackProvider, LLMResponse, MockProvider  # noqa: E402
from backend.core.metrics import LLM_FALLBACKS_TOTAL  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402
from scripts.build_index import load_active_documents  # noqa: E402


class Failing(lp.LLMProvider):
    name = "groq"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or RuntimeError("429 rate limit reached")
        self.calls = 0

    def generate(self, system_prompt, user_message, *, max_tokens=None):
        self.calls += 1
        raise self.error


class Working(lp.LLMProvider):
    def __init__(self, name="groq-backup") -> None:
        self.name = name

    def generate(self, system_prompt, user_message, *, max_tokens=None):
        return LLMResponse(text="backup model answer", model="backup-model", provider=self.name,
                           latency_ms=1.0, raw_confidence_hint=0.75)


class TestFallbackProvider:
    def test_primary_success_is_untouched(self):
        provider = FallbackProvider(Working("primary"), [MockProvider()])
        result = provider.generate("sys", "Customer message: hi")
        assert result.provider == "primary" and "fallback_used" not in result.metadata
        assert provider.last_primary_ok is True

    def test_falls_through_to_the_next_provider_and_marks_the_response(self):
        provider = FallbackProvider(Failing(), [Working("backup")])
        result = provider.generate("sys", "Customer message: hi")
        assert result.text == "backup model answer"
        assert result.metadata["fallback_used"] is True and result.metadata["fallback_from"] == "groq"
        assert provider.last_primary_ok is False

    def test_skips_a_failing_fallback_and_uses_the_next(self):
        provider = FallbackProvider(Failing(), [Failing(), Working("third")])
        assert provider.generate("sys", "Customer message: hi").provider == "third"

    def test_ends_at_the_mock_which_cannot_fail(self):
        provider = FallbackProvider(Failing(), [Failing(), MockProvider()])
        assert provider.generate("sys", "Customer message: hi").provider == "mock"

    def test_raises_only_if_everything_failed(self):
        with pytest.raises(RuntimeError, match="every fallback failed"):
            FallbackProvider(Failing(), [Failing()]).generate("sys", "x")

    def test_recovery_is_noticed(self):
        flaky = Failing()
        provider = FallbackProvider(flaky, [MockProvider()])
        provider.generate("sys", "Customer message: hi")
        assert provider.last_primary_ok is False
        provider.primary = Working("primary")
        provider.generate("sys", "Customer message: hi")
        assert provider.last_primary_ok is True

    def test_name_is_the_primarys_so_metrics_stay_labelled_by_the_configured_provider(self):
        assert FallbackProvider(Failing(), [MockProvider()]).name == "groq"


class TestBuildResilientProvider:
    def test_mock_primary_needs_no_wrapper(self, monkeypatch):
        monkeypatch.setattr(settings, "llm_provider", "mock")
        assert isinstance(lp.build_resilient_provider(), MockProvider)

    def test_live_primary_is_wrapped_and_ends_in_the_mock(self, monkeypatch):
        monkeypatch.setattr(lp, "get_llm_provider", lambda *a, **k: Working("claude"))
        monkeypatch.setattr(settings, "groq_fallback_models", "")
        provider = lp.build_resilient_provider()
        assert isinstance(provider, FallbackProvider) and isinstance(provider.fallbacks[-1], MockProvider)
        assert len(provider.fallbacks) == 1                  # no extra models unless configured

    def test_configured_fallback_models_come_before_the_mock(self, monkeypatch):
        monkeypatch.setattr(lp, "get_llm_provider", lambda *a, **k: Working("groq"))
        monkeypatch.setattr(settings, "groq_api_key", "test-key")
        monkeypatch.setattr(settings, "groq_fallback_models", "model-a, model-b")
        monkeypatch.setattr(lp, "GroqProvider", lambda model=None: Working(f"groq:{model}"))
        names = [p.name for p in lp.build_resilient_provider().fallbacks]
        assert names == ["groq:model-a", "groq:model-b", "mock"]

    def test_an_unusable_fallback_model_is_skipped_not_fatal(self, monkeypatch):
        monkeypatch.setattr(lp, "get_llm_provider", lambda *a, **k: Working("groq"))
        monkeypatch.setattr(settings, "groq_fallback_models", "model-a")

        def no_key(model=None):
            raise RuntimeError("no GROQ_API_KEY")

        monkeypatch.setattr(lp, "GroqProvider", no_key)
        assert [p.name for p in lp.build_resilient_provider().fallbacks] == ["mock"]

    def test_fallback_model_list_parsing(self, monkeypatch):
        monkeypatch.setattr(settings, "groq_fallback_models", " a ,, b ,")
        assert settings.groq_fallback_model_list == ["a", "b"]


@pytest.fixture(scope="module")
def retriever():
    r = HybridRetriever()
    r.build(load_active_documents())
    return r


ORDER_QUESTION = {"original_message": "My package is delayed, can I get a refund? My order ID is ORD10007"}


class TestPipelineWhenTheLiveLlmFails:
    def test_the_customer_still_gets_an_answer_grounded_in_real_order_data(self, retriever):
        graph = build_support_graph(retriever, FallbackProvider(Failing(), [MockProvider()]))
        result = graph.invoke(ORDER_QUESTION)
        assert "ORD10007" in result["response_text"] and "delayed" in result["response_text"].lower()
        assert result["llm_fallback"] == "mock"

    def test_a_mock_answer_is_escalated_to_a_human_not_passed_off_as_normal(self, retriever):
        graph = build_support_graph(retriever, FallbackProvider(Failing(), [MockProvider()]))
        result = graph.invoke(ORDER_QUESTION)
        assert result["escalated"] is True and result["escalation_reason"] == "llm_unavailable"

    def test_a_working_fallback_model_is_not_escalated(self, retriever):
        graph = build_support_graph(retriever, FallbackProvider(Failing(), [Working("backup"), MockProvider()]))
        result = graph.invoke(ORDER_QUESTION)
        assert result["llm_fallback"] == "backup" and result["escalated"] is False

    def test_without_the_wrapper_the_failure_propagates_which_is_the_bug_this_fixes(self, retriever):
        graph = build_support_graph(retriever, Failing())
        with pytest.raises(RuntimeError):
            graph.invoke(ORDER_QUESTION)

    def test_normal_operation_is_unaffected(self, retriever):
        graph = build_support_graph(retriever, FallbackProvider(MockProvider(), [MockProvider()]))
        result = graph.invoke(ORDER_QUESTION)
        assert result["llm_fallback"] is None and result["escalated"] is False


class TestHealthAndMetrics:
    @pytest.fixture
    def client(self, retriever):
        app = FastAPI()
        app.include_router(health.router)
        app.include_router(chat.router)
        provider = FallbackProvider(Failing(), [MockProvider()])
        app.state.llm_provider = provider
        app.state.support_graph = build_support_graph(retriever, provider)
        return TestClient(app), provider

    def test_health_shows_the_llm_as_unknown_before_any_call_then_degraded_after_a_failure(self, client):
        test_client, _ = client
        assert test_client.get("/api/health").json()["llm"] == "unknown"
        assert test_client.post("/api/chat", json={"message": ORDER_QUESTION["original_message"]}).status_code == 200
        body = test_client.get("/api/health").json()
        assert body["llm"] == "degraded" and body["status"] == "degraded"
        assert body["database"] == "ok"                      # the other components are still reported honestly

    def test_chat_returns_200_not_500_when_the_llm_is_down(self, client):
        test_client, _ = client
        response = test_client.post("/api/chat", json={"message": ORDER_QUESTION["original_message"]})
        assert response.status_code == 200
        assert response.json()["escalation_reason"] == "llm_unavailable"

    def test_health_recovers_when_the_llm_comes_back(self, client):
        test_client, provider = client
        test_client.post("/api/chat", json={"message": "hello"})
        assert test_client.get("/api/health").json()["llm"] == "degraded"
        provider.primary = Working("groq")
        test_client.post("/api/chat", json={"message": "hello"})
        assert test_client.get("/api/health").json()["llm"] == "ok"

    def test_fallbacks_are_counted(self, client):
        test_client, _ = client
        before = LLM_FALLBACKS_TOTAL.labels(used="mock")._value.get()
        test_client.post("/api/chat", json={"message": ORDER_QUESTION["original_message"]})
        assert LLM_FALLBACKS_TOTAL.labels(used="mock")._value.get() == before + 1


class TestGroqReasoningEffort:
    """The option only reaches reasoning models, and is absent by default (behaviour unchanged)."""

    def _provider(self, monkeypatch, model, effort):
        monkeypatch.setattr(settings, "groq_api_key", "test-key")
        monkeypatch.setattr(settings, "groq_reasoning_effort", effort)
        sent = {}

        class FakeCompletions:
            def create(self, **kwargs):
                sent.update(kwargs)
                raise RuntimeError("stop here, we only inspect the request")

        class FakeClient:
            def __init__(self, **kwargs):
                self.chat = type("Chat", (), {"completions": FakeCompletions()})()

        import openai

        monkeypatch.setattr(openai, "OpenAI", FakeClient)
        provider = lp.GroqProvider(model=model)
        with pytest.raises(RuntimeError):
            provider.generate("sys", "user")
        return sent

    def test_default_sends_no_reasoning_parameter(self, monkeypatch):
        assert "reasoning_effort" not in self._provider(monkeypatch, "openai/gpt-oss-120b", "")

    def test_configured_effort_is_sent_to_a_reasoning_model(self, monkeypatch):
        assert self._provider(monkeypatch, "openai/gpt-oss-120b", "Low")["reasoning_effort"] == "low"

    def test_a_non_reasoning_model_never_receives_the_parameter(self, monkeypatch):
        assert "reasoning_effort" not in self._provider(monkeypatch, "llama-3.3-70b-versatile", "low")
