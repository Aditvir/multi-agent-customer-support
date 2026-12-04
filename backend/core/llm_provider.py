"""
LLM provider abstraction.

Why this exists (see docs/DECISIONS.md for the full reasoning):
The project report specifies a fine-tuned Llama 3 8B as the primary model with GPT-4o as
fallback. Building and running an actual LoRA fine-tune requires GPU-hours we don't have in
a 6-day prototype window, and this development sandbox has no route to either the HuggingFace
inference API or the OpenAI API. It does have a route to the Anthropic API.

Rather than fake the model layer, we isolate it behind this interface. Every agent talks to
`LLMProvider`, never to a concrete SDK. Swapping in a real fine-tuned Llama 3 endpoint or a
GPT-4o fallback later means writing one new class in this file - nothing upstream changes.

Providers registered here:
- MockProvider:   deterministic, offline, zero cost. Used whenever LLM_PROVIDER=mock (the
                   default) or as an automatic fallback if a live provider errors out. This is
                   what our own tests and CI run against, so test runs never depend on a live
                   network call or a paid API key.
- ClaudeProvider:  real calls to the Anthropic API. Used when LLM_PROVIDER=claude and
                   ANTHROPIC_API_KEY is set.
- GroqProvider:    real calls to Groq's free-tier, OpenAI-compatible API (default model:
                   openai/gpt-oss-120b, an open-weight model - not Llama; see class
                   docstring for why, and how to point it at a Llama model if that
                   matters). Used when LLM_PROVIDER=groq and GROQ_API_KEY is set. This is
                   the primary live provider for demos - genuinely reasons over arbitrary
                   phrasing rather than pattern-matching a fixed set of templates the way
                   MockProvider does.
- LlamaProvider:   real local CPU inference using the actual fine-tuned LoRA checkpoint
                   (see finetuning/colab_finetune_llama3.ipynb). Used when LLM_PROVIDER=llama
                   and a trained adapter exists at LLAMA_ADAPTER_PATH. This is the genuine
                   Objective 2 model - slow on CPU by design tradeoff (see class docstring),
                   intended for offline evaluation runs rather than live demos.
- GPT4oProvider:   scaffold only, same reasoning, for the report's specified fallback model.
"""
from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.services.intent_classifier import classify_intent

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    # Self-reported confidence, when the provider supports it. Combined downstream with
    # retrieval relevance to produce the final confidence score (see services/confidence.py).
    raw_confidence_hint: float | None = None
    metadata: dict = field(default_factory=dict)


class LLMProvider(ABC):
    """Every concrete provider must implement `generate`. Nothing else in the codebase
    should import a vendor SDK directly - that keeps the model layer swappable."""

    name: str = "base"

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        raise NotImplementedError


class MockProvider(LLMProvider):
    """
    Deterministic, template-based provider. No network calls.

    This is not a placeholder pretending to be a real model - it is a legitimate, permanent
    part of the architecture, playing the same role a mock payment gateway plays in e-commerce
    testing: it lets the rest of the system (routing, retrieval, confidence scoring, escalation,
    persistence, API contracts) be exercised and tested without depending on a paid,
    network-reachable LLM. It is intentionally simple so the CONTENT it produces is never
    mistaken for a real evaluation result.

    It DOES parse the structured "Order details:" block that response_agent.py assembles
    into the prompt and weave real field values into the answer. Without this, testing the
    pipeline with the mock would never actually exercise whether retrieval/action context
    reaches the response - it would just prove the template picker works. A deterministic
    mock that ignores its own context is a worse test double than one that uses it.
    """

    name = "mock"

    _TEMPLATES = {
        "refund": "Based on our policy, refunds for eligible orders are processed within "
        "5-7 business days once the returned item is received.",
        "delay": "I'm sorry your order is delayed. Let me check the current shipping status "
        "and get back to you with an updated delivery estimate.",
        "cancellation": "I can help you cancel your order. Orders can be cancelled free of "
        "charge before they are shipped; after that, our standard return policy applies.",
        "wrong_item": "I'm sorry you received the wrong item. We'll arrange a replacement or "
        "refund - could you confirm the order ID and the item you received?",
        "policy": "Here is the relevant policy information based on what I found in our "
        "knowledge base.",
        "order_status": "Let me check the current status of your order for you.",
        "general": "Thanks for reaching out. Let me look into this for you.",
    }

    _ORDER_FIELD_RE = re.compile(r"^- ([\w ]+): (.+)$", re.MULTILINE)

    def _parse_order_context(self, prompt: str) -> dict[str, str] | None:
        block_start = prompt.find("Order details:")
        if block_start == -1:
            return None
        fields = dict(self._ORDER_FIELD_RE.findall(prompt[block_start:]))
        return fields or None

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        # Reuse the same intent classifier the orchestrator already routed on, applied to
        # the customer's actual message (not the full context-laden prompt, which can
        # contain unrelated keywords pulled in from retrieved documents).
        customer_message_segment = user_message.split("\n\n", 1)[0]
        template_key = classify_intent(customer_message_segment)

        text = self._TEMPLATES[template_key]
        order = self._parse_order_context(user_message)
        confidence = 0.7 if template_key != "general" else 0.4

        # A real LLM reads system_prompt as an instruction; the mock "reads" it as a marker
        # to check for, which is the honest analog for a template-based provider. Without
        # this, the sentiment ablation (evaluation/ablation.py) would show zero measurable
        # effect - not because sentiment-awareness doesn't matter, but because the mock
        # would silently ignore the instruction regardless of whether it was present.
        if "frustrated or upset" in system_prompt:
            text = "I'm really sorry for the trouble this has caused. " + text

        if order:
            text += (
                f" I checked order {order.get('Order ID', 'N/A')} "
                f"({order.get('Product', 'your item')}) - current status: "
                f"{order.get('Status', 'unknown')}."
            )
            if order.get("Expected delivery") not in (None, "N/A"):
                text += f" Expected delivery: {order['Expected delivery']}."
            if order.get("Refund eligible") == "True":
                text += " This order is refund-eligible if you'd like to proceed."
            confidence = min(1.0, confidence + 0.1)  # grounded in real order data
        elif "you must not reveal any detail about this order" in user_message.lower():
            text = (
                "To protect your privacy, I need to verify this order before I can share anything about it. "
                "Could you reply with the email address used to place the order?"
            )
            confidence = 0.7
        elif "could not be verified for order" in user_message.lower():
            text = (
                "I couldn't verify that email for this order. Please check the email address and the order ID, "
                "or I can pass this to a human agent who can help."
            )
            confidence = 0.7
        elif "no order id was found" in user_message.lower():
            text += " Could you share your order ID so I can look into this specifically?"
            confidence = max(0.0, confidence - 0.2)  # answering without order-specific grounding
        elif "no such order exists" in user_message.lower():
            text = (
                "I couldn't find that order ID in our records - could you double check it "
                "and send it again?"
            )
            confidence = 0.3
        elif "order lookup system is temporarily unavailable" in user_message.lower():
            text = (
                "I'm sorry, I'm unable to look up your order details right now due to a "
                "system issue on our end - not a problem with your order. I've flagged this "
                "for a human agent to follow up, or please try again shortly."
            )
            confidence = 0.2  # a real system issue should escalate, not look falsely confident

        latency_ms = (time.perf_counter() - start) * 1000
        return LLMResponse(
            text=text,
            model="mock-template-v1",
            provider=self.name,
            latency_ms=latency_ms,
            raw_confidence_hint=confidence,
            metadata={"matched_template": template_key, "order_grounded": order is not None},
        )


class ClaudeProvider(LLMProvider):
    """Real Anthropic API calls. Requires ANTHROPIC_API_KEY to be set."""

    name = "claude"

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=claude but ANTHROPIC_API_KEY is not set. "
                "Set it in config/.env or switch LLM_PROVIDER=mock."
            )
        import anthropic  # imported lazily so `mock`-only setups don't need the SDK installed

        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            response = self._client.messages.create(
                model=settings.llm_model,
                max_tokens=max_tokens or settings.llm_max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            logger.error("claude_provider_call_failed", exc_info=True)
            raise
        latency_ms = (time.perf_counter() - start) * 1000
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(
            text=text,
            model=response.model,
            provider=self.name,
            latency_ms=latency_ms,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            # Same reasoning as GroqProvider's raw_confidence_hint (see its comment) -
            # the Messages API has no native confidence signal either.
            raw_confidence_hint=0.75,
        )


class GroqProvider(LLMProvider):
    """
    Real inference calls to Groq, via their OpenAI-compatible API. Requires GROQ_API_KEY.

    Default model is openai/gpt-oss-120b. Note: as of June 2026 Groq deprecated its
    llama-3.3-70b-versatile and llama-3.1-8b-instant endpoints (see
    console.groq.com/docs/deprecations) and now recommends openai/gpt-oss-120b as the
    direct replacement - it is an open-weight OpenAI model, not a Llama model. If a genuine
    Llama-family model specifically matters (e.g. for consistency with the project report's
    original spec), set GROQ_MODEL to a currently-active Llama model - check
    console.groq.com/docs/models for what's live, since Groq's catalog changes over time.
    Either way this provider is real inference over arbitrary phrasing, not a template
    matcher - which is what actually matters for the "escalates everything" problem.
    """

    name = "groq"

    def __init__(self, model: str | None = None) -> None:
        self._model = model or settings.groq_model
        effort = settings.groq_reasoning_effort.strip().lower()
        # Only reasoning models accept the parameter; sending it to another model is an API error.
        reasoning_model = "gpt-oss" in self._model or "qwen3" in self._model
        self._extra = {"reasoning_effort": effort} if effort and reasoning_model else {}
        if not settings.groq_api_key:
            raise RuntimeError(
                "LLM_PROVIDER=groq but GROQ_API_KEY is not set. "
                "Set it in config/.env or switch LLM_PROVIDER=mock."
            )
        from openai import OpenAI  # imported lazily, same pattern as the anthropic import above

        self._client = OpenAI(api_key=settings.groq_api_key, base_url="https://api.groq.com/openai/v1")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                **self._extra,
                max_tokens=max_tokens or settings.llm_max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            logger.error("groq_provider_call_failed", exc_info=True)
            raise
        latency_ms = (time.perf_counter() - start) * 1000
        text = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            text=text,
            model=response.model,
            provider=self.name,
            latency_ms=latency_ms,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
            # The chat completions API has no native "how confident are you" signal, so
            # this is a fixed baseline, not a real model self-assessment - deliberately
            # simple rather than fragile prompt-engineered introspection. Without SOME
            # value here, compute_confidence() (services/confidence.py) has nothing to
            # fall back on for intents that correctly skip retrieval (e.g. "general"),
            # and a well-formed response ends up scored 0.0 and wrongly escalated - a
            # real bug this project hit in testing, not a hypothetical one. 0.75 clears
            # the default 0.55 escalation threshold without claiming unwarranted certainty.
            raw_confidence_hint=0.75,
        )


class LlamaProvider(LLMProvider):
    """
    Real local inference using the actual LoRA fine-tuned checkpoint produced by
    finetuning/train.py (or finetuning/colab_finetune_llama3.ipynb) - no longer a scaffold.

    Runs on CPU via plain HuggingFace transformers + peft, not a GPU inference server. This
    is a deliberate scope decision, not an oversight: the base model (~16GB) plus adapter
    load fine on a laptop with no GPU, but CPU generation for an 8B model is genuinely slow
    (expect low tens of seconds per response, not the near-instant feel of GroqProvider).
    That makes this provider well-suited to offline, one-time evaluation runs (see
    evaluation/run_comparison.py's "finetuned_llama" variant) where total wall-clock time
    across 20 queries is acceptable, and not suited to live interactive chat demos - keep
    LLM_PROVIDER=groq for those. This tradeoff, and why it's the right one for a project
    without dedicated GPU hosting budget, is discussed in docs/DECISIONS.md.

    Requires the separate finetuning/requirements-inference.txt to be installed (torch +
    transformers + peft) - deliberately NOT part of the main requirements.txt, since those
    are multi-gigabyte packages the live Docker deployment (which uses GroqProvider) has no
    need for. Imported lazily below so nothing breaks for anyone who hasn't installed them.
    """

    name = "llama"

    def __init__(self) -> None:
        import os

        adapter_path = settings.llama_adapter_path
        if not os.path.isdir(adapter_path):
            raise RuntimeError(
                f"LLM_PROVIDER=llama but no fine-tuned adapter found at '{adapter_path}'. "
                "Run finetuning/colab_finetune_llama3.ipynb (or finetuning/train.py on a "
                "GPU machine) first, unzip its output there, or switch LLM_PROVIDER=mock."
            )
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "LLM_PROVIDER=llama requires torch/transformers/peft/bitsandbytes, which "
                "are not part of the main requirements.txt (they're multi-GB and only "
                "needed for local fine-tuned inference, not the live Docker deployment). "
                "Install them with: pip install -r finetuning/requirements-inference.txt"
            ) from exc

        logger.info(
            "llama_provider_loading",
            base_model=settings.llama_base_model,
            adapter_path=adapter_path,
            note="CPU inference, 8-bit quantized (~8GB RAM) - first load can take a few "
            "minutes, generation is slow",
        )

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        self._tokenizer.pad_token = self._tokenizer.pad_token or self._tokenizer.eos_token

        # 8-bit, not float16: an 8B model in float16 needs ~16GB just for weights, which
        # left no headroom for the OS/Docker/anything else on the 16GB-RAM laptop this was
        # actually run on in practice (confirmed - float16 caused severe memory thrashing,
        # visible as ~99% RAM / 100% disk / near-0% CPU in Task Manager, not real progress).
        # 8-bit roughly halves that again to ~8GB, which comfortably fits alongside
        # everything else running. bitsandbytes CPU support is real and HF-documented, but
        # newer and less battle-tested than its GPU path - if this itself fails to
        # initialize, that's a genuine environment issue, not a hidden logic bug; the
        # exception message below is what you'll see either way.
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            settings.llama_base_model,
            quantization_config=bnb_config,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        self._model = PeftModel.from_pretrained(base_model, adapter_path)
        self._model.eval()
        logger.info("llama_provider_ready")

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        input_ids = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        with self._torch.no_grad():
            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=max_tokens or settings.llm_max_tokens,
                do_sample=False,  # greedy decoding - reproducible, matters for evaluation runs
                pad_token_id=self._tokenizer.pad_token_id,
            )
        generated_ids = output_ids[0][input_ids.shape[-1]:]  # strip the prompt back off
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True)
        latency_ms = (time.perf_counter() - start) * 1000

        return LLMResponse(
            text=text,
            model=f"{settings.llama_base_model}+lora",
            provider=self.name,
            latency_ms=latency_ms,
            input_tokens=input_ids.shape[-1],
            output_tokens=generated_ids.shape[-1],
            # Same reasoning as GroqProvider/ClaudeProvider's raw_confidence_hint - no
            # native confidence signal from raw generation, fixed baseline instead.
            raw_confidence_hint=0.75,
        )


class GPT4oProvider(LLMProvider):
    """Scaffold for the report's fallback model. Same status as LlamaProvider - see its
    docstring. Requires an OpenAI-compatible client and API key once wired up."""

    name = "gpt4o"

    def generate(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        raise NotImplementedError(
            "GPT4oProvider is a scaffold. Wire up an OpenAI-compatible client "
            "before selecting LLM_PROVIDER=gpt4o."
        )


class FallbackProvider(LLMProvider):
    """Per-REQUEST resilience: tries the primary provider, then each fallback in order.

    get_llm_provider() already falls back to the mock when a provider cannot be CREATED (a missing
    key). That does nothing when an already-running provider fails on a request - a rate limit, an
    outage, a timeout - and every customer message then got HTTP 500 (found by running the real
    stack with the quota exhausted). The last fallback should be MockProvider, which cannot fail.

    A response that came from a fallback is marked in `metadata` so the pipeline can treat it
    honestly: an answer from the mock is escalated to a human (see confidence_node).
    `last_primary_ok` lets /api/health show the degradation without spending an LLM call."""

    def __init__(self, primary: LLMProvider, fallbacks: list[LLMProvider]) -> None:
        self.primary = primary
        self.fallbacks = list(fallbacks)
        self.name = primary.name
        self.last_primary_ok: bool | None = None

    def generate(self, system_prompt, user_message, *, max_tokens=None):
        try:
            result = self.primary.generate(system_prompt, user_message, max_tokens=max_tokens)
            self.last_primary_ok = True
            return result
        except Exception as primary_error:  # noqa: BLE001 - any provider failure triggers the fallback
            self.last_primary_ok = False
            logger.error(
                "llm_primary_failed_trying_fallbacks",
                provider=self.primary.name,
                error_type=type(primary_error).__name__,
                error=str(primary_error)[:200],
            )
        for fallback in self.fallbacks:
            try:
                result = fallback.generate(system_prompt, user_message, max_tokens=max_tokens)
            except Exception as fallback_error:  # noqa: BLE001
                logger.error("llm_fallback_failed", provider=fallback.name,
                             error_type=type(fallback_error).__name__)
                continue
            result.metadata = {**result.metadata, "fallback_used": True, "fallback_from": self.primary.name}
            logger.warning("llm_fallback_used", primary=self.primary.name, used=result.provider,
                           model=result.model)
            return result
        raise RuntimeError("primary LLM provider and every fallback failed")


_PROVIDER_REGISTRY: dict[str, type[LLMProvider]] = {
    "mock": MockProvider,
    "claude": ClaudeProvider,
    "groq": GroqProvider,
    "llama": LlamaProvider,
    "gpt4o": GPT4oProvider,
}


def get_llm_provider(provider_name: str | None = None) -> LLMProvider:
    """Factory: returns the configured provider. Falls back to MockProvider (with a warning,
    not a silent swallow) if the requested provider fails to initialize - e.g. a missing API
    key - so a misconfigured .env degrades the demo instead of crashing it."""
    name = (provider_name or settings.llm_provider).lower()
    provider_cls = _PROVIDER_REGISTRY.get(name)
    if provider_cls is None:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{name}'. Valid options: {list(_PROVIDER_REGISTRY)}"
        )
    try:
        return provider_cls()
    except Exception as exc:
        if name == "mock":
            raise
        logger.warning(
            "llm_provider_init_failed_falling_back_to_mock",
            requested_provider=name,
            error=str(exc),
        )
        return MockProvider()


def build_resilient_provider() -> LLMProvider:
    """What the running app uses: the configured provider wrapped so that a failure on any one
    request degrades instead of becoming an HTTP 500. Fallback order: GROQ_FALLBACK_MODELS (if any
    are configured and usable), then the deterministic MockProvider. A mock primary needs no wrapper."""
    primary = get_llm_provider()
    if primary.name == "mock":
        return primary
    fallbacks: list[LLMProvider] = []
    for model in settings.groq_fallback_model_list:
        try:
            fallbacks.append(GroqProvider(model=model))
        except Exception as exc:  # noqa: BLE001 - e.g. no Groq key: skip it, keep the rest of the chain
            logger.warning("llm_fallback_model_unavailable", model=model, error=str(exc)[:120])
    fallbacks.append(MockProvider())
    return FallbackProvider(primary, fallbacks)
