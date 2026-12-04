"""
Centralized configuration.

All configuration is sourced from environment variables (see config/.env.example).
No secrets or environment-specific values are hardcoded anywhere else in the codebase -
any module that needs a setting imports `settings` from here.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / "config" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Database
    database_url: str = Field(
        default="postgresql+psycopg2://capstone:capstone_dev_pw@localhost:5432/capstone_db",
        alias="DATABASE_URL",
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # Vector store
    # Qdrant runs in local in-memory mode (see backend/retrieval/vector_store.py) - no path
    # setting needed. qdrant_collection is still used as the in-memory collection name.
    qdrant_collection: str = Field(default="support_knowledge_base", alias="QDRANT_COLLECTION")

    # LLM provider
    llm_provider: str = Field(default="mock", alias="LLM_PROVIDER")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    groq_model: str = Field(default="openai/gpt-oss-120b", alias="GROQ_MODEL")
    # Comma-separated Groq models tried, in order, when the primary LLM call fails (quota, outage,
    # timeout). Empty by default: a weaker model can invent facts, so the safe default is to fall
    # straight to the deterministic provider and escalate. See docs/LIMITATIONS.md #22.
    groq_fallback_models: str = Field(default="", alias="GROQ_FALLBACK_MODELS")
    # low | medium | high for reasoning models (gpt-oss, qwen3); empty = the provider default. Reasoning
    # tokens cost latency AND daily quota: in a short test "low" cut a reply's completion tokens from
    # 185 to 77. Opt-in until measured on the demo scenarios. See docs/LIMITATIONS.md #22.
    groq_reasoning_effort: str = Field(default="low", alias="GROQ_REASONING_EFFORT")
    llama_adapter_path: str = Field(
        default="finetuning/output/llama3-8b-support-lora", alias="LLAMA_ADAPTER_PATH"
    )
    llama_base_model: str = Field(
        default="meta-llama/Meta-Llama-3-8B-Instruct", alias="LLAMA_BASE_MODEL"
    )
    llm_model: str = Field(default="claude-sonnet-4-6", alias="LLM_MODEL")
    llm_max_tokens: int = Field(default=1024, alias="LLM_MAX_TOKENS")
    llm_timeout_seconds: int = Field(default=30, alias="LLM_TIMEOUT_SECONDS")

    # Confidence / escalation
    escalation_confidence_threshold: float = Field(
        default=0.55, alias="ESCALATION_CONFIDENCE_THRESHOLD"
    )

    # Translation
    translation_provider: str = Field(default="deep_translator", alias="TRANSLATION_PROVIDER")
    default_response_language: str = Field(default="en", alias="DEFAULT_RESPONSE_LANGUAGE")
    # Bounds a single live-translation-API call (neither deep-translator backend exposes a
    # native timeout parameter - see backend/services/translation.py). Kept short because
    # this sits inside the PR-1 response-time budget (<3s) - see docs/DECISIONS.md.
    translation_timeout_seconds: float = Field(default=2.5, alias="TRANSLATION_TIMEOUT_SECONDS")

    # Retrieval
    # embedding_provider: "fastembed" (real pretrained embeddings, default - requires
    # network access to huggingface.co on first use) or "lsa" (offline fallback, fit on
    # the knowledge base corpus, no downloads required). Falls back to "lsa" automatically
    # with a logged warning if "fastembed" fails to initialize - see
    # backend/retrieval/embeddings.py.
    embedding_provider: str = Field(default="fastembed", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    retrieval_top_k: int = Field(default=5, alias="RETRIEVAL_TOP_K")
    hybrid_alpha: float = Field(default=0.7, alias="HYBRID_ALPHA")

    # Security (Section 5.4: "production security hardening pass"). Unset by default so
    # the existing open demo keeps working untouched - see backend/core/security.py.
    api_key: str | None = Field(default=None, alias="API_KEY")
    rate_limit_per_minute: int = Field(default=30, alias="RATE_LIMIT_PER_MINUTE")
    # "memory" (per-process, default) or "redis" (shared across replicas; falls back to memory
    # if Redis is unreachable) - see backend/core/rate_limit.py.
    rate_limit_backend: str = Field(default="memory", alias="RATE_LIMIT_BACKEND")

    # Intent classification (backend/services/intent_classifier.py): "keyword" (the original
    # rules, default), "learned" (TF-IDF + logistic regression trained on dataset v2), or
    # "hybrid" (rules first, the learned model only where the rules found nothing).
    intent_classifier: str = Field(default="keyword", alias="INTENT_CLASSIFIER")
    intent_confidence_threshold: float = Field(default=0.35, alias="INTENT_CONFIDENCE_THRESHOLD")

    # Order privacy (backend/services/order_verification.py): "off" (default, the open demo
    # behaviour) or "email" (the customer must give the email on the order before any detail is shown).
    order_verification: str = Field(default="off", alias="ORDER_VERIFICATION")

    # Escalation fix (docs/LIMITATIONS.md #24). 0 = off. When > 0, a query whose best document is less similar
    # than this (raw cosine, bge-small embeddings only) is escalated: the relative confidence score cannot
    # do this. 0.60 caught every off-topic test query while escalating ~1% of in-scope ones.
    escalation_min_similarity: float = Field(default=0.0, alias="ESCALATION_MIN_SIMILARITY")
    # "on" (default) escalates when the customer explicitly asks for a person (backend/guardrails/handoff.py)
    human_handoff: str = Field(default="on", alias="HUMAN_HANDOFF")
    # "on" checks every reply for numbers/order statuses the model was not given (backend/guardrails/fact_check.py)
    reply_fact_check: str = Field(default="off", alias="REPLY_FACT_CHECK")
    cors_allowed_origins: str = Field(default="*", alias="CORS_ALLOWED_ORIGINS")

    # Knowledge-base re-indexing (Section 5.4 / WBS 1.3.6-1.3.7: event-driven re-indexing
    # via Redis Streams - see backend/services/kb_events.py).
    kb_updates_stream: str = Field(default="kb:updates", alias="KB_UPDATES_STREAM")
    kb_reindex_consumer_group: str = Field(default="kb-reindexer", alias="KB_REINDEX_CONSUMER_GROUP")

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def groq_fallback_model_list(self) -> list[str]:
        return [m.strip() for m in self.groq_fallback_models.split(",") if m.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_allowed_origins == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Settings are cached - env is read once per process, not on every access."""
    return Settings()


settings = get_settings()
