"""
Dense embedding generation for the vector-search half of hybrid retrieval.

Same provider-abstraction pattern as backend/core/llm_provider.py, for an analogous reason:
the AI-sandbox environment this project was originally built in has no network route to
huggingface.co (confirmed via direct connection test - a real, verified constraint of that
one environment, not of this system in general). Most real machines - including a normal
laptop with regular internet access - CAN reach it, so this is a case where the "prototype
compromise" from the original build is fully undoable outside that specific sandbox.

Providers:
  - FastEmbedProvider: real pretrained embeddings (fastembed, ONNX-based - deliberately not
    sentence-transformers, which pulls in a full CUDA-enabled PyTorch build unnecessary for
    CPU inference and meaningfully bloats the Docker image for no benefit here). This is the
    default and will be used automatically wherever huggingface.co is reachable.
  - LSAEmbeddingProvider: the offline fallback (TF-IDF + Truncated SVD, fit on the actual
    knowledge base corpus at index-build time, no external downloads). Used automatically,
    with a logged warning, if FastEmbedProvider fails to initialize - e.g. no network route
    to huggingface.co, which is exactly what happens in the original build sandbox.

Both implement the same interface, so vector_store.py and hybrid_retriever.py never know or
care which one is active - embed_texts/embed_query/embedding_dimension behave identically
either way, just with different retrieval quality behind them.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

_LSA_DEFAULT_DIMENSIONS = 128

# get_embedding_provider() returns one process-wide singleton, mutated in place by every
# prepare()/embed() call - correct for a single-threaded script, but not once
# backend/services/kb_reindex_consumer.py started rebuilding the index from a background
# thread (asyncio.to_thread) while a concurrent /api/chat request can call embed_query() at
# the same time. Found via a genuinely flaky test (AttributeError: TruncatedSVD has no
# attribute 'components_' - a read landing mid-fit), not hypothesized - see docs/DECISIONS.md.
# Serializing here is cheap: LSA fitting is sub-second at this corpus size (this module's own
# docstring), and FastEmbed's ONNX inference per call is fast enough that brief serialization
# is a non-issue compared to the correctness this buys.
_provider_lock = threading.Lock()


class EmbeddingProvider(ABC):
    name: str = "base"

    def prepare(self, corpus: list[str]) -> None:
        """Called once with the full knowledge-base corpus before the provider is used.
        Pretrained providers no-op here; a locally-fit provider (LSA) does its fitting.
        Default no-op so most providers don't need to implement this at all."""

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @abstractmethod
    def dimension(self) -> int:
        raise NotImplementedError


class FastEmbedProvider(EmbeddingProvider):
    """Real pretrained embeddings via fastembed. Requires network access to download the
    model from huggingface.co on first use - not available in the original build sandbox,
    but expected to work on a normal internet connection."""

    name = "fastembed"

    def __init__(self) -> None:
        from fastembed import TextEmbedding  # imported lazily; not a hard dependency for LSA-only setups

        logger.info("loading_fastembed_model", model=settings.embedding_model)
        self._model = TextEmbedding(model_name=settings.embedding_model)
        # Determine dimension empirically rather than hardcoding - avoids a silent mismatch
        # if EMBEDDING_MODEL is changed to a model with different output dimensions.
        self._dim = len(list(self._model.embed(["dimension probe"]))[0])

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def dimension(self) -> int:
        return self._dim


class LSAEmbeddingProvider(EmbeddingProvider):
    """Offline fallback: TF-IDF + Truncated SVD, fit fresh on the corpus every time
    `prepare()` is called. Fitting is cheap at this corpus size (well under a second for
    ~50-100 documents), so there's no need to persist a fitted model across process
    restarts - each app startup / index rebuild just refits, which is simpler and removes
    an entire "did you remember to run the fit step first" failure mode."""

    name = "lsa"

    def __init__(self, n_components: int = _LSA_DEFAULT_DIMENSIONS):
        self.n_components = n_components
        self._vectorizer: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None

    def prepare(self, corpus: list[str]) -> None:
        n_components = min(self.n_components, max(2, len(corpus) - 1))
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        tfidf_matrix = self._vectorizer.fit_transform(corpus)
        self._svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._svd.fit(tfidf_matrix)
        self.n_components = n_components
        logger.info("lsa_embedder_fit", corpus_size=len(corpus), dimensions=n_components)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self._svd is None:
            raise RuntimeError("LSAEmbeddingProvider.prepare() must be called before embed()")
        tfidf_matrix = self._vectorizer.transform(texts)
        vectors = self._svd.transform(tfidf_matrix)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms  # L2-normalize for well-behaved cosine similarity
        return vectors.tolist()

    def dimension(self) -> int:
        return self.n_components


_provider: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    """Factory with graceful fallback: tries the configured provider (default 'fastembed'),
    and falls back to the offline LSA provider - with a logged warning, not a silent
    swallow - if it fails to initialize. This is the exact same pattern as
    backend/core/llm_provider.py's get_llm_provider(), for the same reason: a misconfigured
    or network-restricted environment should degrade gracefully, not crash the app."""
    global _provider
    if _provider is not None:
        return _provider

    requested = settings.embedding_provider
    if requested == "fastembed":
        try:
            _provider = FastEmbedProvider()
            logger.info("embedding_provider_selected", provider="fastembed")
            return _provider
        except Exception as exc:
            logger.warning(
                "embedding_provider_fallback_to_lsa",
                requested_provider="fastembed",
                error=str(exc),
            )
    _provider = LSAEmbeddingProvider()
    logger.info("embedding_provider_selected", provider="lsa")
    return _provider


def prepare_embedding_corpus(corpus: list[str]) -> None:
    """Called once by HybridRetriever.build() with the full knowledge-base text before
    any embedding happens - lets whichever provider is active do its one-time setup."""
    with _provider_lock:
        get_embedding_provider().prepare(corpus)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    with _provider_lock:
        return get_embedding_provider().embed(texts)


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def embedding_dimension() -> int:
    return get_embedding_provider().dimension()
