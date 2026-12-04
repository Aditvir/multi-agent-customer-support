"""
In-memory sliding-window rate limiter (Section 5.4 security hardening pass: "rate
limiting" on the API surface).

A hand-rolled limiter rather than a new dependency (slowapi etc.), consistent with this
project's existing pattern of a small, in-house stand-in for a library dependency where a
full library is disproportionate for a prototype (see docs/LIMITATIONS.md #8, guardrails).

Two backends, chosen by RATE_LIMIT_BACKEND:
  - "memory" (default): per-process state. Correct for a single backend instance (what
    docker-compose.yml runs) but would under-count across replicas, since each process keeps
    its own window.
  - "redis": the window lives in Redis, so the limit holds across replicas. Falls back to
    the in-memory limiter, with a logged warning, if Redis is unreachable.
The dependency's call site is identical for both.
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque

import redis
from fastapi import HTTPException, Request, status

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)


class SlidingWindowRateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        hits = self._hits[key]
        cutoff = now - self.window_seconds
        while hits and hits[0] < cutoff:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True


# Atomic check-and-record, run inside Redis so concurrent backend replicas share one count.
# A sorted set per client holds one member per request, scored by Redis's own clock (TIME,
# not the app server's, so replicas with skewed clocks still agree). Check-then-add in
# Python would let two replicas both read "29 of 30" and both admit a request.
_REDIS_WINDOW_SCRIPT = """
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1000000
local window = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now - window)
if redis.call('ZCARD', KEYS[1]) >= limit then
    return 0
end
redis.call('ZADD', KEYS[1], now, ARGV[3])
redis.call('PEXPIRE', KEYS[1], math.ceil(window * 1000) + 1000)
return 1
"""


class RedisSlidingWindowRateLimiter:
    """Same contract as SlidingWindowRateLimiter, but the window lives in Redis so the limit
    holds across multiple backend replicas (the limitation docs/LIMITATIONS.md #13 called out).

    Degrades rather than fails: if Redis is unreachable it falls back to the per-process
    limiter, which is strictly better than rejecting every customer request or letting them
    all through unmetered (NFR-9, the same stance backend/api/health.py takes for a Redis
    outage)."""

    def __init__(
        self,
        limit: int,
        window_seconds: float = 60.0,
        client=None,
        fallback: SlidingWindowRateLimiter | None = None,
        key_prefix: str = "ratelimit:chat:",
    ) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._client = client
        self._fallback = fallback or SlidingWindowRateLimiter(limit, window_seconds)
        self._prefix = key_prefix
        self._last_warning = 0.0

    def _redis(self):
        if self._client is None:
            # Short timeouts: this sits on the request path, so a hung Redis must fail fast.
            self._client = redis.Redis.from_url(
                settings.redis_url, socket_timeout=0.25, socket_connect_timeout=0.25
            )
        return self._client

    def allow(self, key: str) -> bool:
        try:
            result = self._redis().eval(
                _REDIS_WINDOW_SCRIPT, 1, self._prefix + key,
                self.window_seconds, self.limit, uuid.uuid4().hex,
            )
            return bool(int(result))
        except redis.RedisError:
            now = time.monotonic()
            if now - self._last_warning > 60:  # one warning a minute, not one per request
                logger.warning("rate_limit_redis_unavailable_using_in_memory_fallback", exc_info=True)
                self._last_warning = now
            self._fallback.limit = self.limit
            return self._fallback.allow(key)


def _build_chat_limiter() -> SlidingWindowRateLimiter | RedisSlidingWindowRateLimiter:
    memory = SlidingWindowRateLimiter(limit=settings.rate_limit_per_minute, window_seconds=60.0)
    if settings.rate_limit_backend == "redis":
        return RedisSlidingWindowRateLimiter(
            limit=settings.rate_limit_per_minute, window_seconds=60.0, fallback=memory
        )
    return memory


_chat_limiter = _build_chat_limiter()


def enforce_chat_rate_limit(request: Request) -> None:
    """FastAPI dependency. Keyed by client IP - adequate for the demo deployment (no proxy
    in front of it that would require trusting an X-Forwarded-For header instead)."""
    client_key = request.client.host if request.client else "unknown"
    if not _chat_limiter.allow(client_key):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: max {settings.rate_limit_per_minute} requests/minute.",
        )
