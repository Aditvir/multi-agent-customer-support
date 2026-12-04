"""Unit tests for backend/core/rate_limit.py's SlidingWindowRateLimiter."""
from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.rate_limit import SlidingWindowRateLimiter  # noqa: E402


class TestSlidingWindowRateLimiter:
    def test_allows_requests_up_to_the_limit(self):
        limiter = SlidingWindowRateLimiter(limit=3, window_seconds=60)
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is True

    def test_rejects_requests_beyond_the_limit(self):
        limiter = SlidingWindowRateLimiter(limit=2, window_seconds=60)
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is False

    def test_keys_are_independent(self):
        limiter = SlidingWindowRateLimiter(limit=1, window_seconds=60)
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-b") is True  # a different key, own budget
        assert limiter.allow("client-a") is False

    def test_old_hits_fall_out_of_the_window(self):
        limiter = SlidingWindowRateLimiter(limit=1, window_seconds=0.2)   # wide margins: timer resolution varies by OS
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is False
        time.sleep(0.4)
        assert limiter.allow("client-a") is True


# --------------------------------------------------------------------------------------
# Redis-backed limiter. fakeredis (with lupa) executes the real Lua script, so these tests
# exercise the actual atomic check-and-record logic, not a Python re-implementation of it.
# --------------------------------------------------------------------------------------
import fakeredis  # noqa: E402
import pytest  # noqa: E402
import redis  # noqa: E402

from backend.core import rate_limit  # noqa: E402
from backend.core.rate_limit import RedisSlidingWindowRateLimiter  # noqa: E402


class TestRedisSlidingWindowRateLimiter:
    def test_allows_up_to_the_limit_then_rejects(self):
        limiter = RedisSlidingWindowRateLimiter(limit=3, window_seconds=60, client=fakeredis.FakeRedis())
        assert [limiter.allow("client-a") for _ in range(5)] == [True, True, True, False, False]

    def test_keys_are_independent(self):
        limiter = RedisSlidingWindowRateLimiter(limit=1, window_seconds=60, client=fakeredis.FakeRedis())
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-b") is True
        assert limiter.allow("client-a") is False

    def test_old_hits_fall_out_of_the_window(self):
        limiter = RedisSlidingWindowRateLimiter(limit=1, window_seconds=0.2, client=fakeredis.FakeRedis())
        assert limiter.allow("client-a") is True
        assert limiter.allow("client-a") is False
        time.sleep(0.3)
        assert limiter.allow("client-a") is True

    def test_two_replicas_share_one_budget(self):
        """The reason this backend exists: with per-process counters each of two replicas would
        admit 3 requests (6 total); sharing Redis, the combined total is still 3."""
        server = fakeredis.FakeServer()
        replica_1 = RedisSlidingWindowRateLimiter(limit=3, client=fakeredis.FakeRedis(server=server))
        replica_2 = RedisSlidingWindowRateLimiter(limit=3, client=fakeredis.FakeRedis(server=server))
        results = [replica_1.allow("c"), replica_2.allow("c"), replica_1.allow("c"),
                   replica_2.allow("c"), replica_1.allow("c")]
        assert results.count(True) == 3

        in_memory = [SlidingWindowRateLimiter(limit=3), SlidingWindowRateLimiter(limit=3)]
        assert sum(in_memory[i % 2].allow("c") for i in range(6)) == 6   # the limitation being fixed

    def test_redis_outage_falls_back_to_the_in_memory_limiter(self):
        class BrokenRedis:
            def eval(self, *args, **kwargs):
                raise redis.ConnectionError("redis is down")

        limiter = RedisSlidingWindowRateLimiter(limit=2, client=BrokenRedis())
        assert [limiter.allow("c") for _ in range(3)] == [True, True, False]   # still limited, not open and not 500

    def test_backend_setting_selects_the_limiter(self, monkeypatch):
        monkeypatch.setattr(rate_limit.settings, "rate_limit_backend", "memory")
        assert isinstance(rate_limit._build_chat_limiter(), SlidingWindowRateLimiter)
        monkeypatch.setattr(rate_limit.settings, "rate_limit_backend", "redis")
        assert isinstance(rate_limit._build_chat_limiter(), RedisSlidingWindowRateLimiter)
