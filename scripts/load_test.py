"""
Load test for PR-5 ("the system shall support concurrent request processing") and PR-7
("system performance shall remain stable under increased load conditions") - Table 5,
Performance Requirements. Previously unmeasured (docs/LIMITATIONS.md).

Fires concurrent POST /api/chat requests against the real FastAPI app via TestClient, which
runs the app's sync endpoint through FastAPI's real thread-pool execution path - genuine
concurrent handler execution against real PostgreSQL and Redis, not simulated.

Two phases:
  1. Concurrency phase: rate limiting temporarily raised so this measures the pipeline's
     actual concurrent-request handling (PR-5/PR-7), not backend/core/rate_limit.py's own
     throttling behaviour.
  2. Rate-limit phase: default limit restored, confirms the system degrades gracefully (429)
     rather than crashing once a client exceeds its budget - NFR-9 under load.

Usage:
    venv/bin/python scripts/load_test.py
"""
from __future__ import annotations

import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.core.logging import configure_logging  # noqa: E402
from backend.core.rate_limit import _chat_limiter  # noqa: E402
from backend.main import app  # noqa: E402

QUERIES = [
    "My package is delayed, can I get a refund? My order ID is ORD10007",
    "I want to cancel my order ORD10012",
    "What is your return policy for electronics?",
    "I received the wrong item, order ORD10020",
    "Where is my order ORD10005?",
    "Do you offer same day delivery?",
    "My order ORD10030 arrived damaged",
    "How long does a refund take to process?",
]


def _fire(client: TestClient, message: str) -> tuple[int, float]:
    start = time.perf_counter()
    resp = client.post("/api/chat", json={"message": message})
    elapsed_ms = (time.perf_counter() - start) * 1000
    return resp.status_code, elapsed_ms


def run_concurrency_phase(client: TestClient, concurrency: int, total_requests: int) -> None:
    original_limit = _chat_limiter.limit
    _chat_limiter.limit = total_requests + concurrency  # headroom: measure the pipeline, not the limiter
    try:
        results: list[tuple[int, float]] = []
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(_fire, client, QUERIES[i % len(QUERIES)]) for i in range(total_requests)
            ]
            for f in as_completed(futures):
                results.append(f.result())
    finally:
        _chat_limiter.limit = original_limit
        _chat_limiter._hits.clear()  # this phase's own traffic must not count against phase 2's budget

    statuses = [s for s, _ in results]
    latencies = sorted(ms for _, ms in results)
    success = sum(1 for s in statuses if s == 200)
    n = len(latencies)

    print(f"\n=== Concurrency phase: {total_requests} requests, {concurrency} concurrent workers ===")
    print(f"  success: {success}/{n} ({success / n:.1%})")
    print(f"  avg latency: {statistics.mean(latencies):.1f} ms")
    print(
        f"  p50: {latencies[n // 2]:.1f} ms   p95: {latencies[int(n * 0.95)]:.1f} ms   "
        f"max: {latencies[-1]:.1f} ms"
    )
    non_200 = sorted(set(s for s in statuses if s != 200))
    if non_200:
        print(f"  non-200 statuses observed: {non_200}")
    print(f"  PR-5 (handles concurrent requests without failure): {'PASS' if success == n else 'FAIL'}")
    print(f"  PR-7 (stable under load - no crash, no 5xx): {'PASS' if all(s < 500 for s in statuses) else 'FAIL'}")


def run_rate_limit_phase(client: TestClient, burst_size: int) -> None:
    limit = _chat_limiter.limit
    print(f"\n=== Rate-limit phase: {burst_size} rapid sequential requests at default limit ({limit}/min) ===")
    statuses = [_fire(client, QUERIES[i % len(QUERIES)])[0] for i in range(burst_size)]
    ok = sum(1 for s in statuses if s == 200)
    throttled = sum(1 for s in statuses if s == 429)
    crashed = sum(1 for s in statuses if s >= 500)
    print(f"  200 OK: {ok}   429 (rate limited): {throttled}   5xx (crash): {crashed}")
    verdict = (
        "PASS - degrades to 429, never crashes" if crashed == 0 and throttled > 0
        else "INCONCLUSIVE - burst size too small to trigger the limit" if throttled == 0
        else "FAIL"
    )
    print(f"  NFR-9 (tolerate failures without complete shutdown) under load: {verdict}")


if __name__ == "__main__":
    configure_logging()
    with TestClient(app) as client:
        client.post("/api/chat", json={"message": "hello"})  # warm-up, not measured
        run_concurrency_phase(client, concurrency=10, total_requests=50)
        run_rate_limit_phase(client, burst_size=35)  # > default 30/min
