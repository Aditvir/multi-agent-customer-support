"""
GET /api/health - liveness/readiness check (NFR-3: high availability).

The original version only checked that the in-memory agent graph was built at startup -
true forever after a successful boot, regardless of whether Postgres or Redis later went
down. That made it unable to do the one thing a health check exists for: tell an operator,
a Docker healthcheck, or a future load balancer that something is actually wrong. Found
while reviewing today's other work, not report-scoped - but Redis in particular went from
"provisioned but unused" to load-bearing infrastructure (backend/services/kb_events.py,
kb_reindex_consumer.py) earlier today, which made this blind spot bigger than it used to be.

Status code vs. body detail, deliberately different signals:
- HTTP 503 only when the agent graph itself isn't built yet (startup still in progress) -
  the one state where this process genuinely cannot serve any request at all. The original
  implementation returned 200 OK even for this "starting" case, which is also fixed here.
- HTTP 200 whenever the graph IS ready, even if Postgres or Redis are individually
  unreachable - because this system is deliberately built to degrade gracefully, not
  fail closed, when either goes down (backend/api/chat.py's OperationalError handling,
  backend/services/order_lookup.py's OrderLookupUnavailable path, backend/services/
  kb_events.py's best-effort publish). Returning 503 here would make a container
  orchestrator kill or stop routing to an instance that is, by design, still doing useful
  work - the wrong operational behaviour for this specific resilience design. The body's
  per-component "ok"/"unreachable" fields exist precisely so a human or a dashboard can
  still see the degradation without an orchestrator overreacting to it.
"""
from __future__ import annotations

import redis
from fastapi import APIRouter, Request, Response
from sqlalchemy import text

from backend.core.config import settings
from backend.db.session import SessionLocal

router = APIRouter(prefix="/api", tags=["health"])


def _check_database() -> bool:
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
    finally:
        db.close()


def _check_redis() -> bool:
    try:
        client = redis.Redis.from_url(settings.redis_url, socket_connect_timeout=1, socket_timeout=1)
        return bool(client.ping())
    except Exception:
        return False


@router.get("/health")
def health(request: Request, response: Response) -> dict:
    graph_ready = getattr(request.app.state, "support_graph", None) is not None
    if not graph_ready:
        response.status_code = 503
        return {"status": "starting", "agent_graph_ready": False, "database": "unknown", "redis": "unknown"}

    database_ok = _check_database()
    redis_ok = _check_redis()
    # Reflects the outcome of the most recent real LLM call, so it costs no LLM request. "unknown"
    # until the first call, and for providers that do not track it (the mock never fails).
    last_ok = getattr(getattr(request.app.state, "llm_provider", None), "last_primary_ok", None)
    llm = "unknown" if last_ok is None else "ok" if last_ok else "degraded"

    return {
        "status": "ok" if (database_ok and redis_ok and llm != "degraded") else "degraded",
        "agent_graph_ready": True,
        "database": "ok" if database_ok else "unreachable",
        "redis": "ok" if redis_ok else "unreachable",
        "llm": llm,
    }
