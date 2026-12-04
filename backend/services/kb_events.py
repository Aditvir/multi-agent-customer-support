"""
Redis Streams publisher for knowledge-base change events (Section 5.4 / WBS 1.3.6-1.3.7,
docs/LIMITATIONS.md #9: "Redis Streams event-driven re-indexing: descoped to a manual
script"). This module is the "descoped" half resolved - the manual script
(scripts/build_index.py) remains as a cold-start/debug tool, but routine re-indexing
after a knowledge-base write no longer needs an app restart or a manual run.

Publishing is sync (admin endpoints, like the rest of this codebase's API layer, are sync
functions) and deliberately fails soft: a Redis outage must not turn a successful
knowledge-base write into a failed admin request (same NFR-9 "tolerate failures without
complete shutdown" reasoning applied elsewhere, e.g. backend/api/chat.py's persistence
try/except). Worst case, the index is stale until Redis is back or
scripts/build_index.py is run manually - the same staleness window this system already
lived with before this module existed.
"""
from __future__ import annotations

import redis

from backend.core.config import settings
from backend.core.logging import get_logger

logger = get_logger(__name__)

_sync_client: redis.Redis | None = None


def _client() -> redis.Redis:
    global _sync_client
    if _sync_client is None:
        _sync_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    return _sync_client


def publish_kb_updated(reason: str, document_id: int | None = None) -> None:
    """Call after any committed write to `knowledge_documents` (create/update/deactivate).
    Best-effort: logs and returns on failure rather than raising."""
    fields = {"reason": reason}
    if document_id is not None:
        fields["document_id"] = str(document_id)
    try:
        # Approximate trimming (the "~"-equivalent maxlen, not exact) is the standard,
        # cheap way to cap an unbounded stream - this one only ever needs the most recent
        # handful of events since the consumer always does a full rebuild, not a replay.
        _client().xadd(settings.kb_updates_stream, fields, maxlen=1000, approximate=True)
        logger.info("kb_update_published", reason=reason, document_id=document_id)
    except redis.RedisError:
        logger.error("kb_update_publish_failed", reason=reason, document_id=document_id, exc_info=True)
