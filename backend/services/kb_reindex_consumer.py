"""
Background consumer for the `kb:updates` Redis Stream (backend/services/kb_events.py) -
the event-driven half of Section 5.4 / WBS 1.3.6-1.3.7's auto-re-indexing objective.

Runs as an asyncio task started from backend/main.py's lifespan handler, for the lifetime
of the process. On each event, rebuilds the SAME HybridRetriever instance the agent graph
already holds a reference to (backend/agents/retrieval_agent.py closes over it) - `.build()`
replaces that instance's internal BM25/vector index in place, so a running server picks up
a knowledge-base change without a restart and without rebuilding the LangGraph graph itself.

A consumer group (not a plain XREAD) is used so a message is only considered handled once
XACK'd - if re-indexing raises partway through, the message is left pending and will be
redelivered to this same consumer the next time it reads, rather than silently lost.
"""
from __future__ import annotations

import asyncio

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from backend.core.config import settings
from backend.core.logging import get_logger
from backend.retrieval.hybrid_retriever import HybridRetriever
from scripts.build_index import load_active_documents

logger = get_logger(__name__)

_CONSUMER_NAME = "kb-reindexer-1"
_BLOCK_MS = 2000


async def _ensure_consumer_group(client: aioredis.Redis) -> None:
    try:
        await client.xgroup_create(
            name=settings.kb_updates_stream,
            groupname=settings.kb_reindex_consumer_group,
            id="0",
            mkstream=True,
        )
    except ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


async def run_kb_reindex_consumer(retriever: HybridRetriever, stop_event: asyncio.Event) -> None:
    client = aioredis.Redis.from_url(settings.redis_url, decode_responses=True)
    try:
        await _ensure_consumer_group(client)
        logger.info("kb_reindex_consumer_started", stream=settings.kb_updates_stream)

        while not stop_event.is_set():
            try:
                response = await client.xreadgroup(
                    groupname=settings.kb_reindex_consumer_group,
                    consumername=_CONSUMER_NAME,
                    streams={settings.kb_updates_stream: ">"},
                    count=10,
                    block=_BLOCK_MS,
                )
            except Exception:
                logger.error("kb_reindex_consumer_read_failed", exc_info=True)
                await asyncio.sleep(1)
                continue

            if not response:
                continue

            for _stream_name, messages in response:
                await _handle_batch(client, retriever, messages)
    finally:
        await client.aclose()
        logger.info("kb_reindex_consumer_stopped")


async def _handle_batch(client: aioredis.Redis, retriever: HybridRetriever, messages: list) -> None:
    message_ids = [message_id for message_id, _fields in messages]
    try:
        documents = await asyncio.to_thread(load_active_documents)
        await asyncio.to_thread(retriever.build, documents)
        logger.info("kb_reindex_consumer_rebuilt_index", event_count=len(messages), document_count=len(documents))
    except Exception:
        logger.error("kb_reindex_consumer_rebuild_failed", exc_info=True)
        return  # leave unacknowledged - redelivered on next read

    await client.xack(settings.kb_updates_stream, settings.kb_reindex_consumer_group, *message_ids)
