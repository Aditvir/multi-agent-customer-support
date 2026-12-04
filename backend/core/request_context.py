"""
Per-request correlation ID.

Every log line emitted while handling a request - across every agent node and service call,
see backend/core/logging.py's structlog config, which already merges contextvars into every
log automatically - gets the same request_id with zero changes needed to any existing
`logger.info(...)` call site anywhere in the codebase. Without this, correlating "what
happened on this one customer interaction" across language detection, orchestration,
retrieval, action lookup, response generation, confidence scoring, and escalation meant
guessing from timestamps alone, in a system that otherwise treats structured, queryable
logging as a first-class concern (NFR-10).

Returned to the caller as the X-Request-ID response header, so an investigation can start
from either end - the header the client received, or the logs - and land on the same id. An
incoming X-Request-ID is honored rather than overwritten, so a caller that already has its
own trace id (e.g. a real e-commerce platform's own request tracing) gets that same id
threaded through this system's logs too, instead of two disconnected ids for one logical
interaction.
"""
from __future__ import annotations

import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)
        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        response.headers["X-Request-ID"] = request_id
        return response
