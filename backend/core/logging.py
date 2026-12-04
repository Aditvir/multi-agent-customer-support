"""
Structured logging setup (structlog).

Every log line is emitted as JSON with a timestamp, log level, event name, and
whatever key-value context the caller attaches (e.g. conversation_id, agent, latency_ms).
This satisfies NFR-10 (audit logs for all activities) from the project's requirements doc
in a way that's actually queryable, rather than free-text log lines.
"""
from __future__ import annotations

import logging
import sys

import structlog

from backend.core.config import settings


def configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.BoundLogger:
    return structlog.get_logger(name)
