"""
Builds the retrieval indices (embedding provider, Qdrant vector index, BM25 index) from
the active rows in `knowledge_documents`.

This is the manually-triggered stand-in for the report's Redis-Streams event-driven
auto-re-indexing pipeline (WBS 1.3.6/1.3.7) - see docs/LIMITATIONS.md for why the fully
automatic version is out of scope. Running this script IS the re-index operation.

Note: this script is now optional for day-to-day use - the app's own startup
(backend/main.py's lifespan handler) calls HybridRetriever.build() itself, which handles
embedding-provider setup internally. Run this script directly only when you want to
rebuild/inspect the index without starting the full API server.

Usage:
    venv/bin/python scripts/build_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.db.models import KnowledgeDocument  # noqa: E402
from backend.db.session import SessionLocal  # noqa: E402
from backend.retrieval.hybrid_retriever import HybridRetriever  # noqa: E402

logger = get_logger(__name__)


def load_active_documents() -> list[dict]:
    db = SessionLocal()
    try:
        rows = db.query(KnowledgeDocument).filter(KnowledgeDocument.is_active.is_(True)).all()
        return [
            {"id": row.id, "category": row.category, "title": row.title, "content": row.content}
            for row in rows
        ]
    finally:
        db.close()


def build_index() -> HybridRetriever:
    documents = load_active_documents()
    if not documents:
        raise RuntimeError(
            "No active knowledge_documents found. Run scripts/seed_db.py first."
        )

    logger.info("building_index", document_count=len(documents))
    retriever = HybridRetriever()
    retriever.build(documents)
    logger.info("index_build_complete")
    return retriever


if __name__ == "__main__":
    configure_logging()
    build_index()
