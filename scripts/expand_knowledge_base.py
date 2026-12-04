"""
Applies new entries from data/knowledge_base/kb_documents.json to an already-seeded
database (Section 5.4: "Expand the knowledge base beyond its current 32 documents...").

scripts/seed_db.py only seeds knowledge_documents when the table is empty - correct for
first-time setup, not for adding content to a database that already has data. This script
is the one-time companion for that case: it inserts only the titles in the JSON file not
already present in the table, then publishes a kb:updates event (backend/services/
kb_events.py) so a running server's background consumer picks up the change immediately,
same as backend/api/admin.py's write path.

Usage:
    venv/bin/python scripts/expand_knowledge_base.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.logging import configure_logging, get_logger  # noqa: E402
from backend.db.models import KnowledgeDocument  # noqa: E402
from backend.db.session import SessionLocal  # noqa: E402
from backend.services.kb_events import publish_kb_updated  # noqa: E402

logger = get_logger(__name__)


def apply_new_documents() -> int:
    kb_path = PROJECT_ROOT / "data" / "knowledge_base" / "kb_documents.json"
    documents = json.loads(kb_path.read_text())

    db = SessionLocal()
    try:
        existing_titles = {row.title for row in db.query(KnowledgeDocument.title).all()}
        new_docs = [d for d in documents if d["title"] not in existing_titles]
        for doc in new_docs:
            db.add(KnowledgeDocument(**doc))
        db.commit()
        for doc in new_docs:
            logger.info("knowledge_document_added", category=doc["category"], title=doc["title"])
        return len(new_docs)
    finally:
        db.close()


if __name__ == "__main__":
    configure_logging()
    added = apply_new_documents()
    print(f"\nAdded {added} new knowledge base document(s).")
    if added:
        publish_kb_updated(reason="knowledge_base_expanded")
        print("Published kb:updates event - any running server's background consumer will re-index shortly.")
    else:
        print("No new documents to add - kb_documents.json matches the database already.")
