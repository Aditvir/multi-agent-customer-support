"""
Knowledge-base admin endpoints: the write path for `knowledge_documents` that previously
had none (the table could only be populated via scripts/seed_db.py). Every write here
commits to Postgres - the source of truth, per backend/db/models.py's KnowledgeDocument
docstring - and then publishes a Redis Streams event (backend/services/kb_events.py) so the
running server's retrieval index picks up the change without a restart (Section 5.4 /
WBS 1.3.6-1.3.7).

Gated by backend/core/security.py's require_api_key: unlike POST /api/chat, there is no
pre-existing open behaviour to preserve here, so this new write surface is
secure-by-default rather than opt-in.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response

from backend.core.security import require_api_key
from backend.db.models import KnowledgeDocument
from backend.db.session import SessionLocal
from backend.schemas.admin import KnowledgeDocumentCreate, KnowledgeDocumentOut, KnowledgeDocumentUpdate
from backend.services.kb_events import publish_kb_updated

router = APIRouter(
    prefix="/api/admin/knowledge-documents",
    tags=["admin"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=list[KnowledgeDocumentOut])
def list_knowledge_documents() -> list[KnowledgeDocument]:
    db = SessionLocal()
    try:
        return db.query(KnowledgeDocument).order_by(KnowledgeDocument.id).all()
    finally:
        db.close()


@router.post("", response_model=KnowledgeDocumentOut, status_code=201)
def create_knowledge_document(payload: KnowledgeDocumentCreate) -> KnowledgeDocument:
    db = SessionLocal()
    try:
        document = KnowledgeDocument(**payload.model_dump())
        db.add(document)
        db.commit()
        db.refresh(document)
    finally:
        db.close()
    publish_kb_updated(reason="document_created", document_id=document.id)
    return document


@router.patch("/{document_id}", response_model=KnowledgeDocumentOut)
def update_knowledge_document(document_id: int, payload: KnowledgeDocumentUpdate) -> KnowledgeDocument:
    db = SessionLocal()
    try:
        document = db.get(KnowledgeDocument, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Knowledge document not found.")
        updates = payload.model_dump(exclude_unset=True)
        for field, value in updates.items():
            setattr(document, field, value)
        db.commit()
        db.refresh(document)
    finally:
        db.close()
    publish_kb_updated(reason="document_updated", document_id=document_id)
    return document


@router.delete("/{document_id}", status_code=204, response_model=None)
def deactivate_knowledge_document(document_id: int) -> Response:
    """Soft delete: sets is_active=False rather than removing the row, consistent with how
    the Retrieval Agent already filters on is_active (scripts/build_index.py) and keeps the
    audit trail intact."""
    db = SessionLocal()
    try:
        document = db.get(KnowledgeDocument, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Knowledge document not found.")
        document.is_active = False
        db.commit()
    finally:
        db.close()
    publish_kb_updated(reason="document_deactivated", document_id=document_id)
    return Response(status_code=204)
