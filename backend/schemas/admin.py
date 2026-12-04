"""Request/response schemas for the knowledge-base admin endpoints (backend/api/admin.py)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class KnowledgeDocumentCreate(BaseModel):
    category: str = Field(..., min_length=1, max_length=32)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    language: str = Field(default="en", max_length=8)


class KnowledgeDocumentUpdate(BaseModel):
    category: str | None = Field(default=None, min_length=1, max_length=32)
    title: str | None = Field(default=None, min_length=1, max_length=200)
    content: str | None = Field(default=None, min_length=1)
    is_active: bool | None = None


class KnowledgeDocumentOut(BaseModel):
    id: int
    category: str
    title: str
    content: str
    language: str
    is_active: bool
