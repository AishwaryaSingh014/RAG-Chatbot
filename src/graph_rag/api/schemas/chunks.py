"""Request/response models for the chunks routes."""

from __future__ import annotations

from pydantic import BaseModel

from graph_rag.db.enums import ChunkContentType, PageSource


class ChunkOut(BaseModel):
    model_config = {"from_attributes": True}

    id: int
    document_id: int
    chunk_index: int
    content: str
    content_type: ChunkContentType
    heading_path: str | None
    heading_level: int | None
    page_no: int | None
    page_source: PageSource
    """How much to trust `page_no`. A UI must not render "p. 7" for an inferred page."""
    token_count: int
    char_count: int
    embedding_model: str


class ChunkPage(BaseModel):
    document_id: int
    total: int
    limit: int
    offset: int
    chunks: list[ChunkOut]
