"""Request/response models for POST /api/search."""

from __future__ import annotations

from pydantic import BaseModel, Field

from graph_rag.config import settings
from graph_rag.db.enums import ChunkContentType, PageSource


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=settings.SEARCH_DEFAULT_K, ge=1, le=settings.SEARCH_MAX_K)
    document_id: int | None = None
    """Restrict to one document. Note the HNSW caveat documented on
    `db.vectors.search_chunks`: pgvector filters after the index scan."""


class SearchHit(BaseModel):
    chunk_id: int
    document_id: int
    score: float
    """1 - cosine distance. Meaningful because vectors are L2-normalised."""
    distance: float
    """The raw pgvector `<=>` value."""
    content: str
    content_type: ChunkContentType
    heading_path: str | None
    page_no: int | None
    page_source: PageSource
    token_count: int
    original_filename: str
    doc_format: str


class SearchResponse(BaseModel):
    query: str
    k: int
    embedding_model: str
    """Recorded so a caller can tell when results predate a model change."""
    results: list[SearchHit]
