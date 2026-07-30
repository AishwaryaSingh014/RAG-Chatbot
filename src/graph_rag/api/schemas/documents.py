"""Request/response models for the documents routes."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from graph_rag.db.enums import JobStatus


class DetectedFormatView(BaseModel):
    """Echoed back on upload so a client can see how the format was decided.

    `disagreement` and `confidence` are surfaced rather than hidden: a document whose
    extension lied is worth knowing about, and the POC's silent mis-detections were
    undiagnosable.
    """

    kind: str
    mime: str
    extension: str
    detector: str
    confidence: str
    disagreement: bool
    notes: list[str] = Field(default_factory=list)


class UploadAccepted(BaseModel):
    """202 response from POST /api/documents."""

    job_id: int
    document_id: int | None = None
    """Non-null immediately only when these bytes were already indexed."""
    sha256: str
    size_bytes: int
    filename: str
    status: JobStatus
    deduplicated: bool = False
    """True when the sha256 is already indexed, so the client can skip polling."""
    format: DetectedFormatView


class DocumentOut(BaseModel):
    model_config = {"from_attributes": True}

    id: int
    sha256: str
    original_filename: str
    byte_size: int
    mime_type: str | None
    doc_format: str
    page_count: int | None
    chunk_count: int
    table_chunk_count: int
    oversized_table_count: int
    """Table chunks over the model window, hence truncated by it. Queryable rather
    than silent."""
    is_truncated: bool
    truncation_note: str | None
    embedding_model: str | None
    embedding_dim: int | None
    indexed_at: datetime | None
    """NULL means not searchable."""
    created_at: datetime
    image_count: int = 0


class ContentOut(BaseModel):
    document_id: int
    content_md_path: str
    """Relative to ARTIFACT_ROOT. Absolute paths never leave the storage layer."""
    docling_json_path: str
    markdown: str
    char_count: int
