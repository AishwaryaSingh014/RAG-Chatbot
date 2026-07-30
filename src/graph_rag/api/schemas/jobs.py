"""Request/response models for the jobs routes."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel

from graph_rag.db.enums import JobErrorCode, JobStatus


class JobOut(BaseModel):
    model_config = {"from_attributes": True}

    id: int
    document_id: int | None
    sha256: str
    source_filename: str
    byte_size: int
    status: JobStatus
    error_code: JobErrorCode | None
    """The queryable reason. `error_detail` is supplementary prose and never
    load-bearing -- the POC had only the prose."""
    error_detail: str | None
    attempts: int
    max_attempts: int
    chunk_count: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
