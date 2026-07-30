"""Job status routes. Read-only: every status transition belongs to the worker."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from graph_rag.api.errors import JobNotFound
from graph_rag.api.schemas.jobs import JobOut
from graph_rag.config import settings
from graph_rag.db.base import get_db
from graph_rag.db.repository import get_job, list_jobs

router = APIRouter(prefix=f"{settings.API_PREFIX}/jobs", tags=["jobs"])


@router.get("", response_model=list[JobOut])
def list_all(
    status: str | None = Query(
        None, pattern="^(queued|running|succeeded|skipped|failed)$"
    ),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[JobOut]:
    rows, _total = list_jobs(db, status=status, limit=limit, offset=offset)
    return [JobOut.model_validate(row) for row in rows]


@router.get("/{job_id}", response_model=JobOut)
def get_one(job_id: int, db: Session = Depends(get_db)) -> JobOut:
    """The polling endpoint.

    `status` is truthful while work is in flight, not only after it finishes: the worker
    commits the RUNNING transition in its own transaction before starting the parse.
    """
    job = get_job(db, job_id)
    if job is None:
        raise JobNotFound(f"no job with id {job_id}")
    return JobOut.model_validate(job)
