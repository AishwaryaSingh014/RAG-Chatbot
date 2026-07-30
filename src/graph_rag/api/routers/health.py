"""Liveness and statistics."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from graph_rag.chat import ollama_client
from graph_rag.config import settings
from graph_rag.db.base import get_db
from graph_rag.db.repository import database_ready, stats
from graph_rag.parsing import docling_engine
from graph_rag.worker import jobqueue, runner

router = APIRouter(tags=["health"])


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    """Everything a caller needs to know whether ingestion will actually work.

    Includes `docling.ocr_models.language_selection_effective`, which reports the one
    non-obvious footgun: `DOCLING_OCR_LANGS` is inert unless `DOCLING_ARTIFACTS_PATH`
    is set, because docling only resolves the language to a model set when it has a
    local artifacts directory.

    `status` stays "ok" when Ollama is absent, deliberately. Ingestion, search and every
    route except `/api/chat` work with no model server at all, so "can I generate" and
    "am I alive" are two different questions -- and conflating them would make this
    endpoint useless as a liveness probe. `ollama.reachable` is the field to look at.
    """
    engine = docling_engine.health()
    return {
        "status": "ok",
        "database": database_ready(db),
        "worker_running": runner.is_running(),
        "queue_depth": jobqueue.queue_depth(),
        "artifact_root": settings.ARTIFACT_ROOT,
        "docling": engine,
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "ollama": ollama_client.health(),
    }


@router.get(f"{settings.API_PREFIX}/stats")
def get_stats(db: Session = Depends(get_db)) -> dict:
    return stats(db)
