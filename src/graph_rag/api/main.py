"""The FastAPI application and its lifespan.

Startup order is load-bearing, not incidental:

    1. configure_logging()          so everything after this is visible
    2. artifacts.ensure_root()      a misconfigured ARTIFACT_ROOT fails at BOOT rather
                                    than on the first upload
    3. ensure_ready()               load handlers, then assert every phase-1 format in
                                    the FORMATS table has one -- a missing handler is a
                                    startup failure naming the format
    4. reconcile_orphans()          re-enqueue work stranded by the previous process,
                                    BEFORE the worker starts looking for it
    5. start_worker()               the daemon thread
    6. warm docling (background)    boot is not blocked, but the first upload does not
                                    pay a 30-second model load either

`--workers 1` is required, not preferred: the worker thread, the queue, the Docling
converter and the embedding model all live in-process. N uvicorn workers would mean N
queues, N converters, N models and N reconcilers racing the same rows. That is checked
loudly at startup rather than left in a comment nobody reads.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from graph_rag.api.errors import register_exception_handlers
from graph_rag.api.routers import chat, documents, health, jobs, search
from graph_rag.chat import ollama_client
from graph_rag.config import settings
from graph_rag.config.logging import configure_logging, log_event
from graph_rag.parsing import docling_engine
from graph_rag.parsing.orchestrator import ensure_ready
from graph_rag.storage import artifacts
from graph_rag.worker import reconciler
from graph_rag.worker.runner import start_worker, stop_worker


def _check_single_worker() -> None:
    """Warn loudly if uvicorn was told to run more than one worker process."""
    configured = os.getenv("WEB_CONCURRENCY") or os.getenv("UVICORN_WORKERS")
    if configured and configured.strip() not in ("", "1"):
        log_event(
            logging.WARNING,
            "multiple_uvicorn_workers_detected",
            web_concurrency=configured,
            problem=(
                "the job queue, Docling converter and embedding model are all "
                "in-process; N workers means N queues and N reconcilers racing the "
                "same rows"
            ),
            fix="run with --workers 1",
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    _check_single_worker()

    artifacts.ensure_root()
    ensure_ready()

    try:
        reconciler.reconcile_orphans()
    except Exception as exc:  # noqa: BLE001 - a database blip must not prevent boot
        # The sweep will retry within WORKER_SWEEP_SECONDS, so this is recoverable.
        log_event(logging.ERROR, "reconcile_on_startup_failed", error=repr(exc))

    start_worker()

    if settings.DOCLING_WARM_ON_START:
        # A background thread: boot returns immediately, and /health reports `warm`
        # so a caller can tell whether the first upload will be slow.
        threading.Thread(
            target=docling_engine.warm, name="docling-warm", daemon=True
        ).start()

    if settings.CHAT_WARM_ON_START:
        # Defaults to FALSE, unlike the docling warm above: an absent Ollama is the
        # normal state on a fresh checkout, and boot must not log an error every time.
        # `warm()` never raises, so the thread cannot die with a traceback.
        threading.Thread(
            target=ollama_client.warm, name="ollama-warm", daemon=True
        ).start()

    log_event(
        logging.INFO,
        "application_started",
        artifact_root=settings.ARTIFACT_ROOT,
        api_prefix=settings.API_PREFIX,
    )
    try:
        yield
    finally:
        stop_worker()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Graph_RAG ingestion API",
        version="0.1.0",
        description=(
            "Upload a document, parse it with Docling, chunk it with LangChain, embed "
            "the chunks with BAAI/bge-base-en-v1.5, search them in Postgres/pgvector, "
            "and answer questions about them with a local Ollama model."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(jobs.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    return app


app = create_app()
