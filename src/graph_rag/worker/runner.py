"""The worker: a daemon thread that claims jobs, runs them, and settles them.

State machine, with exactly one owner per edge:

    POST /api/documents  (hash -> store -> INSERT -> commit -> enqueue_job)
            |
            v
         QUEUED  <--------------------------- next_attempt_at = now + backoff
            |                                            ^
            |  claim_job(): atomic UPDATE, attempts += 1  |
            v                                             |
         RUNNING --+-- ok, chunks > 0 -------> SUCCEEDED  |
                   +-- ParseSkipped ---------> SKIPPED    |
                   +-- NothingToIndex -------> SKIPPED    |
                   +-- ParseFailed  ----+                 |
                   +-- IndexFailed  ----+-- retryable? ---+
                   +-- timeout      ----+       else
                   +-- anything else ---+         v
                                               FAILED

    reconciler:  RUNNING (process died / wedged) -> INTERRUPTED, retryable
                 QUEUED  (claimable, not in the memory queue) -> re-enqueue

Route handlers own only the first edge. `worker/runner.py` owns every transition out of
QUEUED and RUNNING. Handlers in `parsing/` and `indexing/` own none of them -- they
return a value or raise a typed exception. That is what makes `JobStatus` the single
status vocabulary rather than a convention.

**On the per-job timeout, plainly:** `future.result(timeout=...)` unblocks the worker
loop; it does not kill the thread, because Python has no safe way to kill one, and
`signal.alarm` only works on the main thread. So a wedged job is marked TIMEOUT and the
loop moves on, while the thread leaks for the life of the process. Because the executor
holds a single slot, the next job queues behind the wedged one instead of running
alongside it: throughput degrades to zero, loudly and visibly, rather than quietly
corrupting anything. The enterprise answer is a subprocess; it is out of scope here and
this is a mitigation, not a fix.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout

from sqlalchemy.orm import Session

from graph_rag.config import settings
from graph_rag.config.logging import JobLogger, log_event
from graph_rag.db.base import SessionLocal
from graph_rag.db.enums import JobErrorCode
from graph_rag.db.models import IngestJob
from graph_rag.db.repository import (
    claim_job,
    get_document_by_sha256,
    settle_job_failure,
    settle_job_skipped,
    settle_job_success,
    upsert_document,
    utcnow,
)
from graph_rag.indexing.indexer import IndexFailed, IndexResult, NothingToIndex, index_document
from graph_rag.parsing.detect import detect_format
from graph_rag.parsing.errors import ParseFailed, ParseSkipped
from graph_rag.parsing.models import ParseContext, ParseRequest
from graph_rag.parsing.orchestrator import dispatch, ensure_ready, new_budget
from graph_rag.storage import artifacts
from graph_rag.worker.jobqueue import dequeue_job, task_done
from graph_rag.worker import reconciler

_worker_thread: threading.Thread | None = None
_stop = threading.Event()
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            # One slot, deliberately: it is what makes a wedged job visible as zero
            # throughput rather than silent concurrent corruption.
            _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job")
        return _executor


def start_worker() -> None:
    """Start the daemon thread. Idempotent.

    Called from the app lifespan AFTER `artifacts.ensure_root()` and
    `reconciler.reconcile_orphans()`, so a misconfigured artifact root fails at boot and
    stranded work is already visible before the loop begins.
    """
    global _worker_thread
    if _worker_thread is not None and _worker_thread.is_alive():
        return

    ensure_ready()  # load handlers and validate the format table before accepting work
    _stop.clear()
    _worker_thread = threading.Thread(
        target=_worker_loop, name="ingest-worker", daemon=True
    )
    _worker_thread.start()
    log_event(logging.INFO, "worker_started")


def stop_worker(timeout: float = 5.0) -> None:
    """Signal the loop to exit and wait briefly. Called from lifespan shutdown."""
    global _worker_thread
    _stop.set()
    thread = _worker_thread
    if thread is not None and thread.is_alive():
        thread.join(timeout=timeout)
    _worker_thread = None
    log_event(logging.INFO, "worker_stopped")


def is_running() -> bool:
    return _worker_thread is not None and _worker_thread.is_alive()


def _worker_loop() -> None:
    """Claim and run jobs until stopped. Never dies from a job's exception."""
    while not _stop.is_set():
        job_id = dequeue_job(timeout=settings.WORKER_SWEEP_SECONDS)
        if job_id is None:
            # The idle path IS the sweep. No scheduler, no second thread.
            try:
                reconciler.sweep()
            except Exception:  # noqa: BLE001 - the loop must outlive any single failure
                log_event(logging.ERROR, "sweep_failed")
            continue

        try:
            run_job(job_id)
        except Exception as exc:  # noqa: BLE001
            log_event(logging.ERROR, "worker_loop_error", job_id=job_id, error=repr(exc))
        finally:
            task_done()


def run_job(job_id: int) -> IndexResult | None:
    """Claim, run and settle one job. Directly callable, which is how it is tested.

    One transaction per phase, so `GET /api/jobs/{id}` is truthful while work is in
    flight rather than only after it finishes.
    """
    with SessionLocal() as db:
        job = claim_job(db, job_id)
        if job is None:
            # Someone else has it, or it is still backing off. Not an error -- this is
            # exactly why double delivery from the queue plus the sweep is harmless.
            db.rollback()
            log_event(logging.INFO, "job_not_claimable", job_id=job_id)
            return None

        # Commit the RUNNING transition immediately so it is externally visible.
        db.commit()
        log = JobLogger(job_id=job.id, sha256=job.sha256[:12], attempt=job.attempts)
        log.info("job_started", filename=job.source_filename, attempts=job.attempts)
        started = utcnow()

        try:
            # --- dedupe: identical bytes already indexed ---------------------
            existing = get_document_by_sha256(db, job.sha256)
            if existing is not None and existing.indexed_at is not None:
                settle_job_skipped(
                    db,
                    job,
                    code=JobErrorCode.DUPLICATE_CONTENT,
                    detail=f"already indexed as document {existing.id}",
                    document_id=existing.id,
                )
                db.commit()
                log.info("job_finished", status="skipped", reason="duplicate_content")
                return None

            # --- parse + index, under the per-job timeout ---------------------
            future = _get_executor().submit(_handle, db, job, log)
            result = future.result(timeout=settings.JOB_TIMEOUT_SECONDS)

            settle_job_success(
                db, job, document_id=result.document_id, chunk_count=result.chunk_count
            )
            # Chunks, vectors, the document row and the job status all commit together.
            db.commit()
            log.info(
                "job_finished",
                status="succeeded",
                document_id=result.document_id,
                chunks=result.chunk_count,
                duration_ms=int((utcnow() - started).total_seconds() * 1000),
            )
            return result

        except ParseSkipped as exc:
            db.rollback()
            _resettle(db, job_id, lambda j: settle_job_skipped(db, j, code=exc.code, detail=str(exc)))
            log.info("job_finished", status="skipped", error_code=exc.code.value)
            return None

        except NothingToIndex as exc:
            # Parsed fine, produced nothing indexable. A skip, never a success with
            # zero chunks -- which is what the POC reported.
            db.rollback()
            _resettle(
                db,
                job_id,
                lambda j: settle_job_skipped(
                    db, j, code=JobErrorCode.EMPTY_DOCUMENT, detail=str(exc)
                ),
            )
            log.info("job_finished", status="skipped", error_code="empty_document")
            return None

        except (ParseFailed, IndexFailed) as exc:
            db.rollback()
            code = exc.code
            _resettle(db, job_id, lambda j: settle_job_failure(db, j, code=code, detail=str(exc)))
            log.warning("job_finished", status="failed_or_retrying", error_code=code.value)
            return None

        except FuturesTimeout:
            db.rollback()
            _resettle(
                db,
                job_id,
                lambda j: settle_job_failure(
                    db,
                    j,
                    code=JobErrorCode.TIMEOUT,
                    detail=f"exceeded JOB_TIMEOUT_SECONDS={settings.JOB_TIMEOUT_SECONDS}",
                ),
            )
            log.error(
                "job_timed_out",
                timeout_s=settings.JOB_TIMEOUT_SECONDS,
                note="the job thread cannot be killed and will leak until it finishes",
            )
            return None

        except Exception as exc:  # noqa: BLE001 - nothing may escape and kill the loop
            db.rollback()
            log.exception("job_crashed")
            _resettle(
                db,
                job_id,
                lambda j: settle_job_failure(
                    db, j, code=JobErrorCode.INTERNAL_ERROR, detail=repr(exc)[:500]
                ),
            )
            return None


def _resettle(db: Session, job_id: int, settle) -> None:  # noqa: ANN001
    """Re-fetch the job after a rollback, then settle it and commit.

    Necessary because the rollback expired the ORM instance: writing to the stale object
    would either raise or silently do nothing. The POC's outer handler had the same
    shape for the same reason.
    """
    job = db.get(IngestJob, job_id)
    if job is None:  # pragma: no cover - the row was deleted mid-flight
        return
    settle(job)
    db.commit()


def _handle(db: Session, job: IngestJob, log: JobLogger) -> IndexResult:
    """Parse then index. Runs inside the timeout executor.

    Raises `ParseSkipped` / `ParseFailed` / `IndexFailed` / `NothingToIndex`; never
    touches job status, which is `run_job`'s business alone.
    """
    source = artifacts.absolute(job.original_path)
    head = source.open("rb").read(settings.DETECT_HEAD_BYTES)
    detected = detect_format(head, job.source_filename, path=source)

    log.info(
        "format_detected",
        kind=detected.kind.value,
        detector=detected.detector,
        confidence=detected.confidence,
        disagreement=detected.disagreement,
    )
    if detected.disagreement:
        log.warning(
            "format_disagreement",
            content_says=detected.kind.value,
            extension_said=detected.ext_mime,
            note="trusting the content",
        )

    request = ParseRequest(
        job_id=job.id,
        sha256=job.sha256,
        source_path=source,
        original_filename=job.source_filename,
        byte_size=job.byte_size,
        detected=detected,
    )
    ctx = ParseContext(
        log=log,
        tmp_dir=artifacts.artifact_root() / "tmp",
        budget=new_budget(),
    )
    ctx.dispatch = lambda child: dispatch(child, ctx)

    parsed = dispatch(request, ctx)
    # The handler does not know where the original lives; the job row does.
    from dataclasses import replace

    parsed = replace(parsed, original_path=job.original_path)

    document = upsert_document(db, parsed)
    return index_document(db, document, log)
