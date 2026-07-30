"""The in-process job queue. `enqueue_job()` is the ONLY seam route handlers may use.

The queue is a **hint, not the source of truth**. The `ingest_jobs` row is the truth;
this queue exists purely to avoid waiting up to `WORKER_SWEEP_SECONDS` for a freshly
created job to start. Losing a queue entry therefore costs latency, never work.

That distinction is what makes the POC's bug harmless here. It did:

    db.commit()          # row is QUEUED
    enqueue_job(job.id)  # crash in between -> row queued forever, nothing ever runs it

The order is kept -- commit first, because a queued row with no queue entry is
recoverable while a queue entry with no row is not -- and the window is closed twice
over:

  1. `reconciler.reconcile_orphans()` at startup re-enqueues everything claimable, so a
     restart heals it.
  2. `reconciler.sweep()` on the worker's idle path heals it within
     `WORKER_SWEEP_SECONDS` *without* a restart.

The sweep is also the only thing that can observe backoff, since an in-memory queue has
no concept of time. One mechanism, two jobs.
"""

from __future__ import annotations

import logging
import queue

from graph_rag.config.logging import log_event

_job_queue: queue.Queue[int] = queue.Queue()


def enqueue_job(job_id: int) -> None:
    """Hint the worker that `job_id` is ready to run.

    Call this only AFTER the row is committed. Never call `run_job` from a request
    handler -- a Docling conversion takes tens of seconds and would block the response.
    """
    _job_queue.put(job_id)
    log_event(logging.INFO, "job_enqueued", job_id=job_id, queue_depth=_job_queue.qsize())


def dequeue_job(timeout: float) -> int | None:
    """Block for up to `timeout` seconds. None on timeout.

    Blocking-with-timeout rather than polling is what makes the periodic sweep free: a
    quiet worker sweeps, a busy one does not need to, and there is no second thread.
    """
    try:
        return _job_queue.get(timeout=timeout)
    except queue.Empty:
        return None


def task_done() -> None:
    """Mark the most recent dequeue complete, for `join()` in tests."""
    try:
        _job_queue.task_done()
    except ValueError:
        # Raised when task_done() is called more times than there were items. Benign
        # here -- it means a test drained the queue directly.
        pass


def queue_depth() -> int:
    return _job_queue.qsize()


def drain_for_tests() -> list[int]:
    """Remove and return everything queued. Tests only."""
    drained: list[int] = []
    while True:
        try:
            drained.append(_job_queue.get_nowait())
        except queue.Empty:
            return drained
