"""Recover jobs the in-memory queue cannot: startup orphans and lost enqueues.

The POC had nothing here, and the consequence was concrete: restarting the API silently
abandoned every in-flight job forever. Rows sat at `queued` or `processing` with nothing
in existence that would ever pick them up again.

Two entry points:

  * `reconcile_orphans()` runs ONCE from the app lifespan, before the worker starts. A
    restart heals everything.
  * `sweep()` runs on the worker's idle path. It heals a lost `enqueue_job` within
    `WORKER_SWEEP_SECONDS` without a restart, and it is the only thing that can observe
    `next_attempt_at` -- so it is also what delivers retry backoff.
"""

from __future__ import annotations

import logging

from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.base import SessionLocal
from graph_rag.db.repository import (
    next_claimable_job_ids,
    reclaim_stale_running,
    requeue_orphans,
)
from graph_rag.worker.jobqueue import enqueue_job


def reconcile_orphans() -> tuple[int, int]:
    """Requeue every job stranded by a stopped process. Returns (requeued, failed).

    Called once at startup, before `start_worker()`, so the worker's first action is
    never to sit idle while committed work is invisible to it.
    """
    with SessionLocal() as db:
        requeued, failed = requeue_orphans(db)
        db.commit()

        # Everything claimable, including the rows just requeued.
        job_ids = next_claimable_job_ids(db, limit=1000)

    for job_id in job_ids:
        enqueue_job(job_id)

    log_event(
        logging.INFO,
        "orphans_reconciled",
        requeued=requeued,
        failed=failed,
        enqueued=len(job_ids),
    )
    return requeued, failed


def sweep() -> int:
    """Enqueue claimable jobs and reclaim wedged ones. Returns the number enqueued.

    Runs whenever the worker's queue wait times out. Two jobs in one pass:

    * a job whose `enqueue_job` was lost (process died between commit and enqueue)
      becomes visible again;
    * a job in backoff becomes claimable once `next_attempt_at` has passed -- the
      in-memory queue cannot express "later", so only this path can start a retry.
    """
    with SessionLocal() as db:
        # A RUNNING job older than twice the per-job timeout is not running any more.
        reclaimed = reclaim_stale_running(db, settings.JOB_TIMEOUT_SECONDS * 2)
        if reclaimed:
            db.commit()
            log_event(logging.WARNING, "stale_running_jobs_reclaimed", count=reclaimed)

        job_ids = next_claimable_job_ids(db, limit=64)

    for job_id in job_ids:
        enqueue_job(job_id)

    if job_ids:
        log_event(logging.INFO, "sweep_enqueued_jobs", count=len(job_ids))
    return len(job_ids)
