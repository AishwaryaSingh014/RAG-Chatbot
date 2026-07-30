"""Query and mutation helpers. **Nothing here commits.**

That rule is inherited verbatim from the POC and it earns its keep: chunk rows and
their vectors must land in one transaction or neither, so only `worker/runner.py` and
route handlers may call `db.commit()`. Helpers `flush()` at most, and say so.

The interesting function is `claim_job`, which is a conditional UPDATE rather than a
read-modify-write. See its docstring.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, text, tuple_, update
from sqlalchemy.orm import Session, selectinload

from graph_rag.config import settings
from graph_rag.db.enums import (
    ACTIVE_STATUSES,
    ChatRole,
    JobErrorCode,
    JobStatus,
    is_retryable,
    status_for_error,
)
from graph_rag.db.models import (
    ChatMessage,
    ChatSession,
    Document,
    DocumentChunk,
    DocumentImage,
    IngestJob,
)
from graph_rag.parsing.models import ParsedDocument, ParsedImage


def utcnow() -> datetime:
    """Timezone-aware UTC. `datetime.utcnow()` is naive and deprecated in 3.12; the
    POC used it everywhere, alongside naive DateTime columns.
    """
    return datetime.now(UTC)


# --- documents --------------------------------------------------------------


def get_document_by_sha256(db: Session, sha256: str) -> Document | None:
    return db.scalar(select(Document).where(Document.sha256 == sha256))


def get_document(db: Session, document_id: int) -> Document | None:
    return db.get(Document, document_id)


def list_documents(
    db: Session, limit: int = 50, offset: int = 0
) -> tuple[list[Document], int]:
    total = db.scalar(select(func.count()).select_from(Document)) or 0
    rows = list(
        db.scalars(
            select(Document)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def upsert_document(db: Session, parsed: ParsedDocument) -> Document:
    """Create or update the `documents` row for a parsed document, keyed on sha256.

    Flushes so the caller has an id; does not commit.
    """
    document = get_document_by_sha256(db, parsed.sha256)
    if document is None:
        document = Document(sha256=parsed.sha256)
        db.add(document)

    document.original_filename = parsed.original_filename
    document.byte_size = parsed.byte_size
    document.mime_type = parsed.mime_type
    document.doc_format = parsed.doc_format
    document.page_count = parsed.page_count
    document.original_path = parsed.original_path
    document.artifact_dir = parsed.artifact_dir
    document.content_md_path = parsed.content_md_path
    document.docling_json_path = parsed.docling_json_path
    document.is_truncated = parsed.is_truncated
    document.truncation_note = parsed.truncation_note

    db.flush()
    replace_document_images(db, document, parsed.images)
    return document


def replace_document_images(
    db: Session, document: Document, images: Sequence[ParsedImage]
) -> None:
    """Replace the image rows for a document. Does not commit."""
    db.query(DocumentImage).filter(DocumentImage.document_id == document.id).delete(
        synchronize_session=False
    )
    for image in images:
        db.add(
            DocumentImage(
                document_id=document.id,
                ordinal=image.ordinal,
                rel_path=image.rel_path,
                page_no=image.page_no,
                kind=image.kind,
            )
        )
    db.flush()


def delete_document(db: Session, document: Document) -> None:
    """Delete a document; chunks, images and vectors cascade. Does not commit."""
    db.delete(document)
    db.flush()


# --- chunks -----------------------------------------------------------------


def list_document_chunks(
    db: Session,
    document_id: int,
    limit: int = 50,
    offset: int = 0,
    content_type: str | None = None,
) -> tuple[list[DocumentChunk], int]:
    conditions = [DocumentChunk.document_id == document_id]
    if content_type is not None:
        conditions.append(DocumentChunk.content_type == content_type)

    total = (
        db.scalar(select(func.count()).select_from(DocumentChunk).where(*conditions)) or 0
    )
    rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(*conditions)
            .order_by(DocumentChunk.chunk_index)
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def load_chunks_by_ids(db: Session, chunk_ids: Sequence[int]) -> dict[int, DocumentChunk]:
    if not chunk_ids:
        return {}
    rows = db.scalars(select(DocumentChunk).where(DocumentChunk.id.in_(chunk_ids)))
    return {chunk.id: chunk for chunk in rows}


def load_chunks_by_document_indexes(
    db: Session, pairs: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], DocumentChunk]:
    """`{(document_id, chunk_index): chunk}`. Missing pairs are simply absent.

    For neighbour expansion in `chat.retrieval`: a 510-token cut can land
    mid-argument, leaving the rest of the answer in chunk n+1 whose own embedding is
    about something else, so it never gets retrieved on its own.

    One round trip for every neighbour of every hit, via a row-wise `IN` -- which
    Postgres supports natively and which `uq_document_chunks_doc_index` makes an
    index lookup. Duplicate pairs are harmless; the caller may pass them.
    """
    if not pairs:
        return {}
    unique = sorted(set(pairs))
    rows = db.scalars(
        select(DocumentChunk).where(
            tuple_(DocumentChunk.document_id, DocumentChunk.chunk_index).in_(unique)
        )
    )
    return {(chunk.document_id, chunk.chunk_index): chunk for chunk in rows}


# --- jobs -------------------------------------------------------------------


def create_job(
    db: Session,
    *,
    sha256: str,
    source_filename: str,
    original_path: str,
    byte_size: int,
) -> IngestJob:
    """Insert a QUEUED job. Flushes for the id; does not commit."""
    job = IngestJob(
        sha256=sha256,
        source_filename=source_filename,
        original_path=original_path,
        byte_size=byte_size,
        status=JobStatus.QUEUED,
        max_attempts=settings.JOB_MAX_ATTEMPTS,
        next_attempt_at=utcnow(),
    )
    db.add(job)
    db.flush()
    return job


def get_job(db: Session, job_id: int) -> IngestJob | None:
    return db.get(IngestJob, job_id)


def list_jobs(
    db: Session, status: str | None = None, limit: int = 50, offset: int = 0
) -> tuple[list[IngestJob], int]:
    conditions = []
    if status is not None:
        conditions.append(IngestJob.status == status)
    total = db.scalar(select(func.count()).select_from(IngestJob).where(*conditions)) or 0
    rows = list(
        db.scalars(
            select(IngestJob)
            .where(*conditions)
            .order_by(IngestJob.created_at.desc(), IngestJob.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def claim_job(db: Session, job_id: int) -> IngestJob | None:
    """Atomically move a job QUEUED -> RUNNING. Returns None if it was not claimable.

    A conditional UPDATE, not a read-modify-write: the `WHERE status = 'queued' AND
    next_attempt_at <= now()` clause IS the lock. Zero rows updated means somebody else
    has it, or it is still backing off.

    With a single worker thread this is belt-and-braces, but it costs six lines and it
    makes double delivery harmless -- which is what lets the in-memory queue hint and
    the periodic sweep coexist without "did the enqueue land?" becoming a correctness
    question.

    `attempts` increments HERE, on claim, not on failure. That is what stops a document
    which crashes the process from restart-looping forever: each restart costs it an
    attempt, so it eventually exhausts `max_attempts` and lands FAILED.
    """
    now = utcnow()
    result = db.execute(
        update(IngestJob)
        .where(
            IngestJob.id == job_id,
            IngestJob.status == JobStatus.QUEUED,
            IngestJob.next_attempt_at <= now,
        )
        .values(
            status=JobStatus.RUNNING,
            started_at=now,
            attempts=IngestJob.attempts + 1,
            error_code=None,
            error_detail=None,
        )
        .returning(IngestJob.id)
    )
    if result.scalar_one_or_none() is None:
        return None
    db.flush()
    job = db.get(IngestJob, job_id)
    if job is not None:
        db.refresh(job)
    return job


def next_claimable_job_ids(db: Session, limit: int = 32) -> list[int]:
    """Ids of jobs that are QUEUED and past their backoff. Used by the sweep."""
    return list(
        db.scalars(
            select(IngestJob.id)
            .where(
                IngestJob.status == JobStatus.QUEUED,
                IngestJob.next_attempt_at <= utcnow(),
            )
            .order_by(IngestJob.next_attempt_at, IngestJob.id)
            .limit(limit)
        )
    )


def backoff_delay(attempts: int) -> timedelta:
    """Exponential backoff with jitter: 15s, 30s, 60s, ... capped at 600s.

    Jitter matters even with one worker: without it, several jobs failing together
    would retry in lockstep forever.
    """
    base = settings.JOB_BACKOFF_BASE_SECONDS * (2 ** max(0, attempts - 1))
    capped = min(base, settings.JOB_BACKOFF_MAX_SECONDS)
    jittered = capped * (1.0 + random.uniform(0.0, 0.2))  # noqa: S311 - not cryptographic
    return timedelta(seconds=jittered)


def settle_job_success(
    db: Session, job: IngestJob, *, document_id: int, chunk_count: int
) -> None:
    """Mark a job SUCCEEDED. Does not commit -- the caller commits this together with
    the chunk rows and vectors, so the three are atomic.
    """
    job.status = JobStatus.SUCCEEDED
    job.error_code = None
    job.error_detail = None
    job.document_id = document_id
    job.chunk_count = chunk_count
    job.finished_at = utcnow()
    db.flush()


def settle_job_skipped(
    db: Session,
    job: IngestJob,
    *,
    code: JobErrorCode,
    detail: str | None = None,
    document_id: int | None = None,
) -> None:
    """Mark a job SKIPPED with a queryable reason. Does not commit.

    The POC collapsed every skip into `status="failed"` with the reason in prose, so
    "how many uploads did we reject as unsupported?" was unanswerable by query.
    """
    job.status = JobStatus.SKIPPED
    job.error_code = code
    job.error_detail = (detail or "")[:2000] or None
    if document_id is not None:
        job.document_id = document_id
    job.finished_at = utcnow()
    db.flush()


def settle_job_failure(
    db: Session, job: IngestJob, *, code: JobErrorCode, detail: str | None = None
) -> None:
    """Fail a job, or return it to QUEUED with backoff if a retry remains.

    Retryability comes from `db.enums.RETRYABLE_ERROR_CODES` -- one place -- and never
    from inspecting a prose message.
    """
    job.error_code = code
    job.error_detail = (detail or "")[:2000] or None

    if is_retryable(code) and job.attempts < job.max_attempts:
        job.status = JobStatus.QUEUED
        job.next_attempt_at = utcnow() + backoff_delay(job.attempts)
        job.started_at = None
        # finished_at stays NULL: the job is not finished, it is waiting.
    else:
        job.status = status_for_error(code)
        job.finished_at = utcnow()
    db.flush()


def requeue_orphans(db: Session) -> tuple[int, int]:
    """Recover jobs stranded by a process that died. Returns (requeued, failed).

    The in-memory queue does not survive a restart, so every row left QUEUED or RUNNING
    is unreachable until something re-enqueues it. The POC had no such thing: restarting
    the API silently abandoned in-flight work forever.

    A RUNNING row means the process died mid-job. It becomes INTERRUPTED, which is
    retryable -- but `attempts` was already incremented at claim time, so a document
    that reliably crashes the process cannot loop indefinitely.
    """
    now = utcnow()
    requeued = 0
    failed = 0

    running = list(db.scalars(select(IngestJob).where(IngestJob.status == JobStatus.RUNNING)))
    for job in running:
        job.error_code = JobErrorCode.INTERRUPTED
        job.error_detail = "the worker process stopped while this job was running"
        if job.attempts < job.max_attempts:
            job.status = JobStatus.QUEUED
            job.next_attempt_at = now
            job.started_at = None
            requeued += 1
        else:
            job.status = JobStatus.FAILED
            job.finished_at = now
            failed += 1

    db.flush()
    return requeued, failed


def reclaim_stale_running(db: Session, older_than_seconds: int) -> int:
    """Requeue RUNNING jobs whose `started_at` is implausibly old.

    Distinct from `requeue_orphans`: this runs periodically while the process is alive,
    and catches a job whose thread is wedged rather than one lost to a restart.
    """
    cutoff = utcnow() - timedelta(seconds=older_than_seconds)
    stale = list(
        db.scalars(
            select(IngestJob).where(
                IngestJob.status == JobStatus.RUNNING,
                IngestJob.started_at.is_not(None),
                IngestJob.started_at < cutoff,
            )
        )
    )
    for job in stale:
        settle_job_failure(
            db,
            job,
            code=JobErrorCode.INTERRUPTED,
            detail=f"still RUNNING after {older_than_seconds}s; assumed wedged",
        )
    return len(stale)


# --- chat -------------------------------------------------------------------

_TITLE_MAX_CHARS = 80


def chat_session_title(question: str) -> str:
    """A sidebar label from the first question. Never empty, never unbounded."""
    collapsed = " ".join(question.split())
    if len(collapsed) <= _TITLE_MAX_CHARS:
        return collapsed or "New chat"
    return collapsed[: _TITLE_MAX_CHARS - 1].rstrip() + "…"


def create_chat_session(
    db: Session, *, title: str | None = None, document_id: int | None = None
) -> ChatSession:
    """Insert a session. Flushes for the id; does not commit."""
    session = ChatSession(title=title, document_id=document_id)
    db.add(session)
    db.flush()
    return session


def get_chat_session(db: Session, session_id: int) -> ChatSession | None:
    return db.get(ChatSession, session_id)


def get_chat_session_with_messages(db: Session, session_id: int) -> ChatSession | None:
    """The session and every message in one round trip.

    `selectinload` rather than a lazy `.messages` access, which would emit a second
    query per session and is the shape that turns a session list into N+1.
    """
    return db.scalar(
        select(ChatSession)
        .where(ChatSession.id == session_id)
        .options(selectinload(ChatSession.messages))
    )


def list_chat_sessions(
    db: Session, limit: int = 50, offset: int = 0
) -> tuple[list[ChatSession], int]:
    """Newest activity first, for the sidebar.

    Ordered by `last_message_at DESC NULLS LAST` then `id DESC`: a session created
    but never used has no last message, and it belongs below the ones that do rather
    than above them, which is where a plain DESC would put NULL in Postgres.
    """
    total = db.scalar(select(func.count()).select_from(ChatSession)) or 0
    rows = list(
        db.scalars(
            select(ChatSession)
            .order_by(ChatSession.last_message_at.desc().nullslast(), ChatSession.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    return rows, total


def next_turn_index(db: Session, session_id: int) -> int:
    """The next gapless `turn_index` for a session.

    Read from the rows rather than from `len(session.messages)`, which would be
    wrong for a partially-loaded relationship. `uq_chat_messages_session_turn` is the
    backstop if two writers ever race this.
    """
    highest = db.scalar(
        select(func.max(ChatMessage.turn_index)).where(ChatMessage.session_id == session_id)
    )
    return 0 if highest is None else highest + 1


def append_chat_message(
    db: Session,
    session: ChatSession,
    *,
    role: ChatRole,
    content: str,
    sources: list | None = None,
    model: str | None = None,
    num_ctx: int | None = None,
    retrieval_query: str | None = None,
    estimated_prompt_tokens: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    top_score: float | None = None,
    abstained: bool = False,
    duration_ms: int | None = None,
) -> ChatMessage:
    """Append one turn and touch the session's ordering column.

    Flushes for the id; does not commit -- the caller owns the transaction. That
    matters here for a specific reason: the route handler commits the *user* turn
    before generation starts, so a crash or timeout mid-answer leaves the question
    recorded rather than silently lost. Same reasoning as committing a job row before
    enqueueing it.

    The generation bookkeeping arguments are ignored on a user row rather than
    rejected here, because `ck_chat_messages_generation_fields_are_assistant_only`
    already refuses that shape in the database and one enforcement point is enough.
    """
    now = utcnow()
    message = ChatMessage(
        session_id=session.id,
        turn_index=next_turn_index(db, session.id),
        role=role,
        content=content,
        sources=sources,
        model=model,
        num_ctx=num_ctx,
        retrieval_query=retrieval_query,
        estimated_prompt_tokens=estimated_prompt_tokens,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        top_score=top_score,
        abstained=abstained,
        duration_ms=duration_ms,
    )
    db.add(message)
    session.last_message_at = now
    if session.title is None and role is ChatRole.USER:
        session.title = chat_session_title(content)
    db.flush()
    return message


def load_recent_messages(
    db: Session, session_id: int, limit: int = 8
) -> list[ChatMessage]:
    """The last `limit` messages, returned OLDEST FIRST.

    Two-step because "the last N" needs a DESC limit while a prompt needs
    chronological order; reversing in Python beats a subquery at this size. The
    caller (`chat.prompt`) caps this again by `CHAT_HISTORY_MESSAGES`, so `limit`
    here is a cheap upper bound rather than the policy.
    """
    if limit <= 0:
        return []
    rows = list(
        db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.turn_index.desc())
            .limit(limit)
        )
    )
    return list(reversed(rows))


def delete_chat_session(db: Session, session: ChatSession) -> None:
    """Delete a session; messages cascade. Does not commit."""
    db.delete(session)
    db.flush()


# --- stats ------------------------------------------------------------------


def stats(db: Session) -> dict[str, object]:
    """Counts for `/api/stats`."""
    from graph_rag.db.vectors import count_vectors

    by_status = {
        status: db.scalar(
            select(func.count()).select_from(IngestJob).where(IngestJob.status == status)
        )
        or 0
        for status in (s.value for s in JobStatus)
    }
    return {
        "documents": db.scalar(select(func.count()).select_from(Document)) or 0,
        "documents_indexed": db.scalar(
            select(func.count()).select_from(Document).where(Document.indexed_at.is_not(None))
        )
        or 0,
        "chunks": db.scalar(select(func.count()).select_from(DocumentChunk)) or 0,
        "vectors": count_vectors(db),
        "jobs_by_status": by_status,
        "jobs_active": sum(by_status[s.value] for s in ACTIVE_STATUSES),
        "chat_sessions": db.scalar(select(func.count()).select_from(ChatSession)) or 0,
        "chat_messages": db.scalar(select(func.count()).select_from(ChatMessage)) or 0,
        # How often retrieval scored below the floor and the model was never called.
        # A high number means CHAT_ABSTAIN_SCORE is too strict for this corpus, or
        # the corpus does not cover what people are asking. Both are worth knowing,
        # and both are invisible without the counter.
        "chat_answers_abstained": db.scalar(
            select(func.count()).select_from(ChatMessage).where(ChatMessage.abstained.is_(True))
        )
        or 0,
    }


def database_ready(db: Session) -> bool:
    """Cheap liveness probe for `/health`."""
    try:
        db.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001 - the point is to report, not to raise
        return False
    return True
