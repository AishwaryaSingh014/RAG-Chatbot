"""The one status vocabulary, plus the error and provenance vocabularies.

The POC had TWO unreconciled status vocabularies. Its pipeline returned dicts with
`success | failed | skipped_oversized | skipped_unsupported |
skipped_already_processed | skipped_empty_archive`, while its `extraction_jobs`
table only knew `queued | processing | done | failed`. Every "skipped_*" therefore
collapsed into `status="failed"` with the real reason buried in a prose sentence,
so "how many documents did we reject as unsupported?" was unanswerable by query.
Its `JOB_STATUSES` tuple was declared at the top of `db/models.py` and never
referenced by anything; the column was a plain `String`.

Here there is exactly one vocabulary, and it is enforced in three places: a native
Postgres ENUM type (the database rejects an invalid value), a SQLAlchemy `Enum`
column, and a CHECK constraint tying `status` to `error_code`. Handlers never
return a status string at all -- they return a value or raise a typed exception
carrying a `JobErrorCode`, so there is no code path that could invent a status.
"""

from __future__ import annotations

from enum import StrEnum


class JobStatus(StrEnum):
    """Lifecycle of one ingest job. Postgres type name: `job_status`."""

    QUEUED = "queued"
    """Persisted and claimable. Retries return here with next_attempt_at in the future."""

    RUNNING = "running"
    """Claimed by the worker thread. Set by an atomic conditional UPDATE."""

    SUCCEEDED = "succeeded"
    """Terminal. Chunks and vectors exist; the document is searchable."""

    SKIPPED = "skipped"
    """Terminal, and deliberate -- not a failure. `error_code` says which reason."""

    FAILED = "failed"
    """Terminal after an error, with retries exhausted or the error non-retryable."""


TERMINAL_STATUSES = frozenset(
    {JobStatus.SUCCEEDED, JobStatus.SKIPPED, JobStatus.FAILED}
)
ACTIVE_STATUSES = frozenset({JobStatus.QUEUED, JobStatus.RUNNING})


class JobErrorCode(StrEnum):
    """Why a job did not succeed. Postgres type name: `job_error_code`.

    Split into two groups by outcome. The skip reasons are the ones the POC
    smuggled into a second status vocabulary; here they are a status of SKIPPED
    plus a queryable code.
    """

    # --- these produce JobStatus.SKIPPED: deliberate, never retried -----------
    UNSUPPORTED_FORMAT = "unsupported_format"
    FILE_TOO_LARGE = "file_too_large"
    DUPLICATE_CONTENT = "duplicate_content"
    """The POC's "skipped_already_processed", but keyed on sha256 rather than filename."""
    EMPTY_DOCUMENT = "empty_document"
    """Parsed cleanly but produced zero indexable text. Not a success."""

    # --- these produce JobStatus.FAILED, retried first if retryable -----------
    PARSE_ERROR = "parse_error"
    CHUNK_ERROR = "chunk_error"
    EMBED_ERROR = "embed_error"
    STORAGE_ERROR = "storage_error"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"
    """The process died mid-job. Set by the reconciler at startup, never by a handler."""
    INTERNAL_ERROR = "internal_error"


RETRYABLE_ERROR_CODES = frozenset(
    {
        JobErrorCode.STORAGE_ERROR,
        JobErrorCode.TIMEOUT,
        JobErrorCode.INTERRUPTED,
        JobErrorCode.INTERNAL_ERROR,
    }
)
"""Retryability is derived from the code, in this one place.

The POC had no `attempts` column and no retryable flag -- only a prose
`error_message` -- so nothing could decide whether re-running was worth trying.

Note what is absent: PARSE_ERROR, CHUNK_ERROR and EMBED_ERROR are deterministic
over identical bytes, so retrying them three times just wastes three minutes.

TIMEOUT *is* retryable, which is a judgement call worth stating: a timeout can be
caused by transient machine load as easily as by a pathological document. So it
gets its retries, and a document that genuinely cannot be parsed within
JOB_TIMEOUT_SECONDS exhausts them and lands FAILED. The cost of being wrong is
bounded (JOB_MAX_ATTEMPTS slow parses); the cost of the opposite default is a
document permanently rejected because the machine was briefly busy.
"""

SKIP_ERROR_CODES = frozenset(
    {
        JobErrorCode.UNSUPPORTED_FORMAT,
        JobErrorCode.FILE_TOO_LARGE,
        JobErrorCode.DUPLICATE_CONTENT,
        JobErrorCode.EMPTY_DOCUMENT,
    }
)
"""Codes that mean JobStatus.SKIPPED rather than FAILED."""


class ChunkContentType(StrEnum):
    """What a chunk holds. Postgres type name: `chunk_content_type`."""

    PROSE = "prose"
    TABLE = "table"
    """Exactly one whole table, never split mid-row and never also inside a PROSE chunk."""


class PageSource(StrEnum):
    """How confident we are in a chunk's `page_no`. Postgres type name: `page_source`.

    This column exists so the UI never renders "p. 7" for a guess. The POC could
    not have had it: it discarded the DoclingDocument and kept only Markdown, so
    no page number existed at any confidence.
    """

    PROVENANCE = "provenance"
    """Matched a docling.json item's prov[0].page_no. Safe to cite."""

    INFERRED = "inferred"
    """Carried from the enclosing section header or the previous chunk. Probably right."""

    UNKNOWN = "unknown"
    """No page information exists (xlsx, csv, md), or a consistency check failed."""


class ChatRole(StrEnum):
    """Who produced a chat message. Postgres type name: `chat_role`.

    There is deliberately no SYSTEM member. The system message is *code* --
    `chat.prompt.SYSTEM_PROMPT`, rebuilt from scratch on every turn -- and
    persisting it would let a stale prompt be replayed as though the user had
    supplied it. Only the two roles a conversation actually consists of are stored.
    """

    USER = "user"
    ASSISTANT = "assistant"


def status_for_error(code: JobErrorCode) -> JobStatus:
    """Map an error code to its terminal status.

    Single source of truth, so the CHECK constraint in the database and the
    worker's settle logic cannot drift apart.
    """
    return JobStatus.SKIPPED if code in SKIP_ERROR_CODES else JobStatus.FAILED


def is_retryable(code: JobErrorCode) -> bool:
    return code in RETRYABLE_ERROR_CODES
