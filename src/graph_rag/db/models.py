"""ORM models.

Six tables here; the seventh (`document_chunk_vectors`) is raw SQL in migration
0002 and reached only through `db/vectors.py`.

Conventions and the reasons for them:

* Every timestamp is `DateTime(timezone=True)` with a `server_default=func.now()`.
  The POC used `Column(DateTime, default=datetime.utcnow)` throughout: naive
  columns, Python-side defaults, and `utcnow()` which is deprecated in 3.12.
  `tests/test_no_module_uses_naive_utcnow.py` keeps that from coming back.
* Every path column is RELATIVE to `settings.ARTIFACT_ROOT`. The POC stored
  `extracted_data/...` resolved against the process CWD, so a script run from
  another directory silently found nothing. Resolve with `storage.artifacts.absolute`.
* Status/type columns are native Postgres ENUMs, not `String` with a comment.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from graph_rag.db.base import Base
from graph_rag.db.enums import (
    ChatRole,
    ChunkContentType,
    JobErrorCode,
    JobStatus,
    PageSource,
)


def _pg_enum(enum_cls: type, name: str) -> Enum:
    """A native Postgres ENUM storing the enum's *values*, not its member names.

    `values_callable` is the important part: without it SQLAlchemy persists
    "SUCCEEDED" rather than "succeeded", and the stored data stops matching the
    StrEnum values that the API and the CHECK constraints are written against.
    """
    return Enum(
        enum_cls,
        name=name,
        native_enum=True,
        create_type=False,  # migration 0001 creates the types explicitly
        values_callable=lambda cls: [member.value for member in cls],
    )


class Document(Base):
    """One row per distinct piece of content, keyed by the SHA-256 of its bytes.

    Identity is the content hash, not the filename. The POC derived its storage
    directory from `f"{sanitized_basename}_{ext}"` and treated
    `os.path.exists(expected_path)` as "already processed", so two different files
    both named `report.pdf` collapsed onto one directory and the second silently
    pointed at the first one's text.
    """

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    sha256: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    """First-seen name, for display. Never used as identity or as a path component."""
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    mime_type: Mapped[str | None] = mapped_column(Text)
    doc_format: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    """Our FormatKind value: "pdf", "docx", "xlsx", ..."""
    page_count: Mapped[int | None] = mapped_column(Integer)
    """NULL for pageless formats (xlsx, csv, md, txt)."""

    # --- artifact locations, all relative to ARTIFACT_ROOT --------------------
    original_path: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_dir: Mapped[str] = mapped_column(Text, nullable=False)
    content_md_path: Mapped[str] = mapped_column(Text, nullable=False)
    docling_json_path: Mapped[str] = mapped_column(Text, nullable=False)

    # --- honesty about incomplete extraction ---------------------------------
    is_truncated: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default="false"
    )
    """The POC did `df.head(500)` and `LIMIT 100 per table` and recorded the fact
    only in a Markdown note, so nothing could query for incomplete documents."""
    truncation_note: Mapped[str | None] = mapped_column(Text)

    # --- indexing results, queryable so "succeeded with 0 chunks" is visible --
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    table_chunk_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    oversized_table_count: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default="0"
    )
    """Tables whose token_count exceeds the model window and will be truncated by
    it. Row-wise table splitting is not built; this counter is how you find out
    whether it is ever needed."""

    embedding_model: Mapped[str | None] = mapped_column(Text)
    embedding_dim: Mapped[int | None] = mapped_column(SmallInteger)
    """Lets a future re-embed find rows produced by the previous model."""
    indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """NULL means not searchable. This is the completion marker -- set
    transactionally with the chunk rows, which is why no filesystem sentinel
    file is needed."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    images: Mapped[list[DocumentImage]] = relationship(
        back_populates="document", cascade="all, delete-orphan", order_by="DocumentImage.ordinal"
    )
    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index",
    )

    __table_args__ = (
        CheckConstraint(
            "(is_truncated = false) OR (truncation_note IS NOT NULL)",
            name="ck_documents_truncation_note_present",
        ),
        CheckConstraint("byte_size >= 0", name="ck_documents_byte_size_nonneg"),
    )


class DocumentImage(Base):
    """A picture Docling extracted from a document.

    A real table rather than the POC's `images = Column(JSON, default=list)`, which
    held bare basenames that had to be resolved against a directory recorded
    elsewhere -- so it could not be queried and it drifted.
    """

    __tablename__ = "document_images"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    """0-based, in document reading order. Also the filename stem, so the HTTP
    route takes an integer and never a user-supplied path fragment."""
    rel_path: Mapped[str] = mapped_column(Text, nullable=False)
    page_no: Mapped[int | None] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(Text, nullable=False, server_default="picture")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="images")

    __table_args__ = (
        UniqueConstraint("document_id", "ordinal", name="uq_document_images_doc_ordinal"),
    )


class IngestJob(Base):
    """One upload's journey. Many jobs may resolve to the same Document."""

    __tablename__ = "ingest_jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    document_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    """NULL until the parse resolves. SET NULL rather than CASCADE so deleting a
    document leaves its job history readable."""

    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    """Known at upload time: we hash while streaming the body, in one pass."""
    source_filename: Mapped[str] = mapped_column(Text, nullable=False)
    original_path: Mapped[str] = mapped_column(Text, nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    status: Mapped[JobStatus] = mapped_column(
        _pg_enum(JobStatus, "job_status"), nullable=False, server_default=JobStatus.QUEUED.value
    )
    error_code: Mapped[JobErrorCode | None] = mapped_column(
        _pg_enum(JobErrorCode, "job_error_code")
    )
    error_detail: Mapped[str | None] = mapped_column(Text)
    """Supplementary prose for a human. Never load-bearing -- every decision is
    made from `error_code`. The POC had only the prose."""

    attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default="0")
    """Incremented on CLAIM, not on failure. That is what stops a document which
    crashes the process from restart-looping forever: each restart costs it an
    attempt, so it eventually exhausts max_attempts and lands FAILED."""
    max_attempts: Mapped[int] = mapped_column(SmallInteger, nullable=False, server_default="3")
    next_attempt_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    """The backoff gate. Only the periodic sweep observes it; the in-memory queue
    has no concept of time."""

    chunk_count: Mapped[int | None] = mapped_column(Integer)
    """What THIS run produced, as opposed to the document's current total."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        # The database refuses the POC's shape, where a deliberate skip was written
        # as status="failed" with the reason only in prose.
        CheckConstraint(
            "(status = 'succeeded' AND error_code IS NULL) OR "
            "(status = 'skipped'   AND error_code IS NOT NULL) OR "
            "(status = 'failed'    AND error_code IS NOT NULL) OR "
            "(status IN ('queued', 'running'))",
            name="ck_ingest_jobs_error_code_matches_status",
        ),
        CheckConstraint("attempts >= 0", name="ck_ingest_jobs_attempts_nonneg"),
        CheckConstraint("max_attempts >= 1", name="ck_ingest_jobs_max_attempts_positive"),
        # The sweep's query: claimable rows, oldest first.
        Index("ix_ingest_jobs_claimable", "status", "next_attempt_at"),
        Index("ix_ingest_jobs_created_at_desc", created_at.desc()),
    )


class DocumentChunk(Base):
    """One embedded unit of text. Joins 1:1 to `document_chunk_vectors.chunk_id`."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    """Gapless, from 0, in document reading order."""

    content: Mapped[str] = mapped_column(Text, nullable=False)
    """EXACTLY the bytes that were embedded, including the heading prefix. Storing
    anything else makes the vector unexplainable."""
    content_type: Mapped[ChunkContentType] = mapped_column(
        _pg_enum(ChunkContentType, "chunk_content_type"), nullable=False
    )

    heading_path: Mapped[str | None] = mapped_column(Text)
    """e.g. "Results > Cohort A > Baseline". The context the POC never prepended,
    which is the difference between "the mean was 4.2" and a useful chunk."""
    heading_level: Mapped[int | None] = mapped_column(SmallInteger)

    page_no: Mapped[int | None] = mapped_column(Integer)
    page_source: Mapped[PageSource] = mapped_column(
        _pg_enum(PageSource, "page_source"), nullable=False, server_default=PageSource.UNKNOWN.value
    )
    bbox: Mapped[dict | None] = mapped_column(JSONB)
    """Best-effort {l,t,r,b,coord_origin} of the matched item, for UI highlighting.
    NULL whenever page_source is not PROVENANCE."""

    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    """NOT NULL with NO default, deliberately. The POC had this column and never
    populated it, so it was NULL for the life of the project. Now an INSERT that
    forgets it raises IntegrityError at flush time."""
    char_count: Mapped[int] = mapped_column(Integer, nullable=False)

    embedding_model: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    document: Mapped[Document] = relationship(back_populates="chunks")

    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_index"),
        CheckConstraint("token_count > 0", name="ck_document_chunks_token_count_positive"),
        CheckConstraint("char_count > 0", name="ck_document_chunks_char_count_positive"),
        CheckConstraint("chunk_index >= 0", name="ck_document_chunks_index_nonneg"),
    )


class ChatSession(Base):
    """One conversation. The source of truth for its own history.

    Ollama's `/api/generate` offers a `context` field that would let the server
    hold conversation state for us. We deliberately do not use it: the message list
    is rebuilt from these rows on every turn, so a restarted or model-evicted
    Ollama cannot lose or alter what was said.
    """

    __tablename__ = "chat_sessions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)

    title: Mapped[str | None] = mapped_column(Text)
    """Derived from the first question. Nullable so turn 1 need not wait for it."""

    document_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("documents.id", ondelete="SET NULL"), index=True
    )
    """Set to chat with one document only. SET NULL rather than CASCADE for the same
    reason as `ingest_jobs.document_id`: deleting a document must leave the
    conversation about it readable. A session whose document is gone silently
    widens to the whole corpus, which is the better failure of the two."""

    last_message_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    """Denormalised so the sidebar can order sessions without aggregating messages."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    messages: Mapped[list[ChatMessage]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.turn_index",
    )

    __table_args__ = (Index("ix_chat_sessions_last_message_at_desc", last_message_at.desc()),)


class ChatMessage(Base):
    """One turn. User rows carry only text; assistant rows carry the audit trail.

    The bookkeeping columns are not decoration. Three numbers in the retrieval and
    prompt design are admitted guesses -- the abstention threshold, the LLM token
    estimate, and the context window headroom -- and storing `top_score`,
    `estimated_prompt_tokens` and `prompt_tokens` per turn is what turns them from
    arguments into queries:

        SELECT abstained, min(top_score), avg(top_score), max(top_score)
          FROM chat_messages GROUP BY abstained;
    """

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    session_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    """Gapless, from 0. Ordering never depends on `created_at`, which two rows
    written in the same transaction can share."""

    role: Mapped[ChatRole] = mapped_column(_pg_enum(ChatRole, "chat_role"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    sources: Mapped[list | None] = mapped_column(JSONB)
    """The citation snapshot: every source that went into the prompt, in rank order.

    JSONB and NOT a join table with a foreign key to `document_chunks`, and the
    reason is decisive rather than a preference. `indexing.indexer._clear_existing`
    DELETEs and recreates every chunk row on reindex, so `document_chunks.id` is
    not stable across `POST /api/documents/{id}/reindex` by design. A foreign key
    would therefore either cascade-delete conversation history or blank itself on
    every reindex. Here `chunk_id` and `document_id` are recorded as plain data
    alongside a denormalised copy of the filename, heading path and page, so a past
    answer stays fully readable after a reindex or a document deletion.

    Each entry: {marker, cited, chunk_id, document_id, original_filename,
    heading_path, page_no, page_source, score, expanded_chunk_ids, truncated}.
    `cited` is what separates "the model actually used this" from "we offered it",
    which makes "how often is the top-ranked source the cited one?" -- the empirical
    check on the whole retrieval design -- a query over jsonb_array_elements."""

    # --- assistant-only bookkeeping; NULL on user rows ------------------------
    model: Mapped[str | None] = mapped_column(Text)
    """The Ollama tag that produced this text. Mirrors
    `document_chunks.embedding_model`: CHAT_MODEL is a setting rather than a
    constant, so "which model said this" has to stay answerable by query."""
    num_ctx: Mapped[int | None] = mapped_column(Integer)
    retrieval_query: Mapped[str | None] = mapped_column(Text)
    """What was actually embedded, which differs from `content` whenever the
    follow-up heuristic condensed the question. Without it, a bad retrieval is
    inexplicable after the fact."""
    estimated_prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer)
    """`prompt_eval_count` AS REPORTED BY OLLAMA. The audit for the estimate beside
    it: the only tokenizer in this project is bge's, which is not the tokenizer any
    Ollama model uses, so the estimate is a proxy and this is the ground truth."""
    completion_tokens: Mapped[int | None] = mapped_column(Integer)
    top_score: Mapped[float | None] = mapped_column(Float)
    """Best retrieval score for the turn, abstained or not. The observable that
    calibrates CHAT_ABSTAIN_SCORE from real use rather than from intuition."""
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    """True when retrieval scored below the floor and the model was never called."""
    duration_ms: Mapped[int | None] = mapped_column(Integer)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    session: Mapped[ChatSession] = relationship(back_populates="messages")

    __table_args__ = (
        UniqueConstraint("session_id", "turn_index", name="uq_chat_messages_session_turn"),
        CheckConstraint("turn_index >= 0", name="ck_chat_messages_turn_index_nonneg"),
        # A user row cannot carry generation bookkeeping. Same spirit as
        # ck_ingest_jobs_error_code_matches_status: the database refuses a shape
        # that would be meaningless, rather than trusting every writer.
        CheckConstraint(
            "role = 'assistant' OR ("
            "  model IS NULL AND prompt_tokens IS NULL AND completion_tokens IS NULL"
            "  AND abstained = false)",
            name="ck_chat_messages_generation_fields_are_assistant_only",
        ),
    )
