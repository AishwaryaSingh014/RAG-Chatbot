"""initial schema: enum types + documents, document_images, ingest_jobs, document_chunks

Revision ID: 0001
Revises:
Create Date: 2026-07-30

The four enum types are created by explicit DDL, and every ENUM object used as a
column type carries `create_type=False`. Both halves of that matter: without the
explicit DDL nothing creates the types, and without `create_type=False` SQLAlchemy
emits a second `CREATE TYPE` when it builds the first table that references one,
which fails with "type already exists".
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


# Value lists live here, as literals. They are intentionally duplicated from
# db/enums.py rather than imported: a migration is immutable history, so importing
# a live enum would mean adding a member silently rewrites this migration.
# tests/test_migration_enums_match_python_enums.py asserts head still agrees.
_JOB_STATUS_VALUES = ("queued", "running", "succeeded", "skipped", "failed")
_JOB_ERROR_CODE_VALUES = (
    "unsupported_format",
    "file_too_large",
    "duplicate_content",
    "empty_document",
    "parse_error",
    "chunk_error",
    "embed_error",
    "storage_error",
    "timeout",
    "interrupted",
    "internal_error",
)
_CHUNK_CONTENT_TYPE_VALUES = ("prose", "table")
_PAGE_SOURCE_VALUES = ("provenance", "inferred", "unknown")

_ENUM_TYPES = {
    "job_status": _JOB_STATUS_VALUES,
    "job_error_code": _JOB_ERROR_CODE_VALUES,
    "chunk_content_type": _CHUNK_CONTENT_TYPE_VALUES,
    "page_source": _PAGE_SOURCE_VALUES,
}

# create_type=False: the DDL above owns creation. Referencing the type by name only.
JOB_STATUS = postgresql.ENUM(name="job_status", create_type=False)
JOB_ERROR_CODE = postgresql.ENUM(name="job_error_code", create_type=False)
CHUNK_CONTENT_TYPE = postgresql.ENUM(name="chunk_content_type", create_type=False)
PAGE_SOURCE = postgresql.ENUM(name="page_source", create_type=False)


def upgrade() -> None:
    for type_name, values in _ENUM_TYPES.items():
        rendered = ", ".join(f"'{value}'" for value in values)
        op.execute(f"CREATE TYPE {type_name} AS ENUM ({rendered})")

    op.create_table(
        "documents",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("byte_size", sa.BigInteger(), nullable=False),
        sa.Column("mime_type", sa.Text(), nullable=True),
        sa.Column("doc_format", sa.Text(), nullable=False),
        sa.Column("page_count", sa.Integer(), nullable=True),
        sa.Column("original_path", sa.Text(), nullable=False),
        sa.Column("artifact_dir", sa.Text(), nullable=False),
        sa.Column("content_md_path", sa.Text(), nullable=False),
        sa.Column("docling_json_path", sa.Text(), nullable=False),
        sa.Column("is_truncated", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("truncation_note", sa.Text(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("table_chunk_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("oversized_table_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("embedding_model", sa.Text(), nullable=True),
        sa.Column("embedding_dim", sa.SmallInteger(), nullable=True),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint(
            "(is_truncated = false) OR (truncation_note IS NOT NULL)",
            name="ck_documents_truncation_note_present",
        ),
        sa.CheckConstraint("byte_size >= 0", name="ck_documents_byte_size_nonneg"),
    )
    op.create_index("ix_documents_sha256", "documents", ["sha256"], unique=True)
    op.create_index("ix_documents_doc_format", "documents", ["doc_format"])

    op.create_table(
        "document_images",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("rel_path", sa.Text(), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False, server_default="picture"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("document_id", "ordinal", name="uq_document_images_doc_ordinal"),
    )
    op.create_index("ix_document_images_document_id", "document_images", ["document_id"])

    op.create_table(
        "ingest_jobs",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("document_id", sa.BigInteger(), nullable=True),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("source_filename", sa.Text(), nullable=False),
        sa.Column("original_path", sa.Text(), nullable=False),
        sa.Column("byte_size", sa.BigInteger(), nullable=False),
        sa.Column("status", JOB_STATUS, nullable=False, server_default="queued"),
        sa.Column("error_code", JOB_ERROR_CODE, nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.Column("attempts", sa.SmallInteger(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.SmallInteger(), nullable=False, server_default="3"),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("chunk_count", sa.Integer(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="SET NULL"),
        # The database refuses the POC's shape, where a deliberate skip was stored
        # as status='failed' with the real reason only in prose.
        sa.CheckConstraint(
            "(status = 'succeeded' AND error_code IS NULL) OR "
            "(status = 'skipped'   AND error_code IS NOT NULL) OR "
            "(status = 'failed'    AND error_code IS NOT NULL) OR "
            "(status IN ('queued', 'running'))",
            name="ck_ingest_jobs_error_code_matches_status",
        ),
        sa.CheckConstraint("attempts >= 0", name="ck_ingest_jobs_attempts_nonneg"),
        sa.CheckConstraint("max_attempts >= 1", name="ck_ingest_jobs_max_attempts_positive"),
    )
    op.create_index("ix_ingest_jobs_sha256", "ingest_jobs", ["sha256"])
    op.create_index("ix_ingest_jobs_document_id", "ingest_jobs", ["document_id"])
    op.create_index("ix_ingest_jobs_claimable", "ingest_jobs", ["status", "next_attempt_at"])
    op.create_index(
        "ix_ingest_jobs_created_at_desc", "ingest_jobs", [sa.text("created_at DESC")]
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("document_id", sa.BigInteger(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_type", CHUNK_CONTENT_TYPE, nullable=False),
        sa.Column("heading_path", sa.Text(), nullable=True),
        sa.Column("heading_level", sa.SmallInteger(), nullable=True),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("page_source", PAGE_SOURCE, nullable=False, server_default="unknown"),
        sa.Column("bbox", postgresql.JSONB(), nullable=True),
        # NOT NULL with no server_default, deliberately: the POC had this column
        # and never populated it, so it was NULL for the project's lifetime. Now a
        # forgetful INSERT raises IntegrityError at flush time.
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("char_count", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_document_chunks_doc_index"),
        sa.CheckConstraint("token_count > 0", name="ck_document_chunks_token_count_positive"),
        sa.CheckConstraint("char_count > 0", name="ck_document_chunks_char_count_positive"),
        sa.CheckConstraint("chunk_index >= 0", name="ck_document_chunks_index_nonneg"),
    )
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"])


def downgrade() -> None:
    op.drop_table("document_chunks")
    op.drop_table("ingest_jobs")
    op.drop_table("document_images")
    op.drop_table("documents")

    # Types drop after the tables that reference them, hence the reversed order.
    for type_name in reversed(list(_ENUM_TYPES)):
        op.execute(f"DROP TYPE IF EXISTS {type_name}")
