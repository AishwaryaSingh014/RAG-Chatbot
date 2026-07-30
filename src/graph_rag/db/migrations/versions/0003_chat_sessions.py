"""chat_role enum + chat_sessions, chat_messages

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-30

Same two-part enum handling as 0001, for the same reason: explicit `CREATE TYPE`
DDL, and `create_type=False` on the column so SQLAlchemy does not emit a second one
when it builds the table.

`page_source` is deliberately NOT created here. It already exists from 0001, and the
citation snapshot stores it inside a JSONB document rather than as a column anyway --
so this migration adds exactly one new type.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


# Literals, intentionally duplicated from db/enums.py rather than imported: a
# migration is immutable history, so importing a live enum would mean that adding a
# member silently rewrites this file. tests/test_migration_enums_match_python_enums.py
# asserts that head still agrees, and the fix when it fails is a NEW migration with
# `ALTER TYPE chat_role ADD VALUE`, never an edit here.
_CHAT_ROLE_VALUES = ("user", "assistant")

_ENUM_TYPES = {
    "chat_role": _CHAT_ROLE_VALUES,
}

CHAT_ROLE = postgresql.ENUM(name="chat_role", create_type=False)


def upgrade() -> None:
    for type_name, values in _ENUM_TYPES.items():
        rendered = ", ".join(f"'{value}'" for value in values)
        op.execute(f"CREATE TYPE {type_name} AS ENUM ({rendered})")

    op.create_table(
        "chat_sessions",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("title", sa.Text(), nullable=True),
        # SET NULL, not CASCADE: deleting a document must leave the conversation
        # about it readable, exactly as ingest_jobs.document_id does.
        sa.Column(
            "document_id",
            sa.BigInteger(),
            sa.ForeignKey("documents.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("last_message_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_chat_sessions_document_id", "chat_sessions", ["document_id"])
    op.create_index(
        "ix_chat_sessions_last_message_at_desc",
        "chat_sessions",
        [sa.text("last_message_at DESC")],
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column(
            "session_id",
            sa.BigInteger(),
            sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("turn_index", sa.Integer(), nullable=False),
        sa.Column("role", CHAT_ROLE, nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        # The citation snapshot. JSONB rather than a join table because
        # indexing.indexer._clear_existing deletes and recreates every chunk row on
        # reindex, so document_chunks.id is not stable and a foreign key here would
        # blank itself on every reindex.
        sa.Column("sources", postgresql.JSONB(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("num_ctx", sa.Integer(), nullable=True),
        sa.Column("retrieval_query", sa.Text(), nullable=True),
        sa.Column("estimated_prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("top_score", sa.Float(), nullable=True),
        sa.Column("abstained", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint("session_id", "turn_index", name="uq_chat_messages_session_turn"),
        sa.CheckConstraint("turn_index >= 0", name="ck_chat_messages_turn_index_nonneg"),
        sa.CheckConstraint(
            "role = 'assistant' OR ("
            "  model IS NULL AND prompt_tokens IS NULL AND completion_tokens IS NULL"
            "  AND abstained = false)",
            name="ck_chat_messages_generation_fields_are_assistant_only",
        ),
    )
    op.create_index("ix_chat_messages_session_id", "chat_messages", ["session_id"])


def downgrade() -> None:
    op.drop_table("chat_messages")
    op.drop_table("chat_sessions")

    # After the tables that reference them, hence the reversed order.
    for type_name in reversed(list(_ENUM_TYPES)):
        op.execute(f"DROP TYPE IF EXISTS {type_name}")
