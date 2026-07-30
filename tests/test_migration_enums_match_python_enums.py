"""Tier 1: the enum values in migration 0001 must still match db/enums.py.

Migration 0001 hardcodes the enum members as string literals rather than importing
them from `db/enums.py`, and that is deliberate -- a migration is immutable history,
so importing a live enum would mean adding a member silently rewrites the past.

The cost of that decision is drift: add `JobErrorCode.OCR_FAILED` and nothing stops
the Python enum and the Postgres type from disagreeing until an INSERT fails at
runtime with a confusing "invalid input value for enum" error.

This test is what pays that cost. If it fails, the fix is a NEW migration with
`ALTER TYPE ... ADD VALUE`, not an edit to 0001.

Needs no database.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from graph_rag.db.enums import (
    ChatRole,
    ChunkContentType,
    JobErrorCode,
    JobStatus,
    PageSource,
)

_MIGRATION = "graph_rag.db.migrations.versions.0001_initial_schema"
_MIGRATION_0003 = "graph_rag.db.migrations.versions.0003_chat_sessions"


def _migration_module():
    # The module name starts with a digit, so it cannot be imported with a normal
    # `import` statement -- importlib takes the string form fine.
    return importlib.import_module(_MIGRATION)


def _migration_0003_module():
    return importlib.import_module(_MIGRATION_0003)


def _read_migration_0003_source() -> str:
    return Path(_migration_0003_module().__file__).read_text(encoding="utf-8")


def test_migration_declares_exactly_the_four_enum_types() -> None:
    migration = _migration_module()
    assert set(migration._ENUM_TYPES) == {
        "job_status",
        "job_error_code",
        "chunk_content_type",
        "page_source",
    }


def test_job_status_values_match_the_migration() -> None:
    migration = _migration_module()
    assert list(migration._ENUM_TYPES["job_status"]) == [s.value for s in JobStatus]


def test_job_error_code_values_match_the_migration() -> None:
    migration = _migration_module()
    assert list(migration._ENUM_TYPES["job_error_code"]) == [
        c.value for c in JobErrorCode
    ]


def test_chunk_content_type_values_match_the_migration() -> None:
    migration = _migration_module()
    assert list(migration._ENUM_TYPES["chunk_content_type"]) == [
        c.value for c in ChunkContentType
    ]


def test_page_source_values_match_the_migration() -> None:
    migration = _migration_module()
    assert list(migration._ENUM_TYPES["page_source"]) == [p.value for p in PageSource]


def test_migration_0003_declares_only_the_chat_role_type() -> None:
    """0003 must not re-create `page_source`, which 0001 already owns.

    A second `CREATE TYPE page_source` fails with "type already exists", so this is
    a real failure mode rather than a tidiness rule -- and it fails at
    `alembic upgrade head`, i.e. on a fresh install, not on the machine that wrote it.
    """
    assert set(_migration_0003_module()._ENUM_TYPES) == {"chat_role"}


def test_chat_role_values_match_migration_0003() -> None:
    migration = _migration_0003_module()
    assert list(migration._ENUM_TYPES["chat_role"]) == [r.value for r in ChatRole]


def test_chat_role_has_no_system_member() -> None:
    """The system prompt is code, rebuilt every turn. Persisting it would let a
    stale prompt be replayed as though it were part of the conversation.
    """
    assert "system" not in {r.value for r in ChatRole}


def test_check_constraint_covers_every_chat_role() -> None:
    """The chat_messages CHECK names 'assistant' explicitly. If the role vocabulary
    ever grows, the constraint has to be revisited rather than silently applying the
    user-row rule to the new role.
    """
    from graph_rag.db.models import ChatMessage

    constraint = next(
        c
        for c in ChatMessage.__table__.constraints
        if getattr(c, "name", None)
        == "ck_chat_messages_generation_fields_are_assistant_only"
    )
    assert "'assistant'" in str(constraint.sqltext)
    assert {r.value for r in ChatRole} == {"user", "assistant"}, (
        "the CHECK constraint assumes exactly two roles: a new role needs a new "
        "migration that revisits it"
    )


@pytest.mark.parametrize("table", ["chat_sessions", "chat_messages"])
def test_migration_0003_declares_the_same_columns_as_the_model(table: str) -> None:
    """Stand-in for `alembic revision --autogenerate`, which needs a live database.

    Autogenerate is the real drift detector, but it cannot run in tier 1. Adding a
    column to `db/models.py` and forgetting the migration is otherwise invisible
    until an INSERT fails on a machine that ran `upgrade head` from scratch -- never
    on the machine that wrote the model, whose database already has the column.
    """
    import re

    from graph_rag.db.base import Base

    source = _read_migration_0003_source()
    model_columns = {column.name for column in Base.metadata.tables[table].columns}

    # The sa.Column(...) names inside this table's create_table call.
    block = source.split(f'"{table}",', 1)[1]
    block = block[: block.index("op.create_index")]
    ddl_columns = set(re.findall(r'sa\.Column\(\s*"(\w+)"', block))

    assert model_columns == ddl_columns, (
        f"{table} drifted: only in the model={sorted(model_columns - ddl_columns)}, "
        f"only in migration 0003={sorted(ddl_columns - model_columns)}"
    )


@pytest.mark.parametrize("table", ["chat_sessions", "chat_messages"])
def test_every_chat_constraint_in_the_model_exists_in_migration_0003(table: str) -> None:
    from graph_rag.db.base import Base

    source = _read_migration_0003_source()
    named = [
        name
        for constraint in Base.metadata.tables[table].constraints
        if (name := getattr(constraint, "name", None)) and name.startswith(("ck_", "uq_"))
    ]
    missing = [name for name in named if name not in source]
    assert not missing, f"constraints in the model but not in migration 0003: {missing}"


def test_check_constraint_covers_every_job_status() -> None:
    """The ingest_jobs CHECK enumerates statuses by name. A new status that the
    constraint does not mention would be rejected by the database on write, so
    assert every status appears in it.
    """
    from graph_rag.db.models import IngestJob

    constraint = next(
        c
        for c in IngestJob.__table__.constraints
        if getattr(c, "name", None) == "ck_ingest_jobs_error_code_matches_status"
    )
    sql = str(constraint.sqltext)
    missing = [s.value for s in JobStatus if f"'{s.value}'" not in sql]
    assert not missing, f"statuses absent from the CHECK constraint: {missing}"
