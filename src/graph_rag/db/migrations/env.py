"""Alembic environment.

Two things here are load-bearing:

1. The URL comes from `settings.DATABASE_URL`, not from alembic.ini, so one env var
   drives the app, the test suite and the migrations. (POC convention, kept.)
2. `include_object` excludes `document_chunk_vectors`. Without it, `alembic
   revision --autogenerate` emits `op.drop_table('document_chunk_vectors')` on
   every run, because that table is created by raw SQL in 0002 and is invisible to
   `Base.metadata`. The POC has this landmine armed today -- its env.py sets
   `target_metadata = Base.metadata` with no hook.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool

from graph_rag.config import settings
from graph_rag.db.base import Base

# Importing the models is what populates Base.metadata. Without this, autogenerate
# sees an empty schema and proposes dropping everything.
from graph_rag.db import models  # noqa: F401

config = context.config
config.set_main_option("sqlalchemy.url", settings.DATABASE_URL)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata

# Tables managed outside the ORM. Autogenerate must neither create nor drop these.
_UNMANAGED_TABLES = {"document_chunk_vectors"}


def include_object(object_, name, type_, reflected, compare_to):  # noqa: ANN001, ANN202
    """Hide raw-SQL-managed tables from autogenerate."""
    if type_ == "table" and name in _UNMANAGED_TABLES:
        return False
    return True


def run_migrations_offline() -> None:
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
