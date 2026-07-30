"""Engine, session factory, declarative base, and the FastAPI session dependency.

Kept deliberately close to the POC's `db/base.py`, which was fine as it was.
`pool_pre_ping=True` matters here for the same reason it did there: the worker
thread holds sessions across long Docling conversions, and a connection can be
dropped by the server in the meantime.
"""

from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from graph_rag.config import settings

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True, future=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    """Declarative base for every ORM model.

    Note that `document_chunk_vectors` is deliberately NOT an ORM model and is
    therefore invisible to `Base.metadata`. It is created by raw SQL in migration
    0002 and reached only through `db/vectors.py`. See the `include_object` hook in
    `db/migrations/env.py` for the consequence, which is that autogenerate would
    otherwise try to drop it.
    """


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a session that is always closed.

    Does not commit. Route handlers own their transactions -- see the
    "caller owns the transaction" rule in CLAUDE.md.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
