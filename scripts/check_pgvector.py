"""Smoke-test the vector store: extension, table, column width, HNSW index.

    .venv/bin/python -m scripts.check_pgvector

Run this after `alembic upgrade head`. It proves the three things that would
otherwise fail on the first insert rather than at setup time:

  * the `vector` extension is installed in THIS database (not just some other one)
  * `document_chunk_vectors.embedding` is `vector(N)` with N == db.vectors.EMBED_DIM
  * the HNSW cosine index exists, so search is indexed rather than a seq scan

Exits non-zero on any failure, so it works in a setup script.
"""

from __future__ import annotations

import sys

from sqlalchemy import text

from graph_rag.config.logging import configure_logging
from graph_rag.db.base import SessionLocal
from graph_rag.db.vectors import EMBED_DIM, count_vectors, vector_column_dim

_HNSW_INDEX = "ix_document_chunk_vectors_embedding_hnsw"


def main() -> int:
    configure_logging()
    failures: list[str] = []

    with SessionLocal() as db:
        version = db.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar_one_or_none()
        if version is None:
            failures.append(
                "the `vector` extension is not installed in this database. Run:\n"
                "    sudo -u postgres psql -d graphrag -c 'CREATE EXTENSION vector;'"
            )
        else:
            print(f"  ok   pgvector extension       {version}")
            # HNSW landed in pgvector 0.5.0. Anything older cannot build the index
            # migration 0002 creates, so say so plainly instead of failing obscurely.
            major, minor, *_ = (int(part) for part in version.split(".")[:2])
            if (major, minor) < (0, 5):
                failures.append(
                    f"pgvector {version} predates HNSW (added in 0.5.0). Upgrade the "
                    "extension package."
                )

        exists = db.execute(
            text("SELECT to_regclass('document_chunk_vectors') IS NOT NULL")
        ).scalar_one()
        if not exists:
            failures.append(
                "table document_chunk_vectors is missing. Run `alembic upgrade head`."
            )
        else:
            print("  ok   document_chunk_vectors    present")

            dim = vector_column_dim(db)
            if dim != EMBED_DIM:
                failures.append(
                    f"embedding column is vector({dim}) but db.vectors.EMBED_DIM is "
                    f"{EMBED_DIM}. These must agree; add a migration rather than "
                    "editing EMBED_DIM alone."
                )
            else:
                print(f"  ok   embedding column width  vector({dim})")

            has_index = db.execute(
                text(
                    "SELECT 1 FROM pg_indexes "
                    "WHERE tablename = 'document_chunk_vectors' AND indexname = :name"
                ),
                {"name": _HNSW_INDEX},
            ).scalar_one_or_none()
            if not has_index:
                failures.append(
                    f"index {_HNSW_INDEX} is missing; vector search would fall back "
                    "to a sequential scan."
                )
            else:
                print(f"  ok   HNSW cosine index      {_HNSW_INDEX}")

            print(f"  --   vectors stored           {count_vectors(db)}")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    print("\nvector store OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
