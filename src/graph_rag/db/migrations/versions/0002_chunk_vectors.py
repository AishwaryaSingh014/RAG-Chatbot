"""pgvector extension + document_chunk_vectors + HNSW cosine index

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-30

Raw SQL on purpose. This table stays outside `Base.metadata` so `vector(768)` never
needs to be a SQLAlchemy column type in the models, and every access goes through
the seam in `db/vectors.py`. The `include_object` hook in `env.py` is what stops
autogenerate from proposing to drop it.

Note that 768 is a LITERAL here, not interpolated from `db.vectors.EMBED_DIM`. A
migration is immutable history; interpolating a live constant would mean that
editing EMBED_DIM silently rewrites the past. The agreement between the two is
verified at runtime instead -- `indexing.embeddings.get_model()` asserts the model's
dimension, and `scripts/check_pgvector.py` introspects the deployed column.
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Requires either a superuser or a role with CREATE privilege on the database.
    # If this line fails, run it once manually as the postgres user:
    #   sudo -u postgres psql -d graphrag -c 'CREATE EXTENSION IF NOT EXISTS vector;'
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.execute(
        """
        CREATE TABLE document_chunk_vectors (
            chunk_id  BIGINT PRIMARY KEY
                      REFERENCES document_chunks(id) ON DELETE CASCADE,
            embedding vector(768) NOT NULL
        )
        """
    )

    # HNSW rather than IVFFlat: it needs no training pass, so it works on an empty
    # table and stays correct as rows arrive. m=16 / ef_construction=64 are
    # pgvector's documented defaults and are ample at this scale.
    op.execute(
        """
        CREATE INDEX ix_document_chunk_vectors_embedding_hnsw
            ON document_chunk_vectors
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """
    )


def downgrade() -> None:
    # The index is dropped with the table. The extension is deliberately left in
    # place: other databases or schemas may depend on it, and dropping it is not
    # this migration's business.
    op.execute("DROP TABLE IF EXISTS document_chunk_vectors")
