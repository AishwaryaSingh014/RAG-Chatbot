"""The pgvector seam. The ONLY module that names `document_chunk_vectors`.

Why a seam at all
-----------------
The vector table lives outside the ORM: it is created by raw SQL in migration 0002
because `vector(768)` is not a SQLAlchemy type we want in `Base.metadata` (see the
`include_object` hook in `db/migrations/env.py` for what happens if it is). Routing
every access through this module means the raw-SQL boundary is one file wide, and
swapping the store later touches only this file. That rule is inherited verbatim
from the POC's CLAUDE.md and it is worth keeping.

Transaction rule, also inherited: **nothing here commits.** The caller owns the
transaction, so chunk text and chunk vectors land in the same commit or neither
does. Helpers `flush()` at most.

On cosine distance and normalization
------------------------------------
The POC's docstring said `<=>` is correct "because embeddings are L2-normalized".
That reasoning is wrong -- `<=>` computes cosine distance regardless of vector
magnitude. Normalizing is still worth doing, for two different reasons:

  * it makes `1 - distance` a clean cosine similarity, so the API can report a
    score without rescaling, and
  * it makes `<->` (L2) and `<#>` (inner product) monotonically equivalent to
    `<=>`, so switching operator or index class later cannot silently change the
    ranking.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final, NamedTuple

from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

EMBED_DIM: Final[int] = 768
"""Must match `vector(768)` in migration 0002_chunk_vectors.

This is a constant, not a setting, on purpose. An env var here would turn an
impossible-by-construction mismatch into a runtime failure on every insert. It is
also asserted against the live model in `indexing/embeddings.get_model()` and
against the deployed column in `scripts/check_pgvector.py`.
"""

_VEC_TABLE: Final[str] = "document_chunk_vectors"

# Over-fetch factor for filtered searches. pgvector's HNSW applies WHERE *after*
# the index scan, so a filtered query can return fewer than k rows even when more
# exist. See search_chunks.
_FILTER_OVERFETCH: Final[int] = 10


class VectorHit(NamedTuple):
    chunk_id: int
    distance: float
    """pgvector cosine distance. 0.0 is identical, 2.0 is opposite."""


def _validate(vector: Sequence[float]) -> Sequence[float]:
    if len(vector) != EMBED_DIM:
        raise ValueError(
            f"expected a {EMBED_DIM}-dim vector, got {len(vector)}. "
            f"The {_VEC_TABLE}.embedding column is vector({EMBED_DIM})."
        )
    return vector


def store_chunk_vectors(
    db: Session, rows: Iterable[tuple[int, Sequence[float]]]
) -> None:
    """Upsert vectors for freshly-persisted chunks.

    `rows` is (chunk_id, vector). Chunk ids must already exist, so the caller
    flushes the chunk rows first.

    Does not commit -- the caller owns the transaction, so chunk text and vectors
    commit together.
    """
    payload = [
        {"chunk_id": chunk_id, "embedding": list(_validate(vector))}
        for chunk_id, vector in rows
    ]
    if not payload:
        return

    stmt = text(
        f"INSERT INTO {_VEC_TABLE} (chunk_id, embedding) "
        "VALUES (:chunk_id, :embedding) "
        "ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding"
    ).bindparams(bindparam("embedding", type_=Vector(EMBED_DIM)))
    db.execute(stmt, payload)


def delete_chunk_vectors(db: Session, chunk_ids: Iterable[int]) -> None:
    """Remove vectors for the given chunk ids.

    Rarely needed directly: deleting a `document_chunks` row cascades to its
    vector. Here for the reindex path, which replaces chunks wholesale.

    Does not commit -- the caller owns the transaction.
    """
    ids = list(chunk_ids)
    if not ids:
        return
    db.execute(
        text(f"DELETE FROM {_VEC_TABLE} WHERE chunk_id = ANY(:ids)"), {"ids": ids}
    )


def delete_document_vectors(db: Session, document_id: int) -> int:
    """Delete every vector belonging to one document. Returns the row count.

    Used by reindex, where the chunk rows are being replaced rather than the
    document deleted (so the FK cascade would not fire on its own).

    Does not commit -- the caller owns the transaction.
    """
    result = db.execute(
        text(
            f"DELETE FROM {_VEC_TABLE} WHERE chunk_id IN "
            "(SELECT id FROM document_chunks WHERE document_id = :document_id)"
        ),
        {"document_id": document_id},
    )
    return result.rowcount or 0


def fetch_chunk_vectors(db: Session, chunk_ids: Iterable[int]) -> dict[int, list[float]]:
    """Return {chunk_id: vector}. Missing ids are simply absent from the result."""
    ids = list(chunk_ids)
    if not ids:
        return {}
    rows = db.execute(
        text(
            f"SELECT chunk_id, embedding FROM {_VEC_TABLE} WHERE chunk_id = ANY(:ids)"
        ).bindparams(bindparam("ids")),
        {"ids": ids},
    ).all()
    # pgvector's SQLAlchemy integration returns a numpy array for a vector column
    # when the type is known. Through a raw text() query it comes back as the
    # pgvector string form "[0.1,0.2,...]", so normalize both shapes here rather
    # than making every caller guess.
    out: dict[int, list[float]] = {}
    for chunk_id, embedding in rows:
        if isinstance(embedding, str):
            out[chunk_id] = [float(part) for part in embedding.strip("[]").split(",")]
        else:
            out[chunk_id] = [float(value) for value in embedding]
    return out


def search_chunks(
    db: Session,
    query_vector: Sequence[float],
    k: int = 5,
    document_id: int | None = None,
) -> list[VectorHit]:
    """The k nearest chunks to `query_vector`, nearest first, by cosine distance.

    `query_vector` must come from `indexing.embeddings.embed_query`, which prepends
    the BGE query instruction. Passing an `embed_passages` vector here silently
    degrades recall -- the asymmetry is the point of the prefix.

    HNSW caveat, honestly: when `document_id` is given, pgvector applies the WHERE
    clause *after* the index scan, so a filtered query can return fewer than `k`
    rows even when more matching chunks exist. We over-fetch by
    `_FILTER_OVERFETCH` and truncate, which makes it very unlikely rather than
    impossible. If it ever bites, raise `hnsw.ef_search` for the session or add a
    partial index -- neither is a design change.
    """
    _validate(query_vector)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    params: dict[str, object] = {"q": list(query_vector), "k": k}
    if document_id is None:
        sql = (
            f"SELECT v.chunk_id, v.embedding <=> :q AS distance "
            f"FROM {_VEC_TABLE} v "
            "ORDER BY v.embedding <=> :q "
            "LIMIT :k"
        )
    else:
        sql = (
            f"SELECT v.chunk_id, v.embedding <=> :q AS distance "
            f"FROM {_VEC_TABLE} v "
            "JOIN document_chunks c ON c.id = v.chunk_id "
            "WHERE c.document_id = :document_id "
            "ORDER BY v.embedding <=> :q "
            "LIMIT :overfetch"
        )
        params["document_id"] = document_id
        params["overfetch"] = k * _FILTER_OVERFETCH

    stmt = text(sql).bindparams(bindparam("q", type_=Vector(EMBED_DIM)))
    rows = db.execute(stmt, params).all()
    return [VectorHit(chunk_id=row[0], distance=float(row[1])) for row in rows[:k]]


def count_vectors(db: Session) -> int:
    """Total stored vectors. Used by /api/stats and by the cascade tests."""
    return int(db.execute(text(f"SELECT count(*) FROM {_VEC_TABLE}")).scalar_one())


def vector_column_dim(db: Session) -> int:
    """Introspect the deployed `embedding vector(N)` column width.

    Exists so `scripts/check_pgvector.py` can prove the database and `EMBED_DIM`
    agree, rather than discovering the disagreement on the first insert. pgvector
    encodes N in `atttypmod` directly.
    """
    dim = db.execute(
        text(
            "SELECT atttypmod FROM pg_attribute "
            "WHERE attrelid = :table_name::regclass AND attname = 'embedding'"
        ),
        {"table_name": _VEC_TABLE},
    ).scalar_one()
    return int(dim)
