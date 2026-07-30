"""The database-touching half of retrieval: embed, search, hydrate, rank, expand.

Takes a `Session`; **never commits** -- the caller owns the transaction, per the rule in
CLAUDE.md. Reads only.

The one architectural point: every ORM row is converted to a frozen `Candidate` before
it leaves this module. A `DocumentChunk` carries its `Session` with it, and touching
`chunk.document` after that session closes raises `DetachedInstanceError` -- which would
happen every time, because the SSE generator runs *after* the route handler returns.
Converting at this boundary is what makes streaming safe rather than intermittently
broken.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from graph_rag.chat import ranking
from graph_rag.chat.types import Candidate, Neighbour, RetrievalQuery
from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.models import DocumentChunk
from graph_rag.db.repository import load_chunks_by_document_indexes
from graph_rag.db.vectors import fetch_chunk_vectors, search_chunks
from graph_rag.indexing import embeddings


def to_candidate(chunk: DocumentChunk, distance: float) -> Candidate:
    """One ORM row to plain data. Reads `chunk.document`, so it needs a live Session."""
    document = chunk.document
    return Candidate(
        chunk_id=chunk.id,
        document_id=chunk.document_id,
        chunk_index=chunk.chunk_index,
        content=chunk.content,
        content_type=(
            chunk.content_type.value
            if hasattr(chunk.content_type, "value")
            else str(chunk.content_type)
        ),
        heading_path=chunk.heading_path,
        page_no=chunk.page_no,
        page_source=chunk.page_source,
        token_count=chunk.token_count,
        original_filename=document.original_filename,
        doc_format=document.doc_format,
        distance=distance,
        score=1.0 - distance,
    )


def _hydrate(
    db: Session, hits: Sequence[tuple[int, float]]
) -> list[Candidate]:
    """Load chunk rows for `(chunk_id, distance)` pairs, PRESERVING the given order.

    Iterating the hits rather than the dict is the whole point: `load_chunks_by_ids`
    returns a mapping, and traversing it would scramble the ranking that the vector
    search just spent an index scan producing. `api/routers/search.py` makes the same
    point about the same function.

    `selectinload(DocumentChunk.document)` avoids one query per distinct document, which
    at k=30 across 30 documents would be 30 extra round trips.
    """
    if not hits:
        return []

    rows = db.scalars(
        select(DocumentChunk)
        .where(DocumentChunk.id.in_([chunk_id for chunk_id, _ in hits]))
        .options(selectinload(DocumentChunk.document))
    )
    by_id = {row.id: row for row in rows}

    candidates: list[Candidate] = []
    for chunk_id, distance in hits:
        chunk = by_id.get(chunk_id)
        if chunk is None:  # pragma: no cover - deleted between the two queries
            continue
        candidates.append(to_candidate(chunk, distance))
    return candidates


def search(
    db: Session,
    query: RetrievalQuery,
    *,
    candidates: int | None = None,
    document_id: int | None = None,
) -> list[Candidate]:
    """Embed the query (or both queries) and return fused, hydrated candidates.

    Two embeddings and two HNSW scans when `also_search` is set: roughly 40 ms of CPU
    and a couple of milliseconds of index work, which buys the guarantee that a
    condensed query cannot lose to its own dilution.
    """
    limit = settings.CHAT_RETRIEVE_CANDIDATES if candidates is None else candidates

    texts = [query.primary]
    if query.also_search and query.also_search != query.primary:
        texts.append(query.also_search)

    result_sets: list[list[Candidate]] = []
    for text in texts:
        vector = embeddings.embed_query(text)
        hits = search_chunks(db, vector, k=limit, document_id=document_id)
        result_sets.append(_hydrate(db, [(hit.chunk_id, hit.distance) for hit in hits]))

    if len(result_sets) == 1:
        return result_sets[0]
    return ranking.reciprocal_rank_fusion(result_sets)


def vectors_for(db: Session, candidates: Sequence[Candidate]) -> dict[int, list[float]]:
    """The candidates' own vectors, for MMR and the cosine dedup pass.

    One `SELECT` for the whole set (~92 KB at 30 candidates of 768 float4). Routed
    through `db.vectors` because that module is the only place allowed to name the
    vector table -- invariant 1.
    """
    if not candidates:
        return {}
    return fetch_chunk_vectors(db, [candidate.chunk_id for candidate in candidates])


def expand_neighbours(
    db: Session,
    selected: Sequence[Candidate],
    *,
    top_n: int | None = None,
    radius: int | None = None,
) -> dict[int, list[Neighbour]]:
    """Adjacent chunks for the highest-ranked selections. `{chunk_id: [Neighbour, ...]}`.

    Why: a 510-token cut lands mid-argument, and chunk n+1 holds the rest of the answer
    while its own embedding is about something else -- so it is never retrieved on its
    own merits. `chunk_index` is gapless from 0 with a unique constraint, so neighbours
    are a plain lookup.

    Three rules, each with a test:

    * Only the top `CHAT_EXPAND_TOP_N` selections are expanded. A neighbour costs about
      as many tokens as a whole distinct source, so it must never win that trade -- which
      is also why the caller only spends LEFTOVER budget on this.
    * A neighbour that is itself already selected is skipped, or the same text would
      appear twice under two different markers.
    * Neighbours never cross a document boundary. The lookup key is
      `(document_id, chunk_index)`, so they structurally cannot -- and a test pins that
      down, because "structurally cannot" is a claim about code that can be edited.
    """
    if not settings.CHAT_EXPAND_NEIGHBOURS or not selected:
        return {}

    n = settings.CHAT_EXPAND_TOP_N if top_n is None else top_n
    r = settings.CHAT_EXPAND_RADIUS if radius is None else radius
    if n <= 0 or r <= 0:
        return {}

    heads = list(selected)[:n]
    selected_ids = {candidate.chunk_id for candidate in selected}

    wanted: list[tuple[int, int]] = []
    for candidate in heads:
        for offset in range(-r, r + 1):
            if offset == 0:
                continue
            index = candidate.chunk_index + offset
            if index >= 0:
                wanted.append((candidate.document_id, index))

    if not wanted:
        return {}

    found = load_chunks_by_document_indexes(db, wanted)

    expansions: dict[int, list[Neighbour]] = {}
    for candidate in heads:
        neighbours: list[Neighbour] = []
        for offset in range(-r, r + 1):
            if offset == 0:
                continue
            chunk = found.get((candidate.document_id, candidate.chunk_index + offset))
            if chunk is None or chunk.id in selected_ids:
                continue
            neighbours.append(
                Neighbour(
                    chunk_id=chunk.id,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                )
            )
        if neighbours:
            expansions[candidate.chunk_id] = neighbours

    return expansions


def rank(
    candidates: Sequence[Candidate],
    vectors: dict[int, list[float]],
    *,
    k: int | None = None,
) -> tuple[list[Candidate], list[int]]:
    """Floor, dedup and diversify. Returns `(selected, deduplicated_chunk_ids)`.

    Pure -- it is here rather than in `ranking.py` only to keep the pipeline order
    readable in one place, and it takes no Session.
    """
    filtered = ranking.apply_relevance_floor(candidates)
    deduplicated, dropped = ranking.deduplicate(filtered, vectors)
    selected = ranking.select_context(deduplicated, vectors, k=k)
    return selected, dropped


def log_retrieval(
    query: RetrievalQuery,
    candidates: Sequence[Candidate],
    selected: Sequence[Candidate],
    dropped: Sequence[int],
    *,
    document_id: int | None = None,
) -> None:
    """One greppable line per turn. `distinct_documents` is how CHAT_MMR_LAMBDA gets
    tuned against real data rather than argued about."""
    log_event(
        logging.INFO,
        "chat_retrieved",
        candidates=len(candidates),
        selected=len(selected),
        deduplicated=len(dropped),
        distinct_documents=ranking.distinct_documents(selected),
        top_score=round(max((c.score for c in candidates), default=0.0), 4),
        condensed=query.condensed,
        gate_reason=query.gate_reason,
        document_id=document_id,
    )
