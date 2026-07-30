"""POST /api/search -- the reader for the vector store.

This endpoint is why the pipeline is verifiable at all. In the POC, `search_chunks` had
no caller outside its own tests, so the project paid the full embedding cost for a
write-only vector store and nothing ever checked that retrieval worked end to end.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from graph_rag.api.errors import DocumentNotFound
from graph_rag.api.schemas.search import SearchHit, SearchRequest, SearchResponse
from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.base import get_db
from graph_rag.db.repository import get_document, load_chunks_by_ids
from graph_rag.db.vectors import search_chunks
from graph_rag.indexing import embeddings

router = APIRouter(prefix=f"{settings.API_PREFIX}/search", tags=["search"])


@router.post("", response_model=SearchResponse)
def search(payload: SearchRequest, db: Session = Depends(get_db)) -> SearchResponse:
    if payload.document_id is not None and get_document(db, payload.document_id) is None:
        raise DocumentNotFound(f"no document with id {payload.document_id}")

    started = time.perf_counter()

    # embed_query, never embed_passages: the BGE instruction prefix is what the model
    # was trained to expect from a query, and omitting it degrades recall silently.
    query_vector = embeddings.embed_query(payload.query)
    hits = search_chunks(db, query_vector, k=payload.k, document_id=payload.document_id)

    chunks = load_chunks_by_ids(db, [hit.chunk_id for hit in hits])

    results: list[SearchHit] = []
    for hit in hits:
        # Iterating `hits` and not `chunks` preserves the seam's distance ordering; a
        # dict traversal would scramble the ranking.
        chunk = chunks.get(hit.chunk_id)
        if chunk is None:  # pragma: no cover - deleted between the two queries
            continue
        document = chunk.document
        results.append(
            SearchHit(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                score=1.0 - hit.distance,
                distance=hit.distance,
                content=chunk.content,
                content_type=chunk.content_type,
                heading_path=chunk.heading_path,
                page_no=chunk.page_no,
                page_source=chunk.page_source,
                token_count=chunk.token_count,
                original_filename=document.original_filename,
                doc_format=document.doc_format,
            )
        )

    log_event(
        logging.INFO,
        "search_performed",
        k=payload.k,
        hits=len(results),
        document_id=payload.document_id,
        top_distance=round(hits[0].distance, 4) if hits else None,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )

    return SearchResponse(
        query=payload.query,
        k=payload.k,
        embedding_model=embeddings.model_fingerprint(),
        results=results,
    )
