"""Chunk, embed and persist one already-parsed document.

Reads `content.md` and `docling.json` through `storage.artifacts`, never off a bare
relative path, so nothing depends on the process working directory.

**Indexing failure fails the job.** This is a deliberate reversal of the POC, which
wrapped its indexing call in a bare `except` plus `logger.exception`, so a job reported
`done` having produced zero chunks -- indistinguishable from a working document that
nobody can retrieve. The job's contract to the user is "this document is now
searchable"; a parse that succeeded into an unsearchable document has not met it.

The recovery path for the case that motivated the POC's leniency -- artifacts are fine,
indexing broke -- is `scripts/reindex_document.py`, which re-chunks and re-embeds
without re-parsing. So a transient embedding failure costs a reindex, not a reparse, and
the job status stays honest.

**Nothing here commits.** `db.flush()` only, so the chunk rows, the vectors and the
document's `indexed_at` all land in one transaction owned by the worker.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from graph_rag.config.logging import JobLogger
from graph_rag.db import vectors
from graph_rag.db.enums import ChunkContentType, JobErrorCode
from graph_rag.db.models import Document, DocumentChunk
from graph_rag.db.repository import utcnow
from graph_rag.indexing import embeddings
from graph_rag.indexing.chunking import chunk_document
from graph_rag.storage import artifacts


@dataclass(frozen=True, slots=True)
class IndexResult:
    document_id: int
    chunk_count: int
    table_chunk_count: int
    oversized_table_count: int
    table_pages_trustworthy: bool


class IndexFailed(Exception):
    """Chunking, embedding or persistence failed. Carries a `JobErrorCode`."""

    def __init__(self, message: str, code: JobErrorCode) -> None:
        self.code = code
        super().__init__(message)


class NothingToIndex(Exception):
    """The document parsed cleanly and produced no chunks.

    A separate exception from `IndexFailed` because the worker turns it into a SKIPPED
    job with `EMPTY_DOCUMENT` rather than a failure -- it is a property of the document,
    not a fault.
    """


def index_document(
    db: Session,
    document: Document,
    log: JobLogger,
    *,
    replace: bool = True,
) -> IndexResult:
    """Chunk + embed + persist. Flushes but does NOT commit."""
    try:
        markdown = artifacts.read_text(document.content_md_path)
        docling = artifacts.load_json(document.docling_json_path)
    except (OSError, ValueError) as exc:
        raise IndexFailed(
            f"could not read artifacts for document {document.id}: {exc}",
            JobErrorCode.STORAGE_ERROR,
        ) from exc

    try:
        result = chunk_document(markdown, docling)
    except Exception as exc:  # noqa: BLE001 - normalise into a typed code
        raise IndexFailed(
            f"chunking failed for document {document.id}: {exc!r}",
            JobErrorCode.CHUNK_ERROR,
        ) from exc

    if not result.chunks:
        raise NothingToIndex(
            f"document {document.id} produced no chunks from "
            f"{len(markdown)} characters of markdown"
        )

    try:
        vectors_out = embeddings.embed_passages([chunk.content for chunk in result.chunks])
    except Exception as exc:  # noqa: BLE001
        raise IndexFailed(
            f"embedding failed for document {document.id}: {exc!r}",
            JobErrorCode.EMBED_ERROR,
        ) from exc

    if len(vectors_out) != len(result.chunks):  # pragma: no cover - guard
        raise IndexFailed(
            f"embedded {len(vectors_out)} vectors for {len(result.chunks)} chunks",
            JobErrorCode.EMBED_ERROR,
        )

    if replace:
        _clear_existing(db, document.id)

    model = embeddings.MODEL_NAME
    rows = [
        DocumentChunk(
            document_id=document.id,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            content_type=chunk.content_type,
            heading_path=chunk.heading_path,
            heading_level=chunk.heading_level,
            page_no=chunk.page_no,
            page_source=chunk.page_source,
            bbox=chunk.bbox,
            token_count=chunk.token_count,
            char_count=chunk.char_count,
            embedding_model=model,
        )
        for chunk in result.chunks
    ]
    db.add_all(rows)
    # Flush to assign ids: the vector table's primary key is the chunk id.
    db.flush()

    vectors.store_chunk_vectors(
        db, ((row.id, vector) for row, vector in zip(rows, vectors_out, strict=True))
    )

    document.chunk_count = len(rows)
    document.table_chunk_count = result.table_chunk_count
    document.oversized_table_count = result.oversized_table_count
    document.embedding_model = model
    document.embedding_dim = vectors.EMBED_DIM
    document.indexed_at = utcnow()
    db.flush()

    log.info(
        "chunks_indexed",
        document_id=document.id,
        chunks=len(rows),
        table_chunks=result.table_chunk_count,
        oversized_tables=result.oversized_table_count,
        table_pages_trustworthy=result.table_pages_trustworthy,
        model=model,
    )
    if result.oversized_table_count:
        log.warning(
            "document_has_oversized_tables",
            document_id=document.id,
            count=result.oversized_table_count,
            note="these chunks exceed the model window and were truncated by it",
        )

    return IndexResult(
        document_id=document.id,
        chunk_count=len(rows),
        table_chunk_count=result.table_chunk_count,
        oversized_table_count=result.oversized_table_count,
        table_pages_trustworthy=result.table_pages_trustworthy,
    )


def _clear_existing(db: Session, document_id: int) -> None:
    """Remove a document's chunks and vectors before reindexing. Does not commit.

    Vectors go first and explicitly: the FK cascade fires on a DELETE of the chunk
    rows, but deleting through the ORM query API does not reliably trigger it, so the
    seam is called directly rather than relied upon implicitly.
    """
    vectors.delete_document_vectors(db, document_id)
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete(
        synchronize_session=False
    )
    db.flush()


def summarise_content_types(chunks: list[DocumentChunk]) -> dict[str, int]:
    """Counts by content type. Used by the API's document detail response."""
    counts = {kind.value: 0 for kind in ChunkContentType}
    for chunk in chunks:
        counts[chunk.content_type.value] = counts.get(chunk.content_type.value, 0) + 1
    return counts
