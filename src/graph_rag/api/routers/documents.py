"""Document routes: upload, list, detail, content, chunks, images, reindex, delete.

The upload path is where the storage design pays off, and it does four things in a
specific order for specific reasons:

1. **Reject on Content-Length before reading a byte** -- advisory only, since the header
   is client-controlled, but it avoids reading 5 GB in order to refuse it.
2. **Stream to a temp file while hashing in the same pass.** Never `await file.read()`
   with no argument: a 64 MB upload must not sit in RAM, and the bytes must not be
   traversed twice. The size limit is enforced *during* the stream, so an oversized
   upload is refused mid-flight and the partial file is unlinked.
3. **Atomic rename into the content-addressed store.** The temp file lives under
   `ARTIFACT_ROOT/tmp`, so the rename is same-filesystem and therefore atomic.
4. **Commit the job row, THEN enqueue.** A queued row with no queue entry is
   recoverable (the reconciler and sweep both heal it); a queue entry with no row is
   not. See `worker/jobqueue.py`.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, PlainTextResponse
from sqlalchemy.orm import Session

from graph_rag.api.errors import (
    ArtifactMissing,
    DocumentNotFound,
    EmptyUpload,
    NotIndexedYet,
    UnsupportedUpload,
    UploadTooLarge,
)
from graph_rag.api.schemas.chunks import ChunkOut, ChunkPage
from graph_rag.api.schemas.documents import (
    ContentOut,
    DetectedFormatView,
    DocumentOut,
    UploadAccepted,
)
from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.base import get_db
from graph_rag.db.enums import JobStatus
from graph_rag.db.models import DocumentImage
from graph_rag.db.repository import (
    create_job,
    delete_document,
    get_document,
    get_document_by_sha256,
    list_document_chunks,
    list_documents,
)
from graph_rag.parsing.detect import detect_format
from graph_rag.parsing.formats import BY_KIND
from graph_rag.parsing.registry import REGISTRY
from graph_rag.storage import artifacts
from graph_rag.storage.hashing import sha256_stream
from graph_rag.worker.jobqueue import enqueue_job

router = APIRouter(prefix=f"{settings.API_PREFIX}/documents", tags=["documents"])

# Multipart framing adds a little to the body beyond the file itself; allow for it in
# the pre-read header check so a legitimately sized upload is not rejected.
_MULTIPART_SLACK = 8192


def _format_view(detected) -> DetectedFormatView:  # noqa: ANN001
    return DetectedFormatView(
        kind=detected.kind.value,
        mime=detected.mime,
        extension=detected.extension,
        detector=detected.detector,
        confidence=detected.confidence,
        disagreement=detected.disagreement,
        notes=list(detected.notes),
    )


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=UploadAccepted)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="the document to ingest"),
    db: Session = Depends(get_db),
) -> UploadAccepted:
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit():
        if int(content_length) > settings.MAX_UPLOAD_BYTES + _MULTIPART_SLACK:
            raise UploadTooLarge(
                f"upload exceeds MAX_UPLOAD_BYTES={settings.MAX_UPLOAD_BYTES}"
            )

    artifacts.ensure_root()
    temp_path = artifacts.new_temp_path()

    async def _blocks():
        while chunk := await file.read(settings.UPLOAD_CHUNK_BYTES):
            yield chunk

    # sha256_stream is sync, so the async read loop is materialised here rather than
    # inverted -- one pass over the bytes either way.
    digest_size = 0
    import hashlib

    digest = hashlib.sha256()
    try:
        with temp_path.open("wb") as sink:
            async for block in _blocks():
                digest_size += len(block)
                if digest_size > settings.MAX_UPLOAD_BYTES:
                    raise UploadTooLarge(
                        f"upload exceeds MAX_UPLOAD_BYTES="
                        f"{settings.MAX_UPLOAD_BYTES} (read {digest_size})"
                    )
                digest.update(block)
                sink.write(block)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    sha256 = digest.hexdigest()

    if digest_size == 0:
        temp_path.unlink(missing_ok=True)
        raise EmptyUpload("the uploaded file is empty")

    filename = file.filename or "upload"
    head = temp_path.open("rb").read(settings.DETECT_HEAD_BYTES)
    detected = detect_format(head, filename, file.content_type, path=temp_path)

    log_event(
        logging.INFO,
        "upload_received",
        filename=filename,
        size_bytes=digest_size,
        sha256=sha256[:12],
        kind=detected.kind.value,
        detector=detected.detector,
        confidence=detected.confidence,
    )

    spec = BY_KIND.get(detected.kind)
    if not detected.is_known or spec is None:
        temp_path.unlink(missing_ok=True)
        raise UnsupportedUpload(
            f"could not identify {filename!r} from its content or extension"
        )
    if detected.kind not in REGISTRY.claimed_kinds():
        temp_path.unlink(missing_ok=True)
        raise UnsupportedUpload(
            f"{detected.kind.value} is detected but not handled yet "
            f"(phase {spec.phase})"
        )

    original_path = artifacts.commit_original(temp_path, sha256, filename)

    existing = get_document_by_sha256(db, sha256)
    deduplicated = existing is not None and existing.indexed_at is not None

    job = create_job(
        db,
        sha256=sha256,
        source_filename=filename,
        original_path=original_path,
        byte_size=digest_size,
    )
    # Commit BEFORE enqueueing. See the module docstring.
    db.commit()
    db.refresh(job)
    enqueue_job(job.id)

    return UploadAccepted(
        job_id=job.id,
        document_id=existing.id if existing is not None else None,
        sha256=sha256,
        size_bytes=digest_size,
        filename=filename,
        status=JobStatus.QUEUED,
        deduplicated=deduplicated,
        format=_format_view(detected),
    )


@router.get("", response_model=list[DocumentOut])
def list_all(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    rows, _total = list_documents(db, limit=limit, offset=offset)
    return [_document_out(db, row) for row in rows]


@router.get("/{document_id}", response_model=DocumentOut)
def get_one(document_id: int, db: Session = Depends(get_db)) -> DocumentOut:
    document = get_document(db, document_id)
    if document is None:
        raise DocumentNotFound(f"no document with id {document_id}")
    return _document_out(db, document)


def _document_out(db: Session, document) -> DocumentOut:  # noqa: ANN001
    out = DocumentOut.model_validate(document)
    out.image_count = (
        db.query(DocumentImage).filter(DocumentImage.document_id == document.id).count()
    )
    return out


@router.get("/{document_id}/content")
def get_content(
    document_id: int,
    fmt: str = Query("json", pattern="^(json|markdown)$", alias="format"),
    db: Session = Depends(get_db),
):
    document = get_document(db, document_id)
    if document is None:
        raise DocumentNotFound(f"no document with id {document_id}")

    try:
        markdown = artifacts.read_text(document.content_md_path)
    except (OSError, artifacts.StorageError) as exc:
        # The row exists but the file does not: the tree and the database have diverged.
        raise ArtifactMissing(
            f"content.md for document {document_id} is missing from the artifact store"
        ) from exc

    if fmt == "markdown":
        return PlainTextResponse(markdown, media_type="text/markdown; charset=utf-8")

    return ContentOut(
        document_id=document.id,
        content_md_path=document.content_md_path,
        docling_json_path=document.docling_json_path,
        markdown=markdown,
        char_count=len(markdown),
    )


@router.get("/{document_id}/chunks", response_model=ChunkPage)
def get_chunks(
    document_id: int,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    content_type: str | None = Query(None, pattern="^(prose|table)$"),
    db: Session = Depends(get_db),
) -> ChunkPage:
    document = get_document(db, document_id)
    if document is None:
        raise DocumentNotFound(f"no document with id {document_id}")

    rows, total = list_document_chunks(
        db, document_id, limit=limit, offset=offset, content_type=content_type
    )
    return ChunkPage(
        document_id=document_id,
        total=total,
        limit=limit,
        offset=offset,
        chunks=[ChunkOut.model_validate(row) for row in rows],
    )


@router.get("/{document_id}/images/{ordinal}")
def get_image(document_id: int, ordinal: int, db: Session = Depends(get_db)):
    """Serve an extracted picture by its ORDINAL, never by a filename.

    Taking an integer is the whole point: no user-supplied string ever becomes a path
    component, so path traversal has nowhere to land. The POC served images by filename
    and defended it with a membership check against a JSON list.
    """
    image = (
        db.query(DocumentImage)
        .filter(DocumentImage.document_id == document_id, DocumentImage.ordinal == ordinal)
        .one_or_none()
    )
    if image is None:
        raise DocumentNotFound(f"no image {ordinal} for document {document_id}")

    path = artifacts.absolute(image.rel_path)
    if not path.is_file():
        raise ArtifactMissing(f"image {ordinal} of document {document_id} is missing")
    return FileResponse(path, media_type="image/png")


@router.post("/{document_id}/reindex", response_model=DocumentOut)
def reindex(document_id: int, db: Session = Depends(get_db)) -> DocumentOut:
    """Re-chunk and re-embed from the existing artifacts. No re-parse.

    This is the recovery path that lets `indexing/` fail a job honestly: a transient
    embedding failure costs a reindex rather than a full reparse, so there is no reason
    to report success on a document that produced no chunks.

    Synchronous, because chunk+embed on an already-parsed document is seconds, not
    minutes -- unlike a Docling conversion.
    """
    from graph_rag.config.logging import JobLogger
    from graph_rag.indexing.indexer import IndexFailed, NothingToIndex, index_document

    document = get_document(db, document_id)
    if document is None:
        raise DocumentNotFound(f"no document with id {document_id}")

    log = JobLogger(document_id=document.id, sha256=document.sha256[:12])
    try:
        index_document(db, document, log, replace=True)
    except NothingToIndex as exc:
        db.rollback()
        raise NotIndexedYet(str(exc)) from exc
    except IndexFailed as exc:
        db.rollback()
        raise NotIndexedYet(str(exc)) from exc
    db.commit()
    db.refresh(document)
    return _document_out(db, document)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_one(document_id: int, db: Session = Depends(get_db)) -> None:
    """Delete a document, its chunks, its vectors and its artifacts."""
    document = get_document(db, document_id)
    if document is None:
        raise DocumentNotFound(f"no document with id {document_id}")

    sha256 = document.sha256
    delete_document(db, document)
    db.commit()
    # Files last: a failure here leaves orphaned bytes, which is recoverable. Deleting
    # files first and then failing the commit would leave rows pointing at nothing.
    artifacts.delete_document_artifacts(sha256)
    log_event(logging.INFO, "document_deleted", document_id=document_id, sha256=sha256[:12])
