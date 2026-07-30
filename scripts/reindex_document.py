"""Re-chunk and re-embed a document from its existing artifacts. No re-parse.

    .venv/bin/python -m scripts.reindex_document 12
    .venv/bin/python -m scripts.reindex_document --all
    .venv/bin/python -m scripts.reindex_document --unindexed

This is the recovery path that lets `indexing/` fail a job honestly. Because a
transient embedding failure costs only a reindex -- seconds, not a full Docling
conversion -- there is no reason to report success on a document that produced no
chunks, which is what the POC did.

Also the tool for a chunking or model change: the artifacts are unchanged, so only the
derived data needs rebuilding. Per-document error handling, because one bad document
must not stop a batch.
"""

from __future__ import annotations

import argparse
import sys

from sqlalchemy import select

from graph_rag.config.logging import JobLogger, configure_logging
from graph_rag.db.base import SessionLocal
from graph_rag.db.models import Document
from graph_rag.indexing.indexer import IndexFailed, NothingToIndex, index_document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-chunk and re-embed documents.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("document_id", nargs="?", type=int, help="one document id")
    group.add_argument("--all", action="store_true", help="every document")
    group.add_argument(
        "--unindexed", action="store_true", help="only documents with indexed_at NULL"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()

    with SessionLocal() as db:
        if args.document_id is not None:
            documents = [db.get(Document, args.document_id)]
            if documents[0] is None:
                print(f"no document with id {args.document_id}", file=sys.stderr)
                return 1
        elif args.unindexed:
            documents = list(
                db.scalars(select(Document).where(Document.indexed_at.is_(None)))
            )
        else:
            documents = list(db.scalars(select(Document).order_by(Document.id)))

        if not documents:
            print("nothing to reindex")
            return 0

        if args.dry_run:
            for document in documents:
                print(
                    f"  would reindex {document.id:>5d}  {document.original_filename} "
                    f"({document.chunk_count} chunks now)"
                )
            return 0

        failures = 0
        for document in documents:
            log = JobLogger(document_id=document.id, source="reindex")
            try:
                result = index_document(db, document, log, replace=True)
            except NothingToIndex as exc:
                # Roll back this document only; the batch continues.
                db.rollback()
                failures += 1
                print(f"  {document.id:>5d}  skipped: {exc}")
                continue
            except IndexFailed as exc:
                db.rollback()
                failures += 1
                print(f"  {document.id:>5d}  failed [{exc.code.value}]: {exc}")
                continue
            db.commit()
            print(f"  {document.id:>5d}  ok: {result.chunk_count} chunks")

    print(f"\n{len(documents) - failures}/{len(documents)} reindexed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
