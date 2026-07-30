"""Ingest a file or directory end to end, without the HTTP layer.

    .venv/bin/python -m scripts.ingest_local FILE_OR_DIR
    .venv/bin/python -m scripts.ingest_local DIR --recursive

Runs the same code path a job does -- parse, chunk, embed, persist -- but synchronously
and in-process, so it needs no running server or worker. Requires the database.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graph_rag.config.logging import JobLogger, configure_logging
from graph_rag.db.base import SessionLocal
from graph_rag.indexing.indexer import IndexFailed, NothingToIndex, index_document
from graph_rag.parsing.errors import ParseError
from graph_rag.parsing.orchestrator import parse_local
from graph_rag.db.repository import upsert_document


def ingest_one(path: Path) -> str:
    """Returns a one-line outcome description."""
    try:
        parsed = parse_local(path)
    except ParseError as exc:
        return f"{type(exc).__name__}[{exc.code.value}]: {exc}"

    with SessionLocal() as db:
        document = upsert_document(db, parsed)
        log = JobLogger(sha256=parsed.sha256[:12], source="ingest_local")
        try:
            result = index_document(db, document, log)
        except NothingToIndex:
            db.rollback()
            return "skipped: produced no chunks"
        except IndexFailed as exc:
            db.rollback()
            return f"index failed [{exc.code.value}]: {exc}"
        db.commit()
        return (
            f"ok: document {result.document_id}, {result.chunk_count} chunks "
            f"({result.table_chunk_count} tables)"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest a file or directory.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()

    if args.path.is_file():
        targets = [args.path]
    elif args.path.is_dir():
        pattern = "**/*" if args.recursive else "*"
        targets = sorted(p for p in args.path.glob(pattern) if p.is_file())
    else:
        print(f"not found: {args.path}", file=sys.stderr)
        return 1

    if not targets:
        print("nothing to ingest")
        return 0

    failures = 0
    for target in targets:
        outcome = ingest_one(target)
        if not outcome.startswith("ok"):
            failures += 1
        print(f"  {target.name:34s} {outcome}")

    print(f"\n{len(targets) - failures}/{len(targets)} ingested")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
