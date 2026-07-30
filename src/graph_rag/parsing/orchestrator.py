"""The single dispatch point.

`dispatch()` is the only function that maps a format to a handler, and it is a dict
lookup. Every cross-cutting concern that the POC scattered through its 280-line
`extract_content()` lives here instead, in one place each:

  * the depth and size budget (so archives, email attachments and legacy-office
    conversions are all governed identically -- the POC bounded neither, and did not
    recurse email attachments at all)
  * turning an unclaimed format into a typed skip
  * logging the start and end of a parse with correlation fields
  * stamping `original_path` onto the result

`parse_local()` is the same thing plus "hash the file and store it first", which is
what makes the whole parsing layer runnable from a script with no database, no HTTP
and no worker.
"""

from __future__ import annotations

import logging
from pathlib import Path

from graph_rag.config import settings
from graph_rag.config.logging import JobLogger, log_event
from graph_rag.parsing.detect import detect_format
from graph_rag.parsing.errors import ParseError, UnsupportedFormat
from graph_rag.parsing.formats import FORMATS, BY_KIND, FormatKind
from graph_rag.parsing.handlers import load_handlers
from graph_rag.parsing.models import (
    IngestBudget,
    ParseContext,
    ParsedDocument,
    ParseRequest,
)
from graph_rag.parsing.registry import REGISTRY, NoParserForFormat
from graph_rag.storage import artifacts
from graph_rag.storage.hashing import sha256_of_file


def new_budget() -> IngestBudget:
    return IngestBudget(
        max_depth=settings.INGEST_MAX_DEPTH,
        max_total_bytes=settings.INGEST_MAX_TOTAL_BYTES,
        max_total_files=settings.INGEST_MAX_TOTAL_FILES,
    )


def dispatch(request: ParseRequest, ctx: ParseContext) -> ParsedDocument:
    """Route one document to its handler.

    The budget check happens HERE and nowhere else, which is what makes nesting
    uniform: a handler that recurses calls `ctx.dispatch`, and therefore gets the
    same depth/byte/file accounting as a top-level upload without having to
    implement it.
    """
    log = ctx.log.bind(
        kind=request.kind.value,
        depth=request.depth,
        ancestry=" > ".join(request.ancestry) if request.ancestry else None,
    )

    if ctx.budget is not None:
        ctx.budget.admit(size_bytes=request.byte_size, depth=request.depth)

    spec = BY_KIND.get(request.kind)
    if spec is None or request.kind is FormatKind.UNKNOWN:
        raise UnsupportedFormat(f"{request.label}: unrecognised format")

    try:
        parser = REGISTRY.resolve(request.kind)
    except NoParserForFormat as exc:
        # A declared-but-unimplemented format (phase 2). A skip rather than a crash:
        # the file is fine, we just do not handle it yet.
        raise UnsupportedFormat(
            f"{request.label}: {request.kind.value} is not handled yet "
            f"(phase {spec.phase})"
        ) from exc

    log.info("parse_started", handler=parser.name, filename=request.original_filename)
    try:
        parsed = parser.parse(request, ctx)
    except ParseError:
        raise  # already typed and carrying a JobErrorCode
    except Exception as exc:  # noqa: BLE001 - normalise anything a handler leaks
        log.exception("parse_crashed", handler=parser.name)
        from graph_rag.parsing.errors import ParseFailed

        raise ParseFailed(f"{request.label}: {parser.name} failed: {exc!r}") from exc

    log.info(
        "parse_finished",
        handler=parser.name,
        pages=parsed.page_count,
        images=len(parsed.images),
        docling_status=parsed.docling_status,
    )
    return parsed


def ensure_ready() -> None:
    """Load handlers and assert the format table is fully covered.

    Called from the app lifespan and from every script. Cheap and idempotent.
    """
    load_handlers()
    REGISTRY.validate(FORMATS, phase=1)


def parse_local(
    path: Path,
    *,
    job_id: int = 0,
    log: JobLogger | None = None,
) -> ParsedDocument:
    """Hash, store and parse a file straight off the local filesystem.

    The primary development loop: no database, no HTTP, no worker. Also what
    `scripts/parse_local.py` and `scripts/ingest_local.py` are built on.
    """
    ensure_ready()
    artifacts.ensure_root()

    if not path.is_file():
        raise FileNotFoundError(path)

    size = path.stat().st_size
    if size == 0:
        from graph_rag.parsing.errors import EmptyDocument

        raise EmptyDocument(f"{path.name} is empty")
    if size > settings.MAX_UPLOAD_BYTES:
        from graph_rag.parsing.errors import FileTooLarge

        raise FileTooLarge(
            f"{path.name} is {size} bytes, over MAX_UPLOAD_BYTES="
            f"{settings.MAX_UPLOAD_BYTES}"
        )

    sha256 = sha256_of_file(path)

    head = path.open("rb").read(settings.DETECT_HEAD_BYTES)
    detected = detect_format(head, path.name, path=path)
    log_event(
        logging.INFO,
        "format_detected",
        filename=path.name,
        kind=detected.kind.value,
        detector=detected.detector,
        confidence=detected.confidence,
        disagreement=detected.disagreement,
    )
    if detected.disagreement:
        log_event(
            logging.WARNING,
            "format_disagreement",
            filename=path.name,
            content_says=detected.kind.value,
            extension_said=detected.ext_mime,
            note="trusting the content",
        )

    # Copy into the content-addressed store before parsing, so the parse reads from
    # the same immutable bytes the record will point at.
    temp = artifacts.new_temp_path()
    temp.write_bytes(path.read_bytes())
    original_path = artifacts.commit_original(temp, sha256, path.name)

    request = ParseRequest(
        job_id=job_id,
        sha256=sha256,
        source_path=artifacts.absolute(original_path),
        original_filename=path.name,
        byte_size=size,
        detected=detected,
    )
    ctx = ParseContext(
        log=log or JobLogger(job_id=job_id, sha256=sha256[:12]),
        tmp_dir=artifacts.artifact_root() / "tmp",
        dispatch=None,  # set below so handlers can recurse
        budget=new_budget(),
    )
    ctx.dispatch = lambda child: dispatch(child, ctx)

    parsed = dispatch(request, ctx)
    # The handler does not know where the original was stored; the orchestrator owns
    # that, so it stamps the field rather than threading it through every handler.
    return _with_original_path(parsed, original_path)


def _with_original_path(parsed: ParsedDocument, original_path: str) -> ParsedDocument:
    from dataclasses import replace

    return replace(parsed, original_path=original_path)
