"""The contract between parsing and everything downstream.

`ParsedDocument` is the only type that crosses from `parsing/` into `indexing/` and
`worker/`. Keeping it that narrow is what lets the chunking tests run against a
hand-written fixture without importing docling or loading a model.

Everything here is a frozen dataclass with no vendor types: no `InputFormat`, no
`ConversionStatus`, no `DoclingDocument`. The POC's equivalent was an untyped
11-key dict, and its *input* contract was raw Microsoft Graph JSON -- so its archive
handlers had to forge that shape, producing entries like
`{"file": True, "mock_local_bytes": b"..."}` where a truthy `download_url` doubled
as a flag. Nothing here is coupled to where a document came from.

Invariants a handler must honour (each fixes a specific POC defect):

1. `content.md` is UTF-8 with `\\n` endings, exactly `doc.export_to_markdown()`.
   Tables appear **inline** as GFM pipe tables.
2. `docling.json` is `doc.export_to_dict()` with images *referenced*, never embedded.
   `prov` is never pruned -- it is the only page-number source.
3. **No per-table artifact files.** Tables exist once inline in `content.md` and once
   structurally in `docling.json["tables"]`. The POC wrote `_table_N.md` files *as
   well*, so every table was embedded twice; for `.xlsx` the main markdown and
   `_table_1.md` were byte-identical.
4. Every path is POSIX and relative to `ARTIFACT_ROOT`. No `..`, no leading `/`.
5. Any truncation sets `is_truncated=True` **and** `truncation_note`. Silently
   dropping rows -- the POC's `df.head(500)` and `LIMIT 100 per table` -- is a
   contract violation.
6. Handlers raise `ParseSkipped`/`ParseFailed`. They never return a status string and
   never touch the database.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from graph_rag.config.logging import JobLogger
from graph_rag.parsing.detect import DetectedFormat
from graph_rag.parsing.formats import FormatKind


@dataclass(frozen=True, slots=True)
class ParsedImage:
    """A picture Docling extracted, already written to disk."""

    ordinal: int
    """0-based, in document reading order. Also the filename stem, which is why the
    HTTP route can take an integer and never a user-supplied path fragment."""
    rel_path: str
    page_no: int | None
    kind: str = "picture"


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """What a handler returns. Written to disk already; nothing here is lazy."""

    sha256: str
    original_filename: str
    byte_size: int
    mime_type: str | None
    doc_format: str
    """A `FormatKind` value, e.g. "pdf". Persisted to `documents.doc_format`."""

    page_count: int | None
    """None for pageless formats (xlsx, csv, md, txt) and for transcripts."""

    artifact_dir: str
    content_md_path: str
    docling_json_path: str
    original_path: str

    images: tuple[ParsedImage, ...] = ()

    is_truncated: bool = False
    truncation_note: str | None = None

    handler: str = ""
    handler_version: int = 1
    engine_fingerprint: str = ""
    docling_status: str | None = None
    """docling's `ConversionStatus` verbatim; "partial_success" is meaningful."""
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Invariant 5, enforced rather than documented: a truncated document without a
        # note is unauditable, which is exactly the POC's failure mode.
        if self.is_truncated and not self.truncation_note:
            raise ValueError(
                "is_truncated=True requires truncation_note; silent truncation is a "
                "contract violation"
            )
        for label, value in (
            ("artifact_dir", self.artifact_dir),
            ("content_md_path", self.content_md_path),
            ("docling_json_path", self.docling_json_path),
            ("original_path", self.original_path),
        ):
            if value.startswith("/") or ".." in value.split("/"):
                raise ValueError(
                    f"{label} must be relative to ARTIFACT_ROOT with no '..': {value!r}"
                )


@dataclass(frozen=True, slots=True)
class ParseRequest:
    """One unit of parsing work.

    Fully serialisable and free of collaborators, so it can be logged, and so a
    nested document (an archive member, an email attachment) is described by exactly
    the same type as a top-level upload.
    """

    job_id: int
    sha256: str
    source_path: Path
    """Absolute path to the stored original. Handlers read from here."""
    original_filename: str
    byte_size: int
    detected: DetectedFormat

    ancestry: tuple[str, ...] = ()
    """Display-only names of the enclosing documents, e.g. ("My_files.zip",
    "reports/q1.pdf"). Never used as a filesystem path."""
    depth: int = 0

    @property
    def kind(self) -> FormatKind:
        return self.detected.kind

    @property
    def label(self) -> str:
        """A human-readable identifier for logs."""
        if not self.ancestry:
            return self.original_filename
        return " > ".join((*self.ancestry, self.original_filename))


@dataclass(slots=True)
class ParseContext:
    """Collaborators a handler needs. Never serialised, never persisted.

    `dispatch` is the recursion seam: a handler that finds nested documents (an
    archive's members, an email's attachments) calls this rather than importing the
    orchestrator, which would be a cycle. Depth and budget are checked inside
    `dispatch` -- in exactly one place -- so archives, email and legacy-office
    recursion are governed identically. The POC recursed archives with no depth limit
    and did not recurse email attachments at all, so an attached PDF was written to
    disk and never parsed.
    """

    log: JobLogger
    tmp_dir: Path
    dispatch: Callable[[ParseRequest], ParsedDocument] | None = None
    budget: IngestBudget | None = None


@dataclass(slots=True)
class IngestBudget:
    """Depth, byte and file-count limits for one top-level upload. Phase 2.

    Lives on the context rather than the request so it is shared across every nested
    document in a job, and so it cannot be serialised and lose its running totals.
    """

    max_depth: int
    max_total_bytes: int
    max_total_files: int
    total_bytes: int = 0
    total_files: int = 0
    _lock: object = field(default=None, repr=False, compare=False)

    def admit(self, *, size_bytes: int, depth: int) -> None:
        """Raise `BudgetExceeded` if this document would breach a limit."""
        from graph_rag.parsing.errors import BudgetExceeded

        if depth > self.max_depth:
            raise BudgetExceeded(
                f"nesting depth {depth} exceeds max_depth={self.max_depth}"
            )
        if self.total_files + 1 > self.max_total_files:
            raise BudgetExceeded(
                f"file count would exceed max_total_files={self.max_total_files}"
            )
        if self.total_bytes + size_bytes > self.max_total_bytes:
            raise BudgetExceeded(
                f"total bytes would exceed max_total_bytes={self.max_total_bytes}"
            )
        self.total_files += 1
        self.total_bytes += size_bytes
