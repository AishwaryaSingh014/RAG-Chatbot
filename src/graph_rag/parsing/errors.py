"""Parsing exceptions, each carrying a `JobErrorCode`.

The contract between the parsing layer and the worker is: **return a value or raise
one of these.** A handler never returns a status string and never touches the
database. That is the mechanism -- not a convention -- that keeps `JobStatus` the
single status vocabulary, because there is no code path through which a
pipeline-shaped status could be invented.

`ParseSkipped` versus `ParseFailed` is the distinction the POC lost entirely: it
had six skip reasons in its pipeline dicts and collapsed all of them into
`status="failed"` with the reason in prose.
"""

from __future__ import annotations

from graph_rag.db.enums import JobErrorCode


class ParseError(Exception):
    """Base class. Carries the code the worker will persist."""

    code: JobErrorCode = JobErrorCode.INTERNAL_ERROR

    def __init__(self, message: str, *, code: JobErrorCode | None = None) -> None:
        if code is not None:
            self.code = code
        super().__init__(message)


class ParseSkipped(ParseError):
    """A deliberate no-op, not an error. Becomes `JobStatus.SKIPPED`.

    Raise this when the correct outcome is "we are not going to index this, and that
    is fine": an unsupported format, an oversized file, content we have already
    indexed, or a document that parsed cleanly but contains no indexable text.
    """

    code = JobErrorCode.UNSUPPORTED_FORMAT


class ParseFailed(ParseError):
    """Something went wrong. Becomes `JobStatus.FAILED`, after retries if retryable."""

    code = JobErrorCode.PARSE_ERROR


# --- skip reasons -----------------------------------------------------------


class UnsupportedFormat(ParseSkipped):
    code = JobErrorCode.UNSUPPORTED_FORMAT


class FileTooLarge(ParseSkipped):
    code = JobErrorCode.FILE_TOO_LARGE


class DuplicateContent(ParseSkipped):
    code = JobErrorCode.DUPLICATE_CONTENT


class EmptyDocument(ParseSkipped):
    """Parsed successfully and yielded no indexable text.

    Deliberately a skip rather than a success. The POC reported `done` with zero
    chunks, which is indistinguishable from a working document that nobody can find.
    """

    code = JobErrorCode.EMPTY_DOCUMENT


# --- failures ---------------------------------------------------------------


class ConversionFailed(ParseFailed):
    """Docling returned `ConversionStatus.FAILURE`."""

    code = JobErrorCode.PARSE_ERROR


class ConversionTimeout(ParseFailed):
    """The conversion exceeded `DOCLING_HARD_TIMEOUT_S`.

    Classified `TIMEOUT`, which IS in `RETRYABLE_ERROR_CODES` -- see the reasoning
    on that constant. A timeout can be transient machine load as easily as a
    pathological document, and the retry budget is bounded.
    """

    code = JobErrorCode.TIMEOUT


class LegacyConverterUnavailable(ParseSkipped):
    """`soffice` is not installed, so legacy Office formats cannot be converted.

    A skip and not a failure: LibreOffice is an optional ~400 MB dependency, and its
    absence is a deployment choice rather than a fault in the document.
    """

    code = JobErrorCode.UNSUPPORTED_FORMAT


class LegacyConversionFailed(ParseFailed):
    code = JobErrorCode.PARSE_ERROR


class StorageFailed(ParseFailed):
    """Could not write an artifact. Retryable -- usually a full or unmounted disk."""

    code = JobErrorCode.STORAGE_ERROR


class BudgetExceeded(ParseFailed):
    """A nested document breached the depth, byte or file-count budget.

    Phase 2. Not retryable: the budget is deterministic over the same input.
    """

    code = JobErrorCode.PARSE_ERROR
