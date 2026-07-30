"""Logging setup and the structured-event helper.

Two rules this module exists to enforce:

1. No bare `print()` anywhere in the package. The POC's `pipeline/` had ~40 print
   calls with no job id attached, so a failure in production was untraceable back
   to the document that caused it. `tests/test_no_print_in_package.py` walks the
   AST to keep it that way.
2. Every log line emitted while a job is running carries that job's correlation
   fields. `JobLogger` binds them once so no call site can forget.
"""

from __future__ import annotations

import logging
from typing import Any

from graph_rag.config import settings

LOGGER_NAME = "graph_rag"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"

logger = logging.getLogger(LOGGER_NAME)


def configure_logging() -> logging.Logger:
    """Attach a stream handler exactly once. Idempotent, so importing twice or
    calling from both the app lifespan and a script is harmless.
    """
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        # Do not propagate to the root logger: uvicorn configures root, and
        # propagating would duplicate every line.
        logger.propagate = False
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    # docling logs "detected formats: [...]" at INFO for every single document
    # (docling/datamodel/document.py:552). Useful once, noise forever.
    logging.getLogger("docling").setLevel(logging.WARNING)
    logging.getLogger("docling_core").setLevel(logging.WARNING)
    return logger


def _render(event: str, fields: dict[str, Any]) -> str:
    detail = " ".join(f"{key}={value!r}" for key, value in fields.items())
    return f"{event} {detail}".rstrip()


def log_event(level: int, event: str, **fields: Any) -> None:
    """Structured-ish logging: `event key=value key=value`.

    `event` is a snake_case verb phrase, kept stable so it is greppable:
    upload_received, format_detected, docling_convert_finished, chunks_indexed,
    job_finished, orphans_reconciled, search_performed.

    Never pass secrets or raw document content in `fields`.
    """
    logger.log(level, _render(event, fields))


class JobLogger:
    """A `log_event` pre-bound with a job's correlation fields.

    Handlers receive one of these on their `ParseContext`, so a line logged deep
    inside a nested archive member still says which job and which document it
    belongs to. That is the correlation the POC's bare prints lacked.
    """

    __slots__ = ("_bound",)

    def __init__(self, **bound: Any) -> None:
        self._bound = bound

    def bind(self, **extra: Any) -> JobLogger:
        """Return a new JobLogger with additional fields. Used when recursing into
        a nested document so the child's lines carry its ancestry.
        """
        return JobLogger(**{**self._bound, **extra})

    def event(self, level: int, event: str, **fields: Any) -> None:
        log_event(level, event, **{**self._bound, **fields})

    def debug(self, event: str, **fields: Any) -> None:
        self.event(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self.event(logging.INFO, event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self.event(logging.WARNING, event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.event(logging.ERROR, event, **fields)

    def exception(self, event: str, **fields: Any) -> None:
        """Log at ERROR with the active traceback attached."""
        logger.exception(_render(event, {**self._bound, **fields}))
