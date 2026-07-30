"""Domain exceptions and their HTTP mapping.

Raw exceptions never reach the client: they are logged server-side and translated to a
safe message. That is a POC convention worth keeping.

`ArtifactMissing -> 410 Gone` rather than 404 is a deliberate distinction. "No such
document" and "the document exists but its file is gone" are genuinely different
states -- the second means the artifact tree and the database have diverged, which is
operationally actionable, and collapsing both into 404 hides it.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from graph_rag.config.logging import log_event


class ApiError(Exception):
    """Base for errors with a defined HTTP mapping."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class DocumentNotFound(ApiError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "document_not_found"


class JobNotFound(ApiError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "job_not_found"


class ArtifactMissing(ApiError):
    """The row exists; the file does not."""

    status_code = status.HTTP_410_GONE
    code = "artifact_missing"


class UploadTooLarge(ApiError):
    # HTTP_413_REQUEST_ENTITY_TOO_LARGE is deprecated in this Starlette version.
    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    code = "payload_too_large"


class EmptyUpload(ApiError):
    status_code = status.HTTP_400_BAD_REQUEST
    code = "empty_file"


class UnsupportedUpload(ApiError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "unsupported_format"


class NotIndexedYet(ApiError):
    status_code = status.HTTP_409_CONFLICT
    code = "not_indexed"


class ChatSessionNotFound(ApiError):
    status_code = status.HTTP_404_NOT_FOUND
    code = "chat_session_not_found"


# --- generation ------------------------------------------------------------
#
# Three distinct statuses rather than one 500, because each tells the caller a
# different thing to do:
#
#   503  the request was fine, a dependency is down or a model is not pulled. Retry,
#        or run the command in the message. A 500 would say "our bug".
#   504  the failure was TIME. We are a gateway to a model server, and hiding that
#        makes it undiagnosable -- the fix is a bigger timeout or a smaller model,
#        and neither is suggested by a generic error.
#   502  the upstream broke on this input. Log the detail, return a short message.


class LlmUnavailableError(ApiError):
    """No Ollama server answered. The DEFAULT state on a fresh checkout, so the message
    carries the install command rather than only the symptom."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "llm_unavailable"


class LlmModelMissingError(ApiError):
    """The server is up; the model tag has not been pulled."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    code = "llm_model_missing"

    def __init__(self, message: str, *, models_present: list[str] | None = None) -> None:
        super().__init__(message)
        self.models_present = models_present or []


class LlmTimeoutError(ApiError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    code = "llm_timeout"


class LlmFailedError(ApiError):
    status_code = status.HTTP_502_BAD_GATEWAY
    code = "llm_error"


def _envelope(code: str, message: str, **detail: object) -> dict:
    """One error shape for every failure, so clients parse one thing."""
    body: dict[str, object] = {"error": {"code": code, "message": message}}
    if detail:
        body["error"]["detail"] = detail  # type: ignore[index]
    return body


def translate_llm_error(exc: Exception) -> ApiError:
    """Map a `chat.types.LlmError` onto its HTTP status.

    Lives here rather than in `chat/` because `chat/` must not import fastapi -- it
    raises its own exceptions and this layer owns the HTTP meaning.
    """
    from graph_rag.chat.types import (
        LlmModelMissing,
        LlmTimeout,
        LlmUnavailable,
    )

    if isinstance(exc, LlmModelMissing):
        return LlmModelMissingError(str(exc), models_present=exc.available)
    if isinstance(exc, LlmUnavailable):
        return LlmUnavailableError(str(exc))
    if isinstance(exc, LlmTimeout):
        return LlmTimeoutError(str(exc))
    return LlmFailedError("the model server returned an unexpected response")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        # 4xx is the client's problem and is logged at INFO; 5xx is ours.
        level = logging.INFO if exc.status_code < 500 else logging.ERROR
        log_event(
            level,
            "api_error",
            code=exc.code,
            status=exc.status_code,
            path=request.url.path,
        )
        detail: dict[str, object] = {}
        if isinstance(exc, LlmModelMissingError) and exc.models_present:
            # The actionable part: it turns "something's wrong" into "you have this,
            # you need that".
            detail["models_present"] = exc.models_present
        return JSONResponse(
            status_code=exc.status_code,
            content=_envelope(exc.code, exc.message, **detail),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Log the detail, return none of it: a traceback in a response body is an
        # information leak.
        log_event(
            logging.ERROR,
            "api_unhandled_exception",
            path=request.url.path,
            error=repr(exc)[:500],
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_envelope("internal_error", "An internal error occurred."),
        )
