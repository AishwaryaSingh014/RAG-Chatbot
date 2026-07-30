"""The Ollama HTTP client. The only module under `src/` that imports httpx.

That is invariant 9, and it is enforced by an AST test rather than left to discipline,
because two things depend on it: this package stays testable with no Ollama installed
(everything else is pure or database-only), and swapping in llama.cpp or vLLM later is a
one-file change. This module never takes a `Session` and never imports `graph_rag.db`.

`/api/chat`, not `/api/generate`
--------------------------------
`/api/chat` takes `messages: [{role, content}]` and applies **the model's own chat
template server-side**. Llama 3, Qwen 2.5 and Mistral all use different special tokens,
and hand-rolling the wrong one through `/api/generate` degrades instruction-following
silently -- which for us means the citation and abstention rules quietly stop being
obeyed. `/api/generate` also offers a `context` field that invites server-side
conversation state; we refuse it deliberately, because Postgres is the conversation's
source of truth and a restarted or model-evicted Ollama must not be able to alter
history.

Wire format
-----------
Streaming responses are **newline-delimited JSON**, not SSE: one object per line, no
`data:` prefix, no blank-line framing. Translating to SSE is `api/routers/chat.py`'s job,
because that is the layer that owns HTTP framing.

Two non-obvious cases this handles:

* An error can arrive as a JSON object with an `"error"` key **mid-stream, on an HTTP
  200**, long after the headers are gone. It must raise rather than become answer text.
* A malformed line is logged and skipped rather than killing the turn.

Not the `ollama` Python package: it is a thin wrapper over these same endpoints that
abstracts away exactly the two options this design has to be explicit about (`num_ctx`
and `keep_alive`), and httpx is already a dependency.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Any, Final

import httpx

from graph_rag.chat.types import (
    Completion,
    CompletionStats,
    LlmFailed,
    LlmMessage,
    LlmModelMissing,
    LlmTimeout,
    LlmUnavailable,
    StreamChunk,
)
from graph_rag.config import settings
from graph_rag.config.logging import log_event

_client: httpx.Client | None = None
_client_lock = threading.Lock()
_context_length_cache: dict[str, int | None] = {}

_NS_PER_MS: Final[int] = 1_000_000

INSTALL_HINT: Final[str] = (
    "install Ollama from https://ollama.com, run `ollama serve`, then "
    f"`ollama pull {settings.CHAT_MODEL}`"
)


def _timeout(read: float) -> httpx.Timeout:
    """httpx timeouts are granular, and `read` is PER-READ -- a stall detector, not a
    total budget. The total wall-clock budget is enforced by the streaming loop itself,
    because httpx cannot express it.
    """
    return httpx.Timeout(
        connect=settings.OLLAMA_CONNECT_TIMEOUT_S,
        read=read,
        write=read,
        pool=settings.OLLAMA_CONNECT_TIMEOUT_S,
    )


def get_client() -> httpx.Client:
    """The process-wide client. Same lazy double-checked-lock singleton as
    `docling_engine.get_converter()` and `embeddings.get_model()`."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(
                    base_url=settings.OLLAMA_URL.rstrip("/"),
                    timeout=_timeout(settings.OLLAMA_REQUEST_TIMEOUT_S),
                )
    return _client


def reset_for_tests(transport: Any | None = None) -> None:
    """Replace the client, optionally with an `httpx.MockTransport`.

    This is what makes the wire protocol, the option payload, the error mapping and the
    NDJSON translation all tier-1 testable with no server anywhere.
    """
    global _client
    with _client_lock:
        if _client is not None:
            _client.close()
        _client = (
            None
            if transport is None
            else httpx.Client(
                base_url=settings.OLLAMA_URL.rstrip("/"),
                timeout=_timeout(settings.OLLAMA_REQUEST_TIMEOUT_S),
                transport=transport,
            )
        )
    _context_length_cache.clear()


def _payload(
    messages: Sequence[LlmMessage],
    *,
    stream: bool,
    model: str | None,
    num_predict: int | None,
    num_ctx: int | None,
    temperature: float | None,
    keep_alive: str | None,
) -> dict[str, Any]:
    """The request body. `num_ctx` and `keep_alive` are ALWAYS set explicitly.

    `num_ctx` because Ollama's default is 4096 (2048 on older builds) regardless of the
    model's trained window, and an over-long prompt is silently truncated rather than
    refused. Sending it per-request means our behaviour never depends on how someone
    happened to start `ollama serve`.

    `keep_alive` because a model unloads after 5 minutes idle by default, and the next
    question then pays a full reload.
    """
    return {
        "model": settings.CHAT_MODEL if model is None else model,
        "messages": [message.as_wire() for message in messages],
        "stream": stream,
        "keep_alive": settings.CHAT_KEEP_ALIVE if keep_alive is None else keep_alive,
        "options": {
            "num_ctx": settings.CHAT_NUM_CTX if num_ctx is None else num_ctx,
            "num_predict": settings.CHAT_MAX_TOKENS if num_predict is None else num_predict,
            "temperature": (
                settings.CHAT_TEMPERATURE if temperature is None else temperature
            ),
        },
    }


def _stats(frame: dict[str, Any], model: str) -> CompletionStats:
    def milliseconds(key: str) -> int | None:
        value = frame.get(key)
        return None if value is None else int(value) // _NS_PER_MS

    return CompletionStats(
        model=frame.get("model") or model,
        prompt_tokens=frame.get("prompt_eval_count"),
        completion_tokens=frame.get("eval_count"),
        done_reason=frame.get("done_reason"),
        total_duration_ms=milliseconds("total_duration"),
        load_duration_ms=milliseconds("load_duration"),
    )


def _raise_for_error_body(body: Any, *, model: str, status: int | None = None) -> None:
    """Map an Ollama error into our exception hierarchy.

    Detection is on the STATUS CODE first and the message string only as corroboration:
    the exact wording of "model not found" has changed across releases, so relying on it
    alone would be brittle.
    """
    message = ""
    if isinstance(body, dict):
        message = str(body.get("error") or "")
    elif isinstance(body, str):
        message = body

    lowered = message.casefold()
    model_missing = status == 404 or "not found" in lowered or "try pulling" in lowered

    if model_missing:
        available = _safe_list_models()
        log_event(logging.WARNING, "ollama_model_missing", model=model, present=available)
        raise LlmModelMissing(
            f"model {model!r} is not available on the Ollama server. "
            f"Run: ollama pull {model}",
            model=model,
            available=available,
        )

    raise LlmFailed(message or f"Ollama returned an unexpected response (status {status})")


def _safe_list_models() -> list[str]:
    """Installed tags, or `[]`. Never raises -- it exists to make an error actionable,
    so it must not be able to replace one error with another."""
    try:
        return list_models()
    except Exception:  # noqa: BLE001
        return []


def _unavailable(exc: Exception) -> LlmUnavailable:
    """The message a first-time user sees, because an absent Ollama is the DEFAULT state
    on a fresh checkout. It has to name the fix, not just the symptom."""
    error = LlmUnavailable(f"no Ollama server at {settings.OLLAMA_URL} — {INSTALL_HINT}")
    error.hint = INSTALL_HINT
    log_event(
        logging.WARNING,
        "ollama_unreachable",
        url=settings.OLLAMA_URL,
        error=type(exc).__name__,
    )
    return error


def complete(
    messages: Sequence[LlmMessage],
    *,
    model: str | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    temperature: float | None = None,
    keep_alive: str | None = None,
    timeout_s: float | None = None,
) -> Completion:
    """One non-streaming generation. Satisfies the `Generate` protocol."""
    resolved_model = settings.CHAT_MODEL if model is None else model
    body = _payload(
        messages,
        stream=False,
        model=model,
        num_predict=num_predict,
        num_ctx=num_ctx,
        temperature=temperature,
        keep_alive=keep_alive,
    )
    read = settings.OLLAMA_REQUEST_TIMEOUT_S if timeout_s is None else timeout_s

    try:
        response = get_client().post("/api/chat", json=body, timeout=_timeout(read))
    except httpx.TimeoutException as exc:
        raise LlmTimeout(f"Ollama did not respond within {read:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc

    if response.status_code >= 400:
        try:
            parsed: Any = response.json()
        except ValueError:
            parsed = response.text
        _raise_for_error_body(parsed, model=resolved_model, status=response.status_code)

    try:
        frame = response.json()
    except ValueError as exc:
        raise LlmFailed("Ollama returned a body that is not JSON") from exc

    if "error" in frame:
        _raise_for_error_body(frame, model=resolved_model)

    content = (frame.get("message") or {}).get("content", "")
    return Completion(content=content, stats=_stats(frame, resolved_model))


def stream(
    messages: Sequence[LlmMessage],
    *,
    model: str | None = None,
    num_predict: int | None = None,
    num_ctx: int | None = None,
    temperature: float | None = None,
    keep_alive: str | None = None,
    timeout_s: float | None = None,
    total_timeout_s: float | None = None,
) -> Iterator[StreamChunk]:
    """Stream a generation, yielding one `StreamChunk` per NDJSON frame.

    The `try/finally` around the stream context is what makes a client disconnect
    actually **abort the generation** rather than leaving the CPU pinned for a user who
    has closed the tab: closing the HTTP stream drops the connection Ollama is writing
    to. Without it, an abandoned request keeps every core busy to the token limit.

    On exceeding the total wall-clock budget the partial answer is KEPT and marked, not
    thrown away -- a truncated answer is more use than an error.
    """
    resolved_model = settings.CHAT_MODEL if model is None else model
    body = _payload(
        messages,
        stream=True,
        model=model,
        num_predict=num_predict,
        num_ctx=num_ctx,
        temperature=temperature,
        keep_alive=keep_alive,
    )
    read = settings.OLLAMA_STREAM_READ_TIMEOUT_S if timeout_s is None else timeout_s
    budget = settings.OLLAMA_TOTAL_TIMEOUT_S if total_timeout_s is None else total_timeout_s
    started = time.monotonic()

    try:
        with get_client().stream(
            "POST", "/api/chat", json=body, timeout=_timeout(read)
        ) as response:
            if response.status_code >= 400:
                response.read()
                try:
                    parsed: Any = json.loads(response.text)
                except ValueError:
                    parsed = response.text
                _raise_for_error_body(
                    parsed, model=resolved_model, status=response.status_code
                )

            for line in response.iter_lines():
                if not line.strip():
                    # Ollama does not normally emit blank lines, but a proxy or a
                    # keepalive can. Skipping beats ending the turn.
                    continue

                try:
                    frame = json.loads(line)
                except ValueError:
                    log_event(
                        logging.WARNING,
                        "ollama_stream_line_undecodable",
                        preview=line[:120],
                    )
                    continue

                if isinstance(frame, dict) and "error" in frame:
                    # HTTP 200, headers long gone, error arriving mid-body. This must
                    # raise: silently appending it would put "model not found" into the
                    # answer text as though the model had said it.
                    _raise_for_error_body(frame, model=resolved_model)

                delta = (frame.get("message") or {}).get("content", "")
                if delta:
                    yield StreamChunk(text=delta)

                if frame.get("done"):
                    yield StreamChunk(
                        done=True, stats=_stats(frame, resolved_model)
                    )
                    return

                if time.monotonic() - started > budget:
                    log_event(
                        logging.WARNING,
                        "chat_stream_total_timeout",
                        budget_s=budget,
                        model=resolved_model,
                    )
                    yield StreamChunk(
                        done=True,
                        stats=CompletionStats(
                            model=resolved_model, done_reason="client_timeout"
                        ),
                    )
                    return

    except httpx.TimeoutException as exc:
        raise LlmTimeout(
            f"Ollama produced no output for {read:.0f}s. A cold model load on CPU can "
            "take that long -- raise OLLAMA_STREAM_READ_TIMEOUT_S if it is a slow model."
        ) from exc
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc


# --- introspection ----------------------------------------------------------


def list_models(timeout_s: float | None = None) -> list[str]:
    """Installed model tags, from `/api/tags`."""
    read = settings.OLLAMA_HEALTH_TIMEOUT_S if timeout_s is None else timeout_s
    response = get_client().get("/api/tags", timeout=_timeout(read))
    response.raise_for_status()
    return sorted(
        entry.get("name", "") for entry in (response.json().get("models") or [])
    )


def model_context_length(model: str, timeout_s: float | None = None) -> int | None:
    """The model's own trained context length, from `/api/show`. Memoised per tag.

    Used only to warn: asking for `num_ctx=32768` on a 4096-context model is the
    mirror image of the silent truncation this design guards against, and it should be
    visible rather than mysterious.
    """
    if model in _context_length_cache:
        return _context_length_cache[model]

    read = settings.OLLAMA_HEALTH_TIMEOUT_S if timeout_s is None else timeout_s
    try:
        response = get_client().post(
            "/api/show", json={"model": model}, timeout=_timeout(read)
        )
        response.raise_for_status()
        info = response.json().get("model_info") or {}
        # The key is architecture-prefixed, e.g. "llama.context_length".
        length = next(
            (
                int(value)
                for key, value in info.items()
                if key.endswith(".context_length") and isinstance(value, (int, float))
            ),
            None,
        )
    except Exception:  # noqa: BLE001 - advisory only
        length = None

    _context_length_cache[model] = length
    return length


def health(timeout_s: float | None = None) -> dict[str, Any]:
    """Generation facts for `/health`. Reports; never raises.

    Cheap whether Ollama is absent (a refused connection is instant) or present (two
    local GETs plus a memoised `/api/show`).

    **`/health` must not go red because an optional generation backend is missing.**
    Ingestion, search and every existing route work with no Ollama at all, so this
    returns a report and `POST /api/chat` returns 503 -- two different questions.
    Conflating them would make the liveness probe useless.
    """
    read = settings.OLLAMA_HEALTH_TIMEOUT_S if timeout_s is None else timeout_s
    report: dict[str, Any] = {
        "configured_url": settings.OLLAMA_URL,
        "reachable": False,
        "version": None,
        "model": settings.CHAT_MODEL,
        "model_available": None,
        "models_present": [],
        "num_ctx": settings.CHAT_NUM_CTX,
        "model_context_length": None,
        "num_ctx_exceeds_model": None,
        "keep_alive": settings.CHAT_KEEP_ALIVE,
        "error": None,
        "hint": None,
    }

    try:
        response = get_client().get("/api/version", timeout=_timeout(read))
        response.raise_for_status()
        report["reachable"] = True
        report["version"] = response.json().get("version")
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        report["hint"] = INSTALL_HINT
        return report

    try:
        present = list_models(timeout_s=read)
        report["models_present"] = present
        # Ollama reports "llama3.2:3b"; a configured tag without an explicit ":tag"
        # means ":latest", so compare on both forms.
        wanted = settings.CHAT_MODEL
        candidates = {wanted, f"{wanted}:latest"} if ":" not in wanted else {wanted}
        report["model_available"] = any(name in candidates for name in present)
        if not report["model_available"]:
            report["hint"] = f"ollama pull {wanted}"
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        return report

    if report["model_available"]:
        length = model_context_length(settings.CHAT_MODEL, timeout_s=read)
        report["model_context_length"] = length
        if length is not None:
            report["num_ctx_exceeds_model"] = settings.CHAT_NUM_CTX > length
            if report["num_ctx_exceeds_model"]:
                report["hint"] = (
                    f"CHAT_NUM_CTX={settings.CHAT_NUM_CTX} exceeds the model's trained "
                    f"context length of {length}; lower it"
                )

    return report


def warm() -> None:
    """Load the model into memory so the first question does not pay for it.

    Called in a background thread at startup when `CHAT_WARM_ON_START` is set -- which
    defaults to FALSE, because an absent Ollama is the normal state on a fresh checkout
    and boot must not log an error every time. Never raises.
    """
    try:
        complete(
            [LlmMessage(role="user", content="hi")],
            num_predict=1,
            timeout_s=settings.OLLAMA_REQUEST_TIMEOUT_S,
        )
        log_event(logging.INFO, "ollama_warm", model=settings.CHAT_MODEL)
    except Exception as exc:  # noqa: BLE001 - warming is best-effort
        log_event(
            logging.WARNING,
            "ollama_warm_failed",
            model=settings.CHAT_MODEL,
            error=f"{type(exc).__name__}: {str(exc)[:160]}",
        )
