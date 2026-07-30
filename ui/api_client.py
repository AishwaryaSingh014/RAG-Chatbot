"""An HTTP client for the Graph_RAG API. Imports nothing from `graph_rag`.

That is the architectural decision this whole directory rests on, and it is not
stylistic. Three reasons, strongest first:

1. **The single-writer rule is a *process* invariant.** `api/main.py` warns loudly when
   `WEB_CONCURRENCY != 1` because the job queue, the Docling converter and the embedding
   model all live in-process. A Streamlit process importing `graph_rag` *is* a second
   worker -- and `worker.jobqueue._job_queue` is a module-global `queue.Queue`, so
   Streamlit would get its own empty queue that no worker ever drains: `enqueue_job`
   would become a no-op with a cheerful log line.
2. **Memory.** `indexing.embeddings.get_model()` is a process-wide singleton holding
   ~440 MB. Retrieval needs `embed_query`, so an in-process UI loads a second full copy --
   and Streamlit re-runs its whole script on every interaction, so every code edit pays
   that load again.
3. **There is no request scope, so there is no `get_db` teardown.** Every transaction rule
   in the project assumes a request or a worker job owns the transaction; a Streamlit
   rerun is neither, and an abandoned `Session` leaks from the same pool the API uses.

The cost is one localhost hop and a hand-written SSE parser. Both are cheap, and the
second is desirable: it gives the wire format an independent reader.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from ui.sse import SseEvent, iter_sse

API_URL = os.getenv("GRAPH_RAG_API_URL", "http://127.0.0.1:8000")
"""Its own environment variable, never DATABASE_URL: this process has no business
knowing where the database is."""


class ApiClientError(Exception):
    """A structured API failure, parsed from the uniform error envelope.

    Every endpoint returns `{"error": {"code": ..., "message": ..., "detail": ...}}`, so
    the UI can branch on `code` -- `llm_unavailable` renders an install hint,
    `chat_session_not_found` clears the stored id -- rather than matching on prose.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str = "unknown",
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.detail = detail or {}


def _raise_for_envelope(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    try:
        error = (response.json() or {}).get("error") or {}
    except ValueError:
        error = {}
    raise ApiClientError(
        error.get("message") or f"HTTP {response.status_code} from {response.url.path}",
        status_code=response.status_code,
        code=error.get("code", "unknown"),
        detail=error.get("detail") or {},
    )


class ApiClient:
    """One method per route. Timeouts are generous on read, tight on connect.

    `read=300` because a CPU-hosted 8B model genuinely takes minutes for a long answer,
    while `connect=5` keeps "the API is not running" instant rather than a 5-minute hang.
    """

    def __init__(self, base_url: str | None = None) -> None:
        self._client = httpx.Client(
            base_url=(base_url or API_URL).rstrip("/"),
            timeout=httpx.Timeout(30.0, connect=5.0, read=300.0),
        )

    # --- system -------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        response = self._client.get("/health")
        _raise_for_envelope(response)
        return response.json()

    def stats(self) -> dict[str, Any]:
        response = self._client.get("/api/stats")
        _raise_for_envelope(response)
        return response.json()

    # --- documents ----------------------------------------------------------

    def list_documents(self, limit: int = 100) -> list[dict[str, Any]]:
        response = self._client.get("/api/documents", params={"limit": limit})
        _raise_for_envelope(response)
        return response.json()

    def upload(self, filename: str, data: bytes, content_type: str | None) -> dict[str, Any]:
        response = self._client.post(
            "/api/documents",
            files={"file": (filename, data, content_type or "application/octet-stream")},
        )
        _raise_for_envelope(response)
        return response.json()

    def get_job(self, job_id: int) -> dict[str, Any]:
        response = self._client.get(f"/api/jobs/{job_id}")
        _raise_for_envelope(response)
        return response.json()

    # --- chat ---------------------------------------------------------------

    def list_sessions(self, limit: int = 50) -> dict[str, Any]:
        response = self._client.get("/api/chat/sessions", params={"limit": limit})
        _raise_for_envelope(response)
        return response.json()

    def get_session(self, session_id: int) -> dict[str, Any]:
        response = self._client.get(f"/api/chat/sessions/{session_id}")
        _raise_for_envelope(response)
        return response.json()

    def delete_session(self, session_id: int) -> None:
        response = self._client.delete(f"/api/chat/sessions/{session_id}")
        _raise_for_envelope(response)

    def ask(
        self,
        question: str,
        *,
        session_id: int | None = None,
        document_id: int | None = None,
    ) -> dict[str, Any]:
        response = self._client.post(
            "/api/chat",
            json={
                "question": question,
                "session_id": session_id,
                "document_id": document_id,
            },
        )
        _raise_for_envelope(response)
        return response.json()

    @contextmanager
    def stream(
        self,
        question: str,
        *,
        session_id: int | None = None,
        document_id: int | None = None,
    ) -> Iterator[Iterator[SseEvent]]:
        """Yield parsed SSE events as they arrive.

        `client.stream(...)`, never `client.post(...)`, which would read the whole body
        before returning and defeat the point entirely.

        An error BEFORE the stream starts (no Ollama, unknown session) arrives as a normal
        status code and is raised here; an error after it started arrives as an `error`
        event for the caller to render.
        """
        payload = {
            "question": question,
            "session_id": session_id,
            "document_id": document_id,
        }
        with self._client.stream("POST", "/api/chat/stream", json=payload) as response:
            if response.status_code >= 400:
                response.read()
                _raise_for_envelope(response)
            yield iter_sse(response.iter_lines())

    def close(self) -> None:
        self._client.close()
