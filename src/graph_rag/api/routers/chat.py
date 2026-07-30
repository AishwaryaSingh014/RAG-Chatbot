"""Chat routes: ask a question, stream an answer, manage sessions.

Two things in here are worth reading before editing.

**The user turn is committed before generation starts.** Same reasoning as invariant 4's
"commit the row, then enqueue": a crash, timeout or disconnect mid-generation then leaves
the question recorded rather than silently lost. The assistant turn is written afterwards.

**The streaming transaction.** A `StreamingResponse`'s body generator runs *after* the
route handler returns, and FastAPI's teardown of `Depends(get_db)` relative to that is
version-sensitive -- relying on the request session still being open inside the generator
is exactly the kind of latent bug this codebase writes tests about. So:

  * retrieval, prompt building, an advisory `health()` preflight and persisting the user
    turn all happen in the handler body, on the request session. An unreachable server, a
    missing model or a bad session id therefore produce a proper 503/404 with a JSON body,
    before any bytes are committed to the wire.
  * the generator opens its OWN short-lived `SessionLocal()` at the end, purely to write
    the assistant message, and commits there.

That generator lives in this file rather than in `chat/service.py` deliberately.
`_MAY_COMMIT` in the invariant test is about *ownership of a transaction boundary*, and
the streaming response's boundary is genuinely owned by the endpoint. Whitelisting
`chat/service.py` would widen the invariant for one function; this keeps it as narrow as
it already was.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from graph_rag.api.errors import (
    ChatSessionNotFound,
    DocumentNotFound,
    translate_llm_error,
)
from graph_rag.api.schemas.chat import (
    ChatMessageOut,
    ChatRequest,
    ChatResponse,
    ChatSessionDetail,
    ChatSessionOut,
    ChatSessionPage,
    CitationOut,
    SourceOut,
    UsageOut,
)
from graph_rag.chat import citations as citations_module
from graph_rag.chat import ollama_client, service
from graph_rag.chat.types import (
    Answer,
    Generate,
    GenerateStream,
    LlmError,
    Prepared,
)
from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.base import SessionLocal, get_db
from graph_rag.db.enums import ChatRole
from graph_rag.db.models import ChatMessage, ChatSession
from graph_rag.db.repository import (
    append_chat_message,
    create_chat_session,
    delete_chat_session,
    get_chat_session,
    get_chat_session_with_messages,
    get_document,
    list_chat_sessions,
    load_recent_messages,
)

router = APIRouter(prefix=f"{settings.API_PREFIX}/chat", tags=["chat"])

# SSE framing. `X-Accel-Buffering: no` matters: nginx buffers text/event-stream by
# default, and without it the whole "stream" arrives at once at the end.
_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


# --- injected generation seam ------------------------------------------------


def get_generator() -> Generate:
    """The blocking generator. Overridden in tests via `app.dependency_overrides`.

    Dependency injection rather than monkeypatching a module global, so a test can both
    supply a stub and assert it was never called -- which is how the abstention path is
    verified without Ollama.
    """
    return ollama_client.complete


def get_stream_generator() -> GenerateStream:
    return ollama_client.stream


# --- helpers -----------------------------------------------------------------


def _resolve_session(
    db: Session, payload: ChatRequest
) -> tuple[ChatSession, list[service.Turn]]:
    """Find or create the session, and load its history as plain data."""
    if payload.session_id is None:
        session = create_chat_session(db, document_id=payload.document_id)
        return session, []

    session = get_chat_session(db, payload.session_id)
    if session is None:
        raise ChatSessionNotFound(f"no chat session with id {payload.session_id}")

    rows = load_recent_messages(
        db, session.id, limit=max(settings.CHAT_HISTORY_MESSAGES * 2, 2)
    )
    return session, service.turns_from_messages(rows)


def _prepare_turn(
    db: Session, payload: ChatRequest
) -> tuple[ChatSession, Prepared, ChatMessage]:
    """Validate, retrieve, build the prompt, and commit the user turn.

    Everything that can fail cleanly happens here, in the handler body, so the streaming
    endpoint can still return a JSON error with a real status code.
    """
    if payload.document_id is not None and get_document(db, payload.document_id) is None:
        raise DocumentNotFound(f"no document with id {payload.document_id}")

    session, history = _resolve_session(db, payload)

    prepared = service.prepare(
        db,
        payload.question,
        history,
        document_id=payload.document_id or session.document_id,
        context_chunks=payload.context_chunks,
    )

    user_message = append_chat_message(
        db, session, role=ChatRole.USER, content=payload.question
    )
    # Commit BEFORE generating. See the module docstring.
    db.commit()
    db.refresh(session)
    db.refresh(user_message)

    log_event(
        logging.INFO,
        "chat_turn_started",
        session_id=session.id,
        turn=user_message.turn_index,
        abstained=prepared.abstained,
        sources=len(prepared.sources),
        document_id=payload.document_id or session.document_id,
    )
    return session, prepared, user_message


def _source_models(prepared: Prepared, answer: Answer) -> list[SourceOut]:
    snapshots = citations_module.source_snapshots(prepared.sources, answer.citations)
    return [SourceOut.model_validate(snapshot) for snapshot in snapshots]


def _usage(prepared: Prepared, answer: Answer) -> UsageOut:
    stats = answer.stats
    return UsageOut(
        model=None if stats is None else stats.model,
        prompt_tokens=None if stats is None else stats.prompt_tokens,
        completion_tokens=None if stats is None else stats.completion_tokens,
        estimated_prompt_tokens=prepared.estimated_prompt_tokens or None,
        num_ctx=None if prepared.abstained else settings.CHAT_NUM_CTX,
        duration_ms=answer.duration_ms,
    )


def _persist_answer(
    db: Session, session_id: int, prepared: Prepared, answer: Answer
) -> ChatMessage:
    """Write the assistant turn. The CALLER commits."""
    session = get_chat_session(db, session_id)
    if session is None:  # pragma: no cover - deleted mid-generation
        raise ChatSessionNotFound(f"chat session {session_id} disappeared mid-answer")

    stats = answer.stats
    return append_chat_message(
        db,
        session,
        role=ChatRole.ASSISTANT,
        content=answer.text,
        sources=citations_module.source_snapshots(prepared.sources, answer.citations),
        model=None if stats is None else stats.model,
        num_ctx=None if prepared.abstained else settings.CHAT_NUM_CTX,
        retrieval_query=prepared.query.primary,
        estimated_prompt_tokens=prepared.estimated_prompt_tokens or None,
        prompt_tokens=None if stats is None else stats.prompt_tokens,
        completion_tokens=None if stats is None else stats.completion_tokens,
        top_score=prepared.top_score,
        abstained=answer.abstained,
        duration_ms=answer.duration_ms,
    )


def _sse(event: str, payload: dict) -> str:
    """One SSE frame.

    The payload is ALWAYS json-encoded, and that is not stylistic: `data:` may not
    contain a bare newline, so a token containing "\\n" sent raw would break the framing
    and corrupt every following event. Encoding it is why token frames are objects rather
    than plain text.
    """
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _meta_frame(session: ChatSession, prepared: Prepared) -> str:
    """Sent BEFORE generation starts, so the first bytes leave immediately.

    Two things that buys: the UI can render its sources while a first token that may be
    30 seconds away is still cooking, and a proxy's idle timeout on the connect phase
    cannot fire. There are no periodic heartbeats after this -- that would need an async
    generator plus a queue, and claiming otherwise would be worse than saying so.
    """
    return _sse(
        "meta",
        {
            "session_id": session.id,
            "retrieval_query": prepared.query.primary,
            "top_score": prepared.top_score,
            "abstained": prepared.abstained,
            "abstain_reason": prepared.abstain_reason,
            "sources_dropped_for_budget": prepared.sources_dropped_for_budget,
            "sources": [
                SourceOut.model_validate(snapshot).model_dump(mode="json")
                for snapshot in citations_module.source_snapshots(prepared.sources, [])
            ],
        },
    )


# --- routes ------------------------------------------------------------------


@router.post("", response_model=ChatResponse)
def ask(
    payload: ChatRequest,
    db: Session = Depends(get_db),
    generate: Generate = Depends(get_generator),
) -> ChatResponse:
    """Answer a question from the indexed documents. One JSON object."""
    session, prepared, _user_message = _prepare_turn(db, payload)

    try:
        answer = service.answer(prepared, generate)
    except LlmError as exc:
        raise translate_llm_error(exc) from exc

    message = _persist_answer(db, session.id, prepared, answer)
    db.commit()
    db.refresh(message)

    return ChatResponse(
        session_id=session.id,
        message_id=message.id,
        question=payload.question,
        answer=answer.text,
        citations=[
            CitationOut(
                marker=c.marker,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                original_filename=c.original_filename,
                heading_path=c.heading_path,
                page_no=c.page_no,
                page_source=c.page_source,
                score=c.score,
            )
            for c in answer.citations
        ],
        sources=_source_models(prepared, answer),
        invalid_citations=answer.invalid_citations,
        abstained=answer.abstained,
        abstain_reason=answer.abstain_reason,
        truncated=answer.truncated,
        retrieval_query=prepared.query.primary,
        top_score=prepared.top_score,
        sources_dropped_for_budget=prepared.sources_dropped_for_budget,
        usage=_usage(prepared, answer),
    )


@router.post("/stream")
def ask_streaming(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    generate_stream: GenerateStream = Depends(get_stream_generator),
) -> StreamingResponse:
    """The same answer, as Server-Sent Events.

    On a CPU-hosted model a full answer is 10-30 seconds, so streaming is the difference
    between usable and apparently broken.
    """
    session, prepared, _user_message = _prepare_turn(db, payload)

    if not prepared.abstained:
        # Advisory only -- there is a TOCTOU window between this check and the first
        # token, and the mid-stream `error` frame is the backstop. But it converts the
        # overwhelmingly common failure (no Ollama at all) from an error frame the client
        # must parse into a proper 503 with a status code and an install hint.
        report = ollama_client.health()
        if not report["reachable"]:
            from graph_rag.api.errors import LlmUnavailableError

            raise LlmUnavailableError(
                f"no Ollama server at {report['configured_url']} — {report['hint']}"
            )

    session_id = session.id
    stream = service.stream_answer(prepared, generate_stream)

    def events() -> Iterator[str]:
        yield _meta_frame(session, prepared)

        disconnected = False
        try:
            for delta in stream:
                yield _sse("token", {"text": delta})
        except LlmError as exc:
            # The headers are long gone, so this cannot be a status code any more. The
            # envelope matches `api/errors._envelope` so a client parses one shape
            # whether the failure arrived as a 503 body or as a frame.
            api_error = translate_llm_error(exc)
            log_event(
                logging.WARNING,
                "chat_stream_failed",
                session_id=session_id,
                code=api_error.code,
            )
            yield _sse(
                "error",
                {"error": {"code": api_error.code, "message": api_error.message}},
            )
            stream.close(reason="error")
        except GeneratorExit:
            disconnected = True
            log_event(logging.INFO, "chat_stream_client_disconnected", session_id=session_id)
            raise
        finally:
            # Its own short-lived session: the request's has very likely been torn down
            # by now. See the module docstring.
            answer = stream.close()
            own = SessionLocal()
            try:
                message = _persist_answer(own, session_id, prepared, answer)
                own.commit()
                message_id = message.id
            except Exception as exc:  # noqa: BLE001 - the stream is already sent
                own.rollback()
                message_id = None
                log_event(
                    logging.ERROR,
                    "chat_persist_answer_failed",
                    session_id=session_id,
                    error=repr(exc)[:200],
                )
            finally:
                own.close()

            if not disconnected:
                yield _sse(
                    "done",
                    {
                        "message_id": message_id,
                        "session_id": session_id,
                        "citations": [
                            CitationOut(
                                marker=c.marker,
                                chunk_id=c.chunk_id,
                                document_id=c.document_id,
                                original_filename=c.original_filename,
                                heading_path=c.heading_path,
                                page_no=c.page_no,
                                page_source=c.page_source,
                                score=c.score,
                            ).model_dump(mode="json")
                            for c in answer.citations
                        ],
                        "invalid_citations": answer.invalid_citations,
                        "abstained": answer.abstained,
                        "truncated": answer.truncated,
                        "usage": _usage(prepared, answer).model_dump(mode="json"),
                    },
                )

    return StreamingResponse(
        events(), media_type="text/event-stream", headers=_SSE_HEADERS
    )


@router.get("/sessions", response_model=ChatSessionPage)
def list_sessions(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> ChatSessionPage:
    rows, total = list_chat_sessions(db, limit=limit, offset=offset)
    return ChatSessionPage(
        total=total,
        limit=limit,
        offset=offset,
        sessions=[
            ChatSessionOut(
                id=row.id,
                title=row.title,
                document_id=row.document_id,
                message_count=len(row.messages),
                last_message_at=row.last_message_at,
                created_at=row.created_at,
            )
            for row in rows
        ],
    )


@router.get("/sessions/{session_id}", response_model=ChatSessionDetail)
def get_session(session_id: int, db: Session = Depends(get_db)) -> ChatSessionDetail:
    session = get_chat_session_with_messages(db, session_id)
    if session is None:
        raise ChatSessionNotFound(f"no chat session with id {session_id}")

    return ChatSessionDetail(
        id=session.id,
        title=session.title,
        document_id=session.document_id,
        message_count=len(session.messages),
        last_message_at=session.last_message_at,
        created_at=session.created_at,
        messages=[
            ChatMessageOut(
                id=message.id,
                turn_index=message.turn_index,
                role=message.role,
                content=message.content,
                sources=[
                    SourceOut.model_validate(snapshot) for snapshot in (message.sources or [])
                ],
                abstained=message.abstained,
                model=message.model,
                retrieval_query=message.retrieval_query,
                top_score=message.top_score,
                prompt_tokens=message.prompt_tokens,
                completion_tokens=message.completion_tokens,
                duration_ms=message.duration_ms,
                created_at=message.created_at,
            )
            for message in session.messages
        ],
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(session_id: int, db: Session = Depends(get_db)) -> None:
    session = get_chat_session(db, session_id)
    if session is None:
        raise ChatSessionNotFound(f"no chat session with id {session_id}")

    delete_chat_session(db, session)
    db.commit()
    log_event(logging.INFO, "chat_session_deleted", session_id=session_id)
