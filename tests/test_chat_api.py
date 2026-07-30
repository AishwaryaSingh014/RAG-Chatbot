"""Tier 2: the chat HTTP surface, with an injected stub generator. No Ollama.

The generator is supplied through `app.dependency_overrides`, not by monkeypatching a
module global. That is what lets these tests both feed canned answers and assert the
model was **never called** on the abstention path.

The SSE tests parse the raw response text rather than using a client library, because the
framing itself is what is under test -- specifically that a token containing a newline
cannot corrupt the stream.
"""

from __future__ import annotations

import json

import pytest

from conftest import requires_database
from graph_rag.api.routers.chat import get_generator, get_stream_generator
from graph_rag.chat.types import (
    Completion,
    CompletionStats,
    LlmModelMissing,
    LlmTimeout,
    LlmUnavailable,
    StreamChunk,
)
from graph_rag.db.enums import ChunkContentType, PageSource
from graph_rag.db.models import ChatMessage, ChatSession, Document, DocumentChunk
from graph_rag.db.vectors import EMBED_DIM, store_chunk_vectors
from graph_rag.indexing.embeddings import MODEL_NAME

pytestmark = [pytest.mark.db, requires_database]


def unit_vector() -> list[float]:
    vector = [0.0] * EMBED_DIM
    vector[0] = 1.0
    return vector


@pytest.fixture()
def stub_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "graph_rag.chat.retrieval.embeddings.embed_query", lambda text: unit_vector()
    )


@pytest.fixture()
def indexed(db, stub_embed: None) -> Document:
    """One document with one strongly-matching chunk, so questions do not abstain."""
    sha = "f" * 64
    document = Document(
        sha256=sha,
        original_filename="report.pdf",
        byte_size=2048,
        doc_format="pdf",
        original_path=f"originals/ff/{sha}/original.pdf",
        artifact_dir=f"parsed/ff/{sha}",
        content_md_path=f"parsed/ff/{sha}/content.md",
        docling_json_path=f"parsed/ff/{sha}/docling.json",
        embedding_model=MODEL_NAME,
        embedding_dim=EMBED_DIM,
    )
    db.add(document)
    db.flush()

    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=0,
        content="Revenue in the north region grew 12% year on year.",
        content_type=ChunkContentType.PROSE,
        heading_path="Results > North",
        page_no=7,
        page_source=PageSource.PROVENANCE,
        token_count=12,
        char_count=50,
        embedding_model=MODEL_NAME,
    )
    db.add(chunk)
    db.flush()
    store_chunk_vectors(db, [(chunk.id, unit_vector())])
    db.flush()
    return document


def use_generator(client, text: str, **stats):  # noqa: ANN001, ANN201
    """Override the blocking generator and return the recorded call list."""
    calls: list = []

    def generate(messages, **_kwargs):  # noqa: ANN001, ANN202
        calls.append(list(messages))
        return Completion(
            content=text,
            stats=CompletionStats(model="stub:1b", done_reason="stop", **stats),
        )

    client.app.dependency_overrides[get_generator] = lambda: generate
    return calls


def use_stream(client, *pieces: str, **stats):  # noqa: ANN001, ANN201
    calls: list = []

    def generate(messages, **_kwargs):  # noqa: ANN001, ANN202
        calls.append(list(messages))
        for piece in pieces:
            yield StreamChunk(text=piece)
        yield StreamChunk(
            done=True, stats=CompletionStats(model="stub:1b", done_reason="stop", **stats)
        )

    client.app.dependency_overrides[get_stream_generator] = lambda: generate
    return calls


def use_failing_stream(client, exc: Exception, *, before: str = "partial "):  # noqa: ANN001, ANN201
    def generate(messages, **_kwargs):  # noqa: ANN001, ANN202
        yield StreamChunk(text=before)
        raise exc

    client.app.dependency_overrides[get_stream_generator] = lambda: generate


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse an event-stream body into `(event, payload)` pairs."""
    events: list[tuple[str, dict]] = []
    name = "message"
    data: list[str] = []
    for line in body.split("\n"):
        if line == "":
            if data:
                events.append((name, json.loads("\n".join(data))))
            name, data = "message", []
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
    return events


# --- the JSON endpoint ------------------------------------------------------


def test_posting_a_question_returns_an_answer_with_its_sources(client, indexed) -> None:
    use_generator(client, "Revenue grew 12% [1].", prompt_tokens=210, completion_tokens=9)

    response = client.post("/api/chat", json={"question": "what happened to revenue?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Revenue grew 12% [1]."
    assert body["abstained"] is False
    assert [c["marker"] for c in body["citations"]] == [1]
    assert body["citations"][0]["page_no"] == 7
    assert body["citations"][0]["original_filename"] == "report.pdf"
    assert body["sources"][0]["cited"] is True
    assert body["usage"]["prompt_tokens"] == 210
    assert body["session_id"] > 0
    assert body["message_id"] > 0


def test_a_question_creates_a_session_and_returns_its_id(client, indexed) -> None:
    use_generator(client, "answer [1]")
    first = client.post("/api/chat", json={"question": "first question"}).json()

    second = client.post(
        "/api/chat", json={"question": "second question", "session_id": first["session_id"]}
    ).json()

    assert second["session_id"] == first["session_id"]


def test_both_turns_are_persisted_in_order(client, indexed, db) -> None:
    use_generator(client, "the answer [1]")
    body = client.post("/api/chat", json={"question": "the question"}).json()

    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == body["session_id"])
        .order_by(ChatMessage.turn_index)
        .all()
    )
    assert [(r.turn_index, r.role.value, r.content) for r in rows] == [
        (0, "user", "the question"),
        (1, "assistant", "the answer [1]"),
    ]


def test_the_assistant_row_records_the_model_and_both_token_counts(
    client, indexed, db
) -> None:
    """CHAT_MODEL is a setting, so "which model said this" has to stay answerable by
    query -- exactly as document_chunks.embedding_model does for vectors. And both the
    estimated and the reported prompt tokens are stored, because the estimate is a proxy
    for a tokenizer we do not have.
    """
    use_generator(client, "answer [1]", prompt_tokens=210, completion_tokens=9)
    body = client.post("/api/chat", json={"question": "q"}).json()

    row = db.get(ChatMessage, body["message_id"])
    assert row.model == "stub:1b"
    assert row.prompt_tokens == 210
    assert row.completion_tokens == 9
    assert row.estimated_prompt_tokens is not None
    assert row.num_ctx is not None
    assert row.top_score is not None
    assert row.retrieval_query == "q"


def test_a_session_title_comes_from_the_first_question(client, indexed, db) -> None:
    use_generator(client, "answer [1]")
    body = client.post("/api/chat", json={"question": "what happened to revenue?"}).json()

    assert db.get(ChatSession, body["session_id"]).title == "what happened to revenue?"


def test_the_user_turn_is_committed_before_generation_starts(client, indexed, db) -> None:
    """Same reasoning as committing a job row before enqueueing it: a failure mid-answer
    must leave the question recorded rather than silently lost.
    """
    def exploding(messages, **_kwargs):  # noqa: ANN001, ANN202
        raise LlmTimeout("took too long")

    client.app.dependency_overrides[get_generator] = lambda: exploding

    response = client.post("/api/chat", json={"question": "a doomed question"})
    assert response.status_code == 504

    saved = db.query(ChatMessage).filter(ChatMessage.content == "a doomed question").all()
    assert len(saved) == 1, "the question must survive a failed generation"


def test_an_invented_citation_marker_is_reported_without_rewriting_the_answer(
    client, indexed
) -> None:
    use_generator(client, "Revenue grew [1], and per [9] costs fell.")
    body = client.post("/api/chat", json={"question": "q"}).json()

    assert body["invalid_citations"] == [9]
    assert [c["marker"] for c in body["citations"]] == [1]
    assert body["answer"] == "Revenue grew [1], and per [9] costs fell."


@pytest.fixture()
def off_topic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embed every query orthogonally to the corpus, so nothing clears the floor.

    A separate axis rather than a tweaked threshold: the point is to exercise the real
    `CHAT_ABSTAIN_SCORE`, not a value invented for the test.
    """
    import graph_rag.chat.retrieval as retrieval_module

    def orthogonal(text: str) -> list[float]:
        vector = [0.0] * EMBED_DIM
        vector[5] = 1.0
        return vector

    monkeypatch.setattr(retrieval_module.embeddings, "embed_query", orthogonal)


def test_asking_about_something_absent_from_the_corpus_abstains_without_calling_the_model(
    client, indexed, off_topic: None
) -> None:
    """The strongest form of the abstention test: not "it abstains" but "the model was
    never reached". On CPU that is a 40-second wrong answer turned into a fast honest one.
    """
    from graph_rag.chat import prompt as prompt_module

    calls = use_generator(client, "this must never be produced")

    response = client.post("/api/chat", json={"question": "what is the capital of Peru?"})
    body = response.json()

    assert response.status_code == 200
    assert body["abstained"] is True
    assert body["abstain_reason"] == "below_relevance_floor"
    assert body["answer"] == prompt_module.ABSTAIN_TEXT
    assert body["citations"] == []
    assert body["sources"] == []
    assert calls == [], "the model must never be called when retrieval failed"


def test_an_abstention_is_still_persisted_and_flagged(
    client, indexed, db, off_topic: None
) -> None:
    """`abstained` is a column so "how often is the corpus not answering?" is a query --
    which is also how CHAT_ABSTAIN_SCORE gets calibrated from real use.
    """
    use_generator(client, "unused")
    body = client.post("/api/chat", json={"question": "off topic"}).json()

    row = db.get(ChatMessage, body["message_id"])
    assert row.abstained is True
    assert row.model is None, "no model was called, so none is recorded"
    assert row.top_score is not None, "the score is recorded so the floor can be tuned"


def test_restricting_a_question_to_one_document(client, indexed) -> None:
    use_generator(client, "answer [1]")
    body = client.post(
        "/api/chat", json={"question": "q", "document_id": indexed.id}
    ).json()
    assert all(s["document_id"] == indexed.id for s in body["sources"])


def test_an_unknown_document_id_returns_404(client, indexed) -> None:
    use_generator(client, "answer")
    response = client.post("/api/chat", json={"question": "q", "document_id": 999_999})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


def test_an_unknown_session_id_returns_404(client, indexed) -> None:
    use_generator(client, "answer")
    response = client.post("/api/chat", json={"question": "q", "session_id": 999_999})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "chat_session_not_found"


def test_an_empty_question_is_rejected_before_any_work_happens(client) -> None:
    assert client.post("/api/chat", json={"question": ""}).status_code == 422


# --- generation failures map to distinct statuses ---------------------------


def test_an_unreachable_model_server_returns_503_and_names_the_fix(client, indexed) -> None:
    """What a first-time user sees, because an absent Ollama is the DEFAULT state. 503
    rather than 500: the request was fine, a dependency is down, and it is worth retrying.
    """
    def unavailable(messages, **_kwargs):  # noqa: ANN001, ANN202
        raise LlmUnavailable("no Ollama server at http://localhost:11434 — install it")

    client.app.dependency_overrides[get_generator] = lambda: unavailable

    response = client.post("/api/chat", json={"question": "q"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_unavailable"


def test_a_model_that_is_not_pulled_returns_503_naming_the_pull_command(
    client, indexed
) -> None:
    def missing(messages, **_kwargs):  # noqa: ANN001, ANN202
        raise LlmModelMissing(
            "model 'llama3.2:3b' is not available. Run: ollama pull llama3.2:3b",
            model="llama3.2:3b",
            available=["qwen2.5:3b"],
        )

    client.app.dependency_overrides[get_generator] = lambda: missing

    response = client.post("/api/chat", json={"question": "q"})
    body = response.json()

    assert response.status_code == 503
    assert body["error"]["code"] == "llm_model_missing"
    assert "ollama pull" in body["error"]["message"]
    assert body["error"]["detail"]["models_present"] == ["qwen2.5:3b"]


def test_a_generation_timeout_returns_504(client, indexed) -> None:
    """Not 500: we are a gateway to a model server, and hiding that the failure was TIME
    makes it undiagnosable -- the fix is a bigger timeout or a smaller model.
    """
    def slow(messages, **_kwargs):  # noqa: ANN001, ANN202
        raise LlmTimeout("no response in 180s")

    client.app.dependency_overrides[get_generator] = lambda: slow

    assert client.post("/api/chat", json={"question": "q"}).status_code == 504


# --- the SSE endpoint -------------------------------------------------------


def test_the_stream_endpoint_sends_the_sources_before_the_first_token(
    client, indexed
) -> None:
    """The first bytes have to leave immediately: the UI can render its sources while a
    first token that may be 30 seconds away is still cooking, and a proxy's idle timeout
    on the connect phase cannot fire.
    """
    use_stream(client, "Revenue ", "grew ", "12% [1].")

    response = client.post("/api/chat/stream", json={"question": "q"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"

    events = parse_sse(response.text)
    assert events[0][0] == "meta"
    assert events[0][1]["sources"][0]["original_filename"] == "report.pdf"
    assert [name for name, _ in events].index("meta") < [
        name for name, _ in events
    ].index("token")


def test_the_stream_endpoint_frames_deltas_as_server_sent_events(client, indexed) -> None:
    use_stream(client, "Rev", "enue ", "grew")

    events = parse_sse(client.post("/api/chat/stream", json={"question": "q"}).text)
    tokens = [payload["text"] for name, payload in events if name == "token"]

    assert tokens == ["Rev", "enue ", "grew"]


def test_a_token_containing_a_newline_does_not_break_the_event_framing(
    client, indexed
) -> None:
    """`data:` may not contain a bare newline. Sending the token raw would break the
    framing and corrupt every event after it -- which is why token frames are JSON
    objects rather than plain text.
    """
    use_stream(client, "line one\nline two", "\n\nand a blank line", " end [1].")

    response = client.post("/api/chat/stream", json={"question": "q"})
    events = parse_sse(response.text)

    tokens = [payload["text"] for name, payload in events if name == "token"]
    assert tokens == ["line one\nline two", "\n\nand a blank line", " end [1]."]
    assert [name for name, _ in events][-1] == "done"


def test_the_done_frame_carries_the_message_id_and_the_citations(client, indexed) -> None:
    use_stream(client, "Revenue grew 12% [1].", prompt_tokens=210, completion_tokens=9)

    events = parse_sse(client.post("/api/chat/stream", json={"question": "q"}).text)
    name, payload = events[-1]

    assert name == "done"
    assert payload["message_id"] > 0
    assert [c["marker"] for c in payload["citations"]] == [1]
    assert payload["usage"]["prompt_tokens"] == 210
    assert payload["abstained"] is False


def test_the_streamed_answer_is_persisted_by_the_generators_own_session(
    client, indexed, db
) -> None:
    """The crux of the streaming design: the response generator runs AFTER the handler
    returns, so it opens its own short-lived session to write the assistant turn.
    """
    use_stream(client, "Revenue grew 12% [1].")
    events = parse_sse(client.post("/api/chat/stream", json={"question": "q"}).text)
    message_id = events[-1][1]["message_id"]

    row = db.get(ChatMessage, message_id)
    assert row is not None
    assert row.content == "Revenue grew 12% [1]."
    assert row.role.value == "assistant"


def test_a_failure_after_the_stream_started_arrives_as_an_error_frame_not_a_500(
    client, indexed
) -> None:
    """Once bytes are on the wire the status code is already 200 and cannot be changed.
    The envelope matches api/errors._envelope so a client parses one shape either way.
    """
    use_failing_stream(client, LlmTimeout("stalled mid-answer"))

    response = client.post("/api/chat/stream", json={"question": "q"})
    assert response.status_code == 200

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert "error" in names

    error = next(payload for name, payload in events if name == "error")
    assert error["error"]["code"] == "llm_timeout"
    assert set(error["error"]) == {"code", "message"}


def test_a_partial_answer_is_still_persisted_when_the_stream_fails(
    client, indexed, db
) -> None:
    """The user saw those tokens. Discarding them would make the session read as though
    the question had gone unanswered.
    """
    use_failing_stream(client, LlmTimeout("stalled"), before="Revenue gr")

    body = client.post("/api/chat/stream", json={"question": "q"}).text
    parse_sse(body)

    saved = (
        db.query(ChatMessage)
        .filter(ChatMessage.role == "assistant")
        .order_by(ChatMessage.id.desc())
        .first()
    )
    assert saved is not None
    assert saved.content == "Revenue gr"


def test_an_unreachable_server_is_caught_before_the_stream_starts(
    client, indexed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advisory preflight: it converts the overwhelmingly common failure -- no Ollama at
    all -- from an error frame the client must parse into a proper 503 with a hint.
    """
    monkeypatch.setattr(
        "graph_rag.api.routers.chat.ollama_client.health",
        lambda *a, **k: {
            "reachable": False,
            "configured_url": "http://localhost:11434",
            "hint": "install Ollama from https://ollama.com",
        },
    )
    use_stream(client, "never reached")

    response = client.post("/api/chat/stream", json={"question": "q"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_unavailable"


def test_a_streamed_abstention_needs_no_model_server_at_all(
    client, indexed, off_topic: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preflight is skipped when retrieval already abstained, so an honest "not in
    your documents" works with no Ollama installed at all -- which is the state of a
    fresh checkout.
    """
    monkeypatch.setattr(
        "graph_rag.api.routers.chat.ollama_client.health",
        lambda *a, **k: pytest.fail("health() must not be called on the abstention path"),
    )
    calls = use_stream(client, "never")

    events = parse_sse(client.post("/api/chat/stream", json={"question": "off topic"}).text)

    assert events[0][1]["abstained"] is True
    assert calls == []


# --- session routes ---------------------------------------------------------


def test_listing_sessions_returns_the_most_recently_used_first(client, indexed) -> None:
    use_generator(client, "answer [1]")
    first = client.post("/api/chat", json={"question": "the older question"}).json()
    second = client.post("/api/chat", json={"question": "the newer question"}).json()

    body = client.get("/api/chat/sessions").json()
    ids = [session["id"] for session in body["sessions"]]

    assert ids.index(second["session_id"]) < ids.index(first["session_id"])
    assert body["total"] >= 2


def test_fetching_a_session_returns_its_messages_with_their_sources(client, indexed) -> None:
    use_generator(client, "Revenue grew [1].")
    created = client.post("/api/chat", json={"question": "the question"}).json()

    body = client.get(f"/api/chat/sessions/{created['session_id']}").json()

    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]
    assert body["messages"][1]["sources"][0]["cited"] is True
    assert body["messages"][1]["model"] == "stub:1b"
    assert body["message_count"] == 2


def test_fetching_an_unknown_session_returns_404(client) -> None:
    response = client.get("/api/chat/sessions/999999")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "chat_session_not_found"


def test_deleting_a_session_removes_its_messages(client, indexed, db) -> None:
    use_generator(client, "answer [1]")
    created = client.post("/api/chat", json={"question": "q"}).json()
    session_id = created["session_id"]

    assert client.delete(f"/api/chat/sessions/{session_id}").status_code == 204
    assert db.get(ChatSession, session_id) is None
    assert db.query(ChatMessage).filter(ChatMessage.session_id == session_id).count() == 0


def test_deleting_an_unknown_session_returns_404(client) -> None:
    assert client.delete("/api/chat/sessions/999999").status_code == 404


# --- the citation snapshot survives the corpus changing ---------------------


def test_deleting_a_document_leaves_the_session_that_cited_it_readable(
    client, indexed, db
) -> None:
    """The reason citations are a JSONB snapshot rather than a foreign key. Reindexing a
    document deletes and recreates its chunk rows, so chunk_id is not stable -- and an FK
    would either cascade-delete conversation history or blank itself on every reindex.
    """
    use_generator(client, "Revenue grew 12% [1].")
    created = client.post("/api/chat", json={"question": "q"}).json()

    db.delete(db.get(Document, indexed.id))
    db.flush()

    body = client.get(f"/api/chat/sessions/{created['session_id']}").json()
    snapshot = body["messages"][1]["sources"][0]

    assert snapshot["original_filename"] == "report.pdf"
    assert snapshot["heading_path"] == "Results > North"
    assert snapshot["page_no"] == 7


# --- health -----------------------------------------------------------------


def test_the_health_endpoint_reports_ollama_unreachable_without_reporting_itself_unhealthy(
    client
) -> None:
    """Ingestion and search work with no model server, so conflating "can I generate"
    with "am I alive" would make this endpoint useless as a liveness probe.
    """
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["ollama"]["reachable"] is False
    assert body["ollama"]["hint"]
    assert body["ollama"]["num_ctx"] > 0


def test_the_stats_endpoint_counts_chat_sessions_and_abstentions(client, indexed) -> None:
    use_generator(client, "answer [1]")
    client.post("/api/chat", json={"question": "q"})

    body = client.get("/api/stats").json()
    assert body["chat_sessions"] >= 1
    assert body["chat_messages"] >= 2
    assert "chat_answers_abstained" in body
