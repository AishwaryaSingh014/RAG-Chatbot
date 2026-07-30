"""Tier 1: the Ollama wire protocol, via `httpx.MockTransport`. No server anywhere.

This is the file that would normally be skipped as "needs Ollama running", and it is
the reason `ollama_client.py` is a leaf that imports nothing of ours but `config` and
`chat.types`. Everything the client does -- the option payload, the NDJSON translation,
the mid-stream error case, the error-to-exception mapping, `health()` -- is exercised
here against canned bytes.

Ollama is NOT installed on the machine this was written on. That is the point: the
default state of a fresh checkout must be fully covered.
"""

from __future__ import annotations

import json

import httpx
import pytest

from graph_rag.chat import ollama_client
from graph_rag.chat.types import (
    LlmFailed,
    LlmMessage,
    LlmModelMissing,
    LlmTimeout,
    LlmUnavailable,
)
from graph_rag.config import settings

MESSAGES = [
    LlmMessage(role="system", content="you answer from sources"),
    LlmMessage(role="user", content="what happened to revenue?"),
]


def ndjson(*frames: dict) -> bytes:
    return b"".join(json.dumps(frame).encode() + b"\n" for frame in frames)


def token_frame(text: str) -> dict:
    return {"model": "llama3.2:3b", "message": {"role": "assistant", "content": text}, "done": False}


def done_frame(**extra) -> dict:
    return {
        "model": "llama3.2:3b",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 3120,
        "eval_count": 98,
        "total_duration": 42_000_000_000,
        "load_duration": 1_500_000_000,
        **extra,
    }


@pytest.fixture(autouse=True)
def _reset_client() -> None:
    """Never leave a mocked client behind for the next test."""
    yield
    ollama_client.reset_for_tests()


def install(handler) -> list[httpx.Request]:  # noqa: ANN001
    """Mount a MockTransport and return the list requests get recorded into."""
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    ollama_client.reset_for_tests(httpx.MockTransport(recording))
    return seen


# --- the request payload ----------------------------------------------------


def test_every_request_sends_num_ctx_and_keep_alive_explicitly() -> None:
    """The whole silent-truncation defence rests on num_ctx being on the wire. Ollama's
    default is 4096 (2048 on older builds) regardless of the model's trained window, and
    an over-long prompt is trimmed rather than refused.
    """
    seen = install(lambda request: httpx.Response(200, json=done_frame()))
    ollama_client.complete(MESSAGES)

    body = json.loads(seen[0].content)
    assert body["options"]["num_ctx"] == settings.CHAT_NUM_CTX
    assert body["keep_alive"] == settings.CHAT_KEEP_ALIVE
    assert body["options"]["num_predict"] == settings.CHAT_MAX_TOKENS
    assert body["options"]["temperature"] == settings.CHAT_TEMPERATURE


def test_the_request_goes_to_the_chat_endpoint_and_not_the_generate_endpoint() -> None:
    """/api/chat applies the model's OWN chat template server-side. Llama 3, Qwen 2.5 and
    Mistral use different special tokens, and hand-rolling the wrong one degrades
    instruction-following silently -- which for us means the citation rules stop being
    obeyed with no error anywhere.
    """
    seen = install(lambda request: httpx.Response(200, json=done_frame()))
    ollama_client.complete(MESSAGES)
    assert seen[0].url.path == "/api/chat"


def test_the_messages_are_sent_with_their_roles_intact() -> None:
    seen = install(lambda request: httpx.Response(200, json=done_frame()))
    ollama_client.complete(MESSAGES)

    body = json.loads(seen[0].content)
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert body["messages"][1]["content"] == "what happened to revenue?"


def test_no_conversation_context_is_ever_sent_to_the_server() -> None:
    """/api/generate's `context` field would let Ollama hold conversation state. Postgres
    is the source of truth, and a restarted or model-evicted Ollama must not be able to
    lose or alter what was said.
    """
    seen = install(lambda request: httpx.Response(200, json=done_frame()))
    ollama_client.complete(MESSAGES)
    assert "context" not in json.loads(seen[0].content)


def test_a_per_call_model_override_reaches_the_wire() -> None:
    seen = install(lambda request: httpx.Response(200, json=done_frame()))
    ollama_client.complete(MESSAGES, model="qwen2.5:7b-instruct", num_ctx=4096)

    body = json.loads(seen[0].content)
    assert body["model"] == "qwen2.5:7b-instruct"
    assert body["options"]["num_ctx"] == 4096


# --- non-streaming responses ------------------------------------------------


def test_a_completion_returns_the_message_content_and_its_token_counts() -> None:
    install(
        lambda request: httpx.Response(
            200,
            json={
                **done_frame(),
                "message": {"role": "assistant", "content": "Revenue grew 12% [1]."},
            },
        )
    )
    completion = ollama_client.complete(MESSAGES)

    assert completion.content == "Revenue grew 12% [1]."
    assert completion.stats.prompt_tokens == 3120
    assert completion.stats.completion_tokens == 98
    assert completion.stats.done_reason == "stop"


def test_durations_are_converted_from_nanoseconds_to_milliseconds() -> None:
    """Ollama reports nanoseconds. Storing those unconverted in a column called
    duration_ms is the kind of unit error nothing downstream would notice.
    """
    install(lambda request: httpx.Response(200, json=done_frame()))
    stats = ollama_client.complete(MESSAGES).stats

    assert stats.total_duration_ms == 42_000
    assert stats.load_duration_ms == 1_500


def test_a_nonzero_load_duration_reveals_that_a_model_reload_was_paid_for() -> None:
    """keep_alive expiry is invisible otherwise: the answer is just mysteriously slow."""
    install(lambda request: httpx.Response(200, json=done_frame(load_duration=30_000_000_000)))
    assert ollama_client.complete(MESSAGES).stats.load_duration_ms == 30_000


# --- streaming --------------------------------------------------------------


def test_newline_delimited_json_is_yielded_as_one_chunk_per_frame() -> None:
    """Ollama streams NDJSON, not SSE: one object per line, no `data:` prefix, no
    blank-line framing. Translating to SSE is the router's job.
    """
    install(
        lambda request: httpx.Response(
            200,
            content=ndjson(token_frame("Rev"), token_frame("enue"), token_frame(" grew"), done_frame()),
        )
    )
    chunks = list(ollama_client.stream(MESSAGES))

    assert [c.text for c in chunks if c.text] == ["Rev", "enue", " grew"]
    assert chunks[-1].done is True


def test_the_final_frame_carries_the_prompt_and_completion_token_counts() -> None:
    """`prompt_eval_count` is the audit for `prompt.estimate_llm_tokens`, whose only
    available tokenizer is bge's -- which no Ollama model uses.
    """
    install(lambda request: httpx.Response(200, content=ndjson(token_frame("hi"), done_frame())))
    final = list(ollama_client.stream(MESSAGES))[-1]

    assert final.done is True
    assert final.stats is not None
    assert final.stats.prompt_tokens == 3120
    assert final.stats.completion_tokens == 98


def test_a_blank_line_in_the_stream_is_skipped_rather_than_ending_the_turn() -> None:
    install(
        lambda request: httpx.Response(
            200,
            content=json.dumps(token_frame("a")).encode()
            + b"\n\n"
            + json.dumps(done_frame()).encode()
            + b"\n",
        )
    )
    chunks = list(ollama_client.stream(MESSAGES))
    assert [c.text for c in chunks if c.text] == ["a"]
    assert chunks[-1].done is True


def test_a_malformed_line_is_skipped_rather_than_killing_the_generation() -> None:
    install(
        lambda request: httpx.Response(
            200,
            content=json.dumps(token_frame("a")).encode()
            + b"\nnot json at all\n"
            + json.dumps(token_frame("b")).encode()
            + b"\n"
            + json.dumps(done_frame()).encode()
            + b"\n",
        )
    )
    chunks = list(ollama_client.stream(MESSAGES))
    assert [c.text for c in chunks if c.text] == ["a", "b"]


def test_an_error_object_midway_through_a_stream_raises_instead_of_becoming_text() -> None:
    """The nastiest case in the wire protocol: HTTP 200, headers long gone, and an
    `{"error": ...}` object arriving in the body. Appending it would put "model not
    found" into the answer as though the model had said it.
    """
    install(
        lambda request: httpx.Response(
            200,
            content=ndjson(token_frame("partial"), {"error": "something exploded upstream"}),
        )
    )
    with pytest.raises(LlmFailed, match="exploded"):
        list(ollama_client.stream(MESSAGES))


def test_the_stream_stops_at_the_done_frame_and_ignores_anything_after_it() -> None:
    install(
        lambda request: httpx.Response(
            200, content=ndjson(token_frame("a"), done_frame(), token_frame("ignored"))
        )
    )
    chunks = list(ollama_client.stream(MESSAGES))
    assert "ignored" not in [c.text for c in chunks]


# --- error mapping ----------------------------------------------------------


def test_a_refused_connection_becomes_llm_unavailable_naming_the_install_step() -> None:
    """This is what a first-time user sees, because an absent Ollama is the DEFAULT
    state. The message has to name the fix rather than the symptom.
    """
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    install(refuse)
    with pytest.raises(LlmUnavailable) as caught:
        ollama_client.complete(MESSAGES)

    message = str(caught.value)
    assert "ollama.com" in message
    assert "ollama pull" in message
    assert caught.value.hint


def test_a_404_naming_the_model_becomes_a_model_missing_error_listing_what_is_installed() -> None:
    """"you have this, you need that" is actionable; "something went wrong" is not."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5:3b"}, {"name": "nomic-embed-text"}]}
            )
        return httpx.Response(404, json={"error": 'model "llama3.2:3b" not found'})

    install(handler)
    with pytest.raises(LlmModelMissing) as caught:
        ollama_client.complete(MESSAGES)

    assert caught.value.model == settings.CHAT_MODEL
    assert caught.value.available == ["nomic-embed-text", "qwen2.5:3b"]
    assert "ollama pull" in str(caught.value)


def test_a_model_missing_error_is_detected_from_the_status_code_not_only_the_wording() -> None:
    """The exact wording of Ollama's not-found message has changed across releases, so
    the status code is the primary signal and the string is corroboration.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404, json={"error": "some future rewording"})

    install(handler)
    with pytest.raises(LlmModelMissing):
        ollama_client.complete(MESSAGES)


def test_a_read_timeout_becomes_llm_timeout_and_not_a_generic_failure() -> None:
    """Hiding that the failure was TIME makes it undiagnosable: the fix is a bigger
    timeout or a smaller model, and neither is suggested by a generic 502.
    """
    def stall(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    install(stall)
    with pytest.raises(LlmTimeout):
        ollama_client.complete(MESSAGES)


def test_a_streaming_read_timeout_mentions_that_a_cold_load_can_be_slow() -> None:
    def stall(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    install(stall)
    with pytest.raises(LlmTimeout, match="cold model load"):
        list(ollama_client.stream(MESSAGES))


def test_a_server_error_becomes_llm_failed_rather_than_unavailable() -> None:
    """503-vs-502 matters to a caller: "the dependency is down, retry" is a different
    instruction from "the dependency broke on this input".
    """
    install(lambda request: httpx.Response(500, json={"error": "internal ollama error"}))
    with pytest.raises(LlmFailed, match="internal ollama error"):
        ollama_client.complete(MESSAGES)


def test_a_body_that_is_not_json_becomes_llm_failed() -> None:
    install(lambda request: httpx.Response(200, content=b"<html>a proxy error page</html>"))
    with pytest.raises(LlmFailed, match="not JSON"):
        ollama_client.complete(MESSAGES)


# --- health -----------------------------------------------------------------


def test_health_reports_unreachable_without_raising_when_nothing_is_listening() -> None:
    """/health must never raise and never hang: it is a liveness probe."""
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    install(refuse)
    report = ollama_client.health()

    assert report["reachable"] is False
    assert report["error"]
    assert report["hint"] and "ollama.com" in report["hint"]
    assert report["model"] == settings.CHAT_MODEL


def test_health_reports_a_reachable_server_with_the_model_present() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.4"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": settings.CHAT_MODEL}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"llama.context_length": 131072}})
        return httpx.Response(404)

    install(handler)
    report = ollama_client.health()

    assert report["reachable"] is True
    assert report["version"] == "0.5.4"
    assert report["model_available"] is True
    assert report["model_context_length"] == 131072
    assert report["num_ctx_exceeds_model"] is False


def test_health_names_the_pull_command_when_the_model_is_not_installed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.4"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        return httpx.Response(404)

    install(handler)
    report = ollama_client.health()

    assert report["reachable"] is True
    assert report["model_available"] is False
    assert report["hint"] == f"ollama pull {settings.CHAT_MODEL}"


def test_health_warns_when_num_ctx_exceeds_the_models_trained_window() -> None:
    """The mirror image of the silent truncation: asking for 32768 on a 4096-context
    model degrades quality in a way nothing reports.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.4"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": settings.CHAT_MODEL}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"llama.context_length": 2048}})
        return httpx.Response(404)

    install(handler)
    report = ollama_client.health()

    assert report["num_ctx_exceeds_model"] is True
    assert "exceeds" in report["hint"]


def test_a_model_tag_without_an_explicit_version_matches_the_latest_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ollama reports "mistral:latest" for a tag pulled as "mistral". Comparing the
    strings naively would report the model as missing when it is in fact installed, and
    the user would be told to pull something they already have.
    """
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.4"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "mistral:latest"}]})
        return httpx.Response(404)

    install(handler)
    monkeypatch.setattr("graph_rag.config.settings.CHAT_MODEL", "mistral")

    assert ollama_client.health()["model_available"] is True


def test_warming_never_raises_even_with_no_server() -> None:
    """Warming runs in a background thread at startup. An exception there would be
    unhandled and would kill the thread with a traceback on every boot.
    """
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    install(refuse)
    ollama_client.warm()  # must not raise


def test_listing_models_returns_them_sorted() -> None:
    install(
        lambda request: httpx.Response(
            200, json={"models": [{"name": "zephyr:7b"}, {"name": "alpha:1b"}]}
        )
    )
    assert ollama_client.list_models() == ["alpha:1b", "zephyr:7b"]
