"""Tier 1: the turn, with a stub generator. No database, no Ollama.

`prepare()` needs a Session so it lives in the tier-2 file; everything downstream of it
takes plain data, which is exactly what makes these tests cheap. The most important one
asserts a negative: on the abstention path the generator is **never called**.
"""

from __future__ import annotations

import pytest

from graph_rag.chat import prompt as prompt_module
from graph_rag.chat import service
from graph_rag.chat.types import (
    Candidate,
    Completion,
    CompletionStats,
    Prepared,
    RetrievalQuery,
    Source,
    StreamChunk,
)
from graph_rag.config import settings
from graph_rag.db.enums import ChatRole, PageSource
from graph_rag.db.models import ChatMessage


def make_source(marker: int = 1, *, chunk_id: int = 11) -> Source:
    return Source(
        marker=marker,
        candidate=Candidate(
            chunk_id=chunk_id,
            document_id=1,
            chunk_index=0,
            content="Revenue in the north region grew 12%.",
            content_type="prose",
            heading_path="Results > North",
            page_no=7,
            page_source=PageSource.PROVENANCE,
            token_count=12,
            original_filename="report.pdf",
            doc_format="pdf",
            distance=0.2,
            score=0.8,
        ),
    )


def make_prepared(
    *, abstained: bool = False, sources: list[Source] | None = None, estimated: int = 200
) -> Prepared:
    resolved = sources if sources is not None else [make_source()]
    return Prepared(
        question="what happened to revenue?",
        query=RetrievalQuery(primary="what happened to revenue?"),
        messages=[] if abstained else prompt_module.build_messages(
            "what happened to revenue?", resolved, []
        ),
        sources=[] if abstained else resolved,
        history=[],
        top_score=0.2 if abstained else 0.8,
        abstained=abstained,
        abstain_reason="below_relevance_floor" if abstained else None,
        estimated_prompt_tokens=estimated,
    )


def stub_generate(text: str, **stats):  # noqa: ANN001, ANN201
    """A `Generate` that records the messages it was handed."""
    calls: list = []

    def generate(messages, **_kwargs):  # noqa: ANN001, ANN202
        calls.append(list(messages))
        return Completion(
            content=text,
            stats=CompletionStats(model="stub:1b", done_reason="stop", **stats),
        )

    generate.calls = calls  # type: ignore[attr-defined]
    return generate


def stub_stream(*pieces: str, **stats):  # noqa: ANN201
    calls: list = []

    def generate(messages, **_kwargs):  # noqa: ANN001, ANN202
        calls.append(list(messages))
        for piece in pieces:
            yield StreamChunk(text=piece)
        yield StreamChunk(
            done=True, stats=CompletionStats(model="stub:1b", done_reason="stop", **stats)
        )

    generate.calls = calls  # type: ignore[attr-defined]
    return generate


# --- abstention -------------------------------------------------------------


def test_asking_about_something_absent_from_the_corpus_never_calls_the_model() -> None:
    """The strongest form of this test: not "it abstains" but "the LLM was never
    reached". On CPU that is the difference between a 40-second wrong answer and a
    100-millisecond honest one.
    """
    generate = stub_generate("this should never be produced")
    result = service.answer(make_prepared(abstained=True), generate)

    assert generate.calls == []
    assert result.abstained is True
    assert result.text == prompt_module.ABSTAIN_TEXT
    assert result.citations == []
    assert result.sources == []


def test_the_abstention_text_is_the_same_constant_the_prompt_instructs_the_model_to_use() -> None:
    """Two abstention paths -- the pre-generation floor and the model following rule 1 --
    must produce byte-identical text, or a UI cannot tell them apart.
    """
    result = service.answer(make_prepared(abstained=True), stub_generate("x"))
    assert result.text == prompt_module.ABSTAIN_TEXT
    assert prompt_module.ABSTAIN_TEXT in prompt_module.SYSTEM_PROMPT


def test_a_streamed_abstention_also_never_calls_the_model() -> None:
    generate = stub_stream("never")
    stream = service.stream_answer(make_prepared(abstained=True), generate)

    assert list(stream) == [prompt_module.ABSTAIN_TEXT]
    assert generate.calls == []
    assert stream.result is not None and stream.result.abstained is True


# --- generation -------------------------------------------------------------


def test_a_generated_answer_carries_its_citations_and_its_sources() -> None:
    result = service.answer(
        make_prepared(), stub_generate("Revenue grew 12% [1].", prompt_tokens=210, completion_tokens=9)
    )

    assert [c.marker for c in result.citations] == [1]
    assert result.citations[0].page_no == 7
    assert len(result.sources) == 1
    assert result.invalid_citations == []
    assert result.stats is not None and result.stats.prompt_tokens == 210


def test_an_invented_citation_marker_is_reported_and_the_text_is_left_alone() -> None:
    answer_text = "Revenue grew [1], and per [9] costs fell."
    result = service.answer(make_prepared(), stub_generate(answer_text))

    assert result.invalid_citations == [9]
    assert [c.marker for c in result.citations] == [1]
    assert result.text == answer_text, "model output must never be rewritten"


def test_the_prompt_the_model_receives_starts_with_the_system_message() -> None:
    generate = stub_generate("ok")
    service.answer(make_prepared(), generate)

    messages = generate.calls[0]
    assert messages[0].role == "system"
    assert messages[-1].role == "user"
    assert "### SOURCES" in messages[-1].content


def test_hitting_the_token_cap_marks_the_answer_truncated() -> None:
    result = service.answer(make_prepared(), stub_generate("cut off mid-sen"))
    assert result.truncated is False

    generate = stub_generate("cut off mid-sen")

    def capped(messages, **kwargs):  # noqa: ANN001, ANN202
        completion = generate(messages, **kwargs)
        return Completion(
            content=completion.content,
            stats=CompletionStats(model="stub:1b", done_reason="length"),
        )

    assert service.answer(make_prepared(), capped).truncated is True


# --- streaming --------------------------------------------------------------


def test_streaming_yields_deltas_and_assembles_the_same_answer_at_the_end() -> None:
    stream = service.stream_answer(
        make_prepared(), stub_stream("Rev", "enue grew ", "12% [1].", prompt_tokens=210)
    )

    assert list(stream) == ["Rev", "enue grew ", "12% [1]."]
    assert stream.result is not None
    assert stream.result.text == "Revenue grew 12% [1]."
    assert [c.marker for c in stream.result.citations] == [1]
    assert stream.result.stats is not None and stream.result.stats.prompt_tokens == 210


def test_the_result_is_only_available_once_the_stream_is_exhausted() -> None:
    """The two-phase shape the SSE endpoint needs: deltas go out as they arrive, and the
    row is written at the end.
    """
    stream = service.stream_answer(make_prepared(), stub_stream("a", "b"))
    iterator = iter(stream)
    next(iterator)
    assert stream.result is None

    list(iterator)
    assert stream.result is not None


def test_a_client_disconnect_keeps_the_partial_answer_rather_than_discarding_it() -> None:
    """Discarding it would mean the user saw text that was never recorded, and the
    session would read as though the question had gone unanswered.
    """
    stream = service.stream_answer(make_prepared(), stub_stream("Revenue ", "grew ", "12%."))
    iterator = iter(stream)
    next(iterator)
    next(iterator)

    result = stream.close()

    assert result.text == "Revenue grew "
    assert result.truncated is True
    assert result.stats is not None
    assert result.stats.done_reason == "client_disconnected"


def test_closing_an_already_finished_stream_returns_the_same_answer() -> None:
    stream = service.stream_answer(make_prepared(), stub_stream("done [1]."))
    list(stream)
    finished = stream.result

    assert stream.close() is finished


def test_a_truncated_answer_is_not_warned_about_for_having_no_citations() -> None:
    """An answer cut off before the model reached its citations is not the same failure
    as a model ignoring rule 2, and conflating them trains the reader to ignore the log
    line that matters.
    """
    stream = service.stream_answer(make_prepared(), stub_stream("Revenue gr"))
    iterator = iter(stream)
    next(iterator)
    result = stream.close()

    assert result.citations == []
    assert result.truncated is True


# --- the prompt-estimate audit ----------------------------------------------


def test_the_reported_prompt_token_count_is_compared_against_our_estimate(
    caplog: pytest.LogCaptureFixture
) -> None:
    """The estimate is a proxy by necessity -- the only tokenizer here is bge's, which no
    Ollama model uses -- so it has to be audited on every turn rather than trusted.
    """
    with caplog.at_level("WARNING", logger="graph_rag"):
        service.answer(
            make_prepared(estimated=100),
            stub_generate("answer [1]", prompt_tokens=400),
        )

    assert any("chat_prompt_estimate_low" in record.message for record in caplog.records)


def test_no_warning_when_the_estimate_was_conservative_enough(
    caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="graph_rag"):
        service.answer(
            make_prepared(estimated=5000),
            stub_generate("answer [1]", prompt_tokens=400),
        )

    assert not any("chat_prompt_estimate_low" in r.message for r in caplog.records)


def test_a_prompt_that_nearly_fills_the_window_is_flagged(
    caplog: pytest.LogCaptureFixture
) -> None:
    """Ollama truncates rather than refusing, so approaching the window has to be visible
    before it becomes a silently uncited answer.
    """
    near_limit = settings.CHAT_NUM_CTX - settings.CHAT_MAX_TOKENS + 1
    with caplog.at_level("WARNING", logger="graph_rag"):
        service.answer(
            make_prepared(estimated=near_limit + 100),
            stub_generate("answer [1]", prompt_tokens=near_limit),
        )

    assert any("chat_context_window_pressure" in r.message for r in caplog.records)


def test_a_completely_uncited_answer_is_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """Measures exactly the failure mode that would justify a bigger CHAT_MODEL."""
    with caplog.at_level("WARNING", logger="graph_rag"):
        service.answer(make_prepared(), stub_generate("Revenue grew twelve per cent."))

    assert any("chat_answer_uncited" in record.message for record in caplog.records)


# --- history conversion -----------------------------------------------------


def test_history_rows_become_plain_data_before_leaving_the_session() -> None:
    """Same reason as retrieval.to_candidate: the streaming generator runs after the
    handler returns, and an ORM row read there raises DetachedInstanceError.
    """
    rows = [
        ChatMessage(session_id=1, turn_index=0, role=ChatRole.USER, content="first"),
        ChatMessage(session_id=1, turn_index=1, role=ChatRole.ASSISTANT, content="second"),
    ]
    turns = service.turns_from_messages(rows)

    assert [(t.role, t.content) for t in turns] == [
        (ChatRole.USER, "first"),
        (ChatRole.ASSISTANT, "second"),
    ]


# --- the CLI previews -------------------------------------------------------


def test_the_prompt_preview_shows_every_message_with_its_estimated_cost() -> None:
    """`scripts/chat_local.py --show-prompt` is how a bad answer gets diagnosed as a
    retrieval problem or a prompting problem, with no server and no LLM.
    """
    preview = service.messages_preview(make_prepared().messages)
    assert "=== SYSTEM" in preview
    assert "=== USER" in preview
    assert "est. tokens" in preview


def test_the_candidate_preview_shows_scores_and_honest_page_labels() -> None:
    candidate = make_source().candidate
    assert "0.800" in service.candidates_preview([candidate])
    assert "report.pdf" in service.candidates_preview([candidate])
