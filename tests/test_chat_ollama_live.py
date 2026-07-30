"""Tier 3: a real Ollama. Marked `slow` AND `llm`, and skipped when there is no server.

Carrying `slow` as well as `llm` means the documented commands keep their documented
meanings with no change to CLAUDE.md: `pytest -m "not slow"` is still tiers 1-2, and a
plain `pytest` -- documented as "everything" -- *skips* rather than fails on a machine with
no Ollama, which is the state of a fresh checkout.

The reason this file exists is one test: **`test_the_reported_prompt_token_count_stays_
inside_the_configured_context_window`**. Everything else in the design is verified against
canned bytes, but `num_ctx` cannot be. Ollama silently truncates an over-long prompt rather
than refusing it, so the only proof that our token estimate is conservative enough is
`prompt_eval_count` coming back from a real model on a deliberately maximal prompt.

The generation assertions are deliberately weak. A 3B model's exact wording is not a
contract, so they check structure -- did it cite something real, did it abstain when told
to -- rather than content. A test that asserts on generated prose is a test that fails on
the next model.
"""

from __future__ import annotations

import pytest

from graph_rag.chat import ollama_client, prompt as prompt_module, service
from graph_rag.chat.types import Candidate, Prepared, RetrievalQuery, Source
from graph_rag.config import settings
from graph_rag.db.enums import PageSource


def _ollama_ready() -> bool:
    """Probed at collection time with a short timeout. Instant when nothing is listening."""
    try:
        report = ollama_client.health(timeout_s=1.0)
    except Exception:  # noqa: BLE001
        return False
    return bool(report.get("reachable") and report.get("model_available"))


pytestmark = [
    pytest.mark.slow,
    pytest.mark.llm,
    pytest.mark.skipif(
        not _ollama_ready(),
        reason=(
            f"no Ollama at {settings.OLLAMA_URL} with {settings.CHAT_MODEL} pulled. "
            f"Install from https://ollama.com then: ollama pull {settings.CHAT_MODEL}"
        ),
    ),
]


def make_source(marker: int, content: str, *, filename: str = "report.pdf") -> Source:
    return Source(
        marker=marker,
        candidate=Candidate(
            chunk_id=marker,
            document_id=1,
            chunk_index=marker,
            content=content,
            content_type="prose",
            heading_path="Results > Regional breakdown",
            page_no=7,
            page_source=PageSource.PROVENANCE,
            token_count=len(content.split()),
            original_filename=filename,
            doc_format="pdf",
            distance=0.15,
            score=0.85,
        ),
    )


def make_prepared(question: str, sources: list[Source]) -> Prepared:
    messages = prompt_module.build_messages(question, sources, [])
    return Prepared(
        question=question,
        query=RetrievalQuery(primary=question),
        messages=messages,
        sources=sources,
        history=[],
        top_score=0.85,
        abstained=False,
        estimated_prompt_tokens=prompt_module.count_marker_tokens(messages),
    )


# --- the num_ctx verification: the reason this file exists -------------------


def test_the_reported_prompt_token_count_stays_inside_the_configured_context_window() -> None:
    """The one claim in this design that canned bytes cannot verify.

    A deliberately maximal prompt -- CHAT_CONTEXT_CHUNKS full-size chunks -- must come back
    with `prompt_eval_count` inside `CHAT_NUM_CTX - CHAT_MAX_TOKENS`. If it does not, our
    estimator is optimistic and Ollama has silently trimmed the prompt, which is the
    failure that produces a fluent uncited answer with nothing in the logs.
    """
    # ~2200 characters is a full 510-content-token bge chunk.
    filler = "The regional breakdown shows sustained growth across every market. " * 33
    sources = [make_source(i + 1, f"{filler} Section {i}.") for i in range(settings.CHAT_CONTEXT_CHUNKS)]
    prepared = make_prepared("summarise the regional breakdown", sources)

    answer = service.answer(prepared, ollama_client.complete)

    assert answer.stats is not None
    reported = answer.stats.prompt_tokens
    assert reported is not None, "Ollama must report prompt_eval_count"

    ceiling = settings.CHAT_NUM_CTX - settings.CHAT_MAX_TOKENS
    assert reported < ceiling, (
        f"the prompt was {reported} tokens against a {ceiling}-token ceiling "
        f"(num_ctx={settings.CHAT_NUM_CTX}); Ollama will have truncated it silently"
    )


def test_our_token_estimate_is_at_least_as_large_as_the_model_reports() -> None:
    """The estimator is biased high on purpose, because being UNDER is what causes the
    truncation. This is the measurement that says whether the bias is real -- the only
    tokenizer available to us is bge's, which no Ollama model uses.

    A failure here is informative rather than fatal: it means `_CHARS_PER_TOKEN` needs
    lowering for this model family.
    """
    sources = [make_source(1, "Revenue in the north region grew 12% year on year.")]
    prepared = make_prepared("what happened to revenue?", sources)

    answer = service.answer(prepared, ollama_client.complete)

    assert answer.stats is not None and answer.stats.prompt_tokens is not None
    assert prepared.estimated_prompt_tokens >= answer.stats.prompt_tokens, (
        f"estimate {prepared.estimated_prompt_tokens} < reported "
        f"{answer.stats.prompt_tokens}: lower _CHARS_PER_TOKEN in chat/prompt.py"
    )


# --- generation, asserted structurally --------------------------------------


def test_a_live_model_answers_from_the_context_and_cites_a_real_source() -> None:
    """Structure, not wording: a citation that maps to a source we actually offered."""
    sources = [
        make_source(1, "Revenue in the NORTH region grew 12% to 4.2M in 2024."),
        make_source(2, "Revenue in the SOUTH region fell 3% to 1.1M in 2024."),
    ]
    prepared = make_prepared("what happened to revenue in the north region?", sources)

    answer = service.answer(prepared, ollama_client.complete)

    assert answer.text.strip()
    assert answer.abstained is False
    assert answer.invalid_citations == [], "every marker must map to an offered source"
    assert answer.citations, "the model cited nothing -- try a larger CHAT_MODEL"
    assert all(1 <= c.marker <= len(sources) for c in answer.citations)


def test_a_question_the_context_cannot_answer_produces_the_abstention_sentence() -> None:
    """The in-prompt abstention path, as opposed to the pre-generation relevance floor.
    Both must yield the same constant, or a UI cannot tell an honest refusal apart.

    Deliberately lenient: a small model may add a sentence around the phrase.
    """
    sources = [make_source(1, "The cafeteria menu for Tuesday features a lentil soup.")]
    prepared = make_prepared("what was the total revenue in the north region?", sources)

    answer = service.answer(prepared, ollama_client.complete)

    lowered = answer.text.casefold()
    assert "don't know" in lowered or "do not know" in lowered, (
        f"expected an abstention, got: {answer.text[:200]!r}"
    )


def test_streaming_and_non_streaming_return_the_same_shape_of_result() -> None:
    """Not the same text -- sampling makes that untrue even at temperature 0.1 -- but the
    same fields populated, so the two endpoints cannot drift apart.
    """
    sources = [make_source(1, "Revenue in the north region grew 12% to 4.2M.")]
    prepared = make_prepared("what happened to revenue?", sources)

    blocking = service.answer(prepared, ollama_client.complete)

    stream = service.stream_answer(prepared, ollama_client.stream)
    deltas = list(stream)
    streamed = stream.result

    assert streamed is not None
    assert "".join(deltas) == streamed.text
    assert streamed.text.strip()
    assert (streamed.stats is None) == (blocking.stats is None)
    assert streamed.stats is not None and streamed.stats.prompt_tokens is not None
    assert streamed.abstained is blocking.abstained


def test_the_stream_yields_more_than_one_chunk_so_it_really_is_incremental() -> None:
    """If the server buffered and sent one frame, streaming would be pointless -- and on a
    CPU model it is the difference between usable and apparently broken.
    """
    sources = [make_source(1, "Revenue in the north region grew 12% to 4.2M in 2024.")]
    prepared = make_prepared(
        "describe the revenue change in two or three sentences", sources
    )

    stream = service.stream_answer(prepared, ollama_client.stream)
    assert len(list(stream)) > 1


# --- health against a real server -------------------------------------------


def test_health_reports_the_real_servers_version_and_context_length() -> None:
    report = ollama_client.health()

    assert report["reachable"] is True
    assert report["version"]
    assert report["model_available"] is True
    assert settings.CHAT_MODEL in " ".join(report["models_present"])


def test_the_configured_context_window_does_not_exceed_the_models_own() -> None:
    """The mirror image of silent truncation: asking for more context than the model was
    trained for degrades quality with nothing reporting it.
    """
    report = ollama_client.health()
    if report["model_context_length"] is None:
        pytest.skip("this model does not report its context length via /api/show")

    assert report["num_ctx_exceeds_model"] is False, (
        f"CHAT_NUM_CTX={settings.CHAT_NUM_CTX} exceeds the model's "
        f"{report['model_context_length']}-token window"
    )
