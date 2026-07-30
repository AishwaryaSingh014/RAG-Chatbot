"""Tier 1: the follow-up heuristic. Tokenizer only, no database, no LLM.

The gate is deliberately biased toward firing, and these tests encode that asymmetry
rather than treating it as sloppiness: a false positive costs a slightly diluted
embedding that fusion then repairs, while a false negative costs a retrieval that cannot
possibly find the right chunks.
"""

from __future__ import annotations

import pytest

from graph_rag.chat.query_rewrite import (
    build_retrieval_query,
    condense,
    looks_like_a_followup,
)
from graph_rag.chat.types import Turn
from graph_rag.db.enums import ChatRole
from graph_rag.indexing.embeddings import CONTENT_TOKEN_BUDGET, count_content_tokens

HISTORY = [
    Turn(ChatRole.USER, "what were the revenue figures for the north region in 2024?"),
    Turn(ChatRole.ASSISTANT, "Revenue in the north region grew 12% to 4.2M [1]."),
]


# --- the gate ---------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "and the south region?",
        "what about the south?",
        "why?",
        "how about costs",
        "so was that good",
        "ok and margins",
    ],
)
def test_a_short_anaphoric_followup_is_recognised_as_needing_context(question: str) -> None:
    needs, reason = looks_like_a_followup(question, HISTORY)
    assert needs is True
    assert reason


def test_a_long_self_contained_question_is_left_alone() -> None:
    question = (
        "which regional distribution centres reported an increase in outbound "
        "shipping costs during the final quarter of the financial year"
    )
    needs, reason = looks_like_a_followup(question, HISTORY)
    assert needs is False
    assert reason is None


def test_a_long_question_containing_a_pronoun_is_still_treated_as_a_followup() -> None:
    """The anaphor check runs independently of length: "did that trend continue into the
    following financial year for the same set of distribution centres" is long but
    meaningless without the prior turn.
    """
    question = (
        "did that trend continue into the following financial year for the same set "
        "of regional distribution centres"
    )
    needs, reason = looks_like_a_followup(question, HISTORY)
    assert needs is True
    assert reason is not None and reason.startswith("anaphor:")


def test_the_first_turn_is_never_rewritten_because_there_is_no_history() -> None:
    needs, reason = looks_like_a_followup("and the south region?", [])
    assert needs is False
    assert reason is None


def test_a_history_of_only_assistant_turns_does_not_trigger_the_gate() -> None:
    """There is nothing to condense from: the gate needs a previous USER turn, because
    an assistant answer is long, already contains retrieved text, and would swamp the
    question's own semantics.
    """
    assistant_only = [Turn(ChatRole.ASSISTANT, "Hello, ask me about your documents.")]
    needs, _ = looks_like_a_followup("and the south?", assistant_only)
    assert needs is False


def test_an_empty_question_does_not_trigger_the_gate() -> None:
    assert looks_like_a_followup("   ", HISTORY) == (False, None)


def test_the_gate_reports_why_it_fired_so_a_misfire_can_be_diagnosed() -> None:
    """The reason goes into the `chat_query_condensed` log line. Without it, a gate that
    fires on the wrong question can only be guessed at.
    """
    _, short = looks_like_a_followup("and margins?", HISTORY)
    assert short == "short_question"

    _, anaphor = looks_like_a_followup(
        "did they also report an increase in the cost of outbound freight last year",
        HISTORY,
    )
    assert anaphor is not None and anaphor.startswith("anaphor:")


# --- condensing -------------------------------------------------------------


def test_the_condensed_query_carries_the_previous_user_turn_and_not_the_previous_answer() -> None:
    condensed = condense("and the south region?", HISTORY)
    assert "north region" in condensed, "the previous question's topic must be carried"
    assert "and the south region?" in condensed
    assert "4.2M" not in condensed, "the previous ANSWER must not be carried"


def test_the_condensed_query_ends_with_the_current_question() -> None:
    """Order matters for a bag-of-semantics encoder only mildly, but it matters for
    truncation: the current question is the part that must survive.
    """
    assert condense("and margins?", HISTORY).endswith("and margins?")


def test_the_condensed_query_is_truncated_to_the_embedding_model_window() -> None:
    """Anything past bge's window is silently dropped by the encoder, so the older text
    is what gets cut rather than the question.
    """
    long_history = [Turn(ChatRole.USER, "topic " * 2000)]
    condensed = condense("and the south region?", long_history)
    assert count_content_tokens(condensed) <= CONTENT_TOKEN_BUDGET
    assert condensed.endswith("and the south region?")


def test_a_question_that_alone_fills_the_window_is_returned_unchanged() -> None:
    huge = "word " * 2000
    assert condense(huge, HISTORY) == huge.strip()


def test_condensing_with_no_previous_user_turn_returns_the_question_unchanged() -> None:
    assert condense("and the south?", []) == "and the south?"


# --- the assembled query ----------------------------------------------------


def test_the_raw_question_is_still_searched_so_concatenation_cannot_dilute_it() -> None:
    """The safety net for the whole cheap-heuristic approach: a short but self-contained
    question ("what is the refund window?" -- five words, so the gate fires) must not be
    dragged off-topic by an unrelated previous turn.
    """
    query = build_retrieval_query("what is the refund window?", HISTORY)
    assert query.condensed is True
    assert query.also_search == "what is the refund window?"
    assert "north region" in query.primary


def test_a_first_turn_query_has_nothing_to_fuse() -> None:
    query = build_retrieval_query("what were the revenue figures?", [])
    assert query.condensed is False
    assert query.also_search is None
    assert query.primary == "what were the revenue figures?"


def test_a_self_contained_followup_is_embedded_as_typed() -> None:
    question = (
        "which regional distribution centres reported an increase in outbound "
        "shipping costs during the final quarter"
    )
    query = build_retrieval_query(question, HISTORY)
    assert query.primary == question
    assert query.condensed is False


def test_turning_the_mode_off_disables_condensing_entirely() -> None:
    query = build_retrieval_query("and the south region?", HISTORY, mode="off")
    assert query.primary == "and the south region?"
    assert query.condensed is False
    assert query.also_search is None


def test_the_query_records_the_gate_reason_for_the_log_line() -> None:
    query = build_retrieval_query("and the south region?", HISTORY)
    assert query.gate_reason == "short_question"


def test_whitespace_around_a_question_never_reaches_the_encoder() -> None:
    query = build_retrieval_query("  what happened to revenue?  \n", [])
    assert query.primary == "what happened to revenue?"
