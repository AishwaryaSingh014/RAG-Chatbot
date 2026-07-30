"""Tier 1: candidate ranking. Hand-written vectors, no database, no model, no network.

`chat.ranking` is pure, which is what makes the most consequential behaviour of the
chatbot -- whether it answers at all, and which five chunks it answers from -- testable
in milliseconds with nothing installed.

Vectors here are constructed rather than embedded: a unit vector along one axis is
orthogonal to a unit vector along another (cosine 0), and two vectors leaning the same
way are near 1. That is all MMR and deduplication need, and it means no test in this
file loads 440 MB of encoder weights.
"""

from __future__ import annotations

import pytest

from graph_rag.chat.ranking import (
    apply_relevance_floor,
    cosine,
    deduplicate,
    distinct_documents,
    reciprocal_rank_fusion,
    select_context,
    should_abstain,
)
from graph_rag.chat.types import Candidate
from graph_rag.db.enums import PageSource
from graph_rag.db.vectors import EMBED_DIM


def make_candidate(
    chunk_id: int,
    *,
    score: float = 0.8,
    document_id: int = 1,
    chunk_index: int | None = None,
    content: str | None = None,
    filename: str = "report.pdf",
) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_id if chunk_index is None else chunk_index,
        content=content if content is not None else f"chunk {chunk_id} text",
        content_type="prose",
        heading_path="Results",
        page_no=3,
        page_source=PageSource.PROVENANCE,
        token_count=100,
        original_filename=filename,
        doc_format="pdf",
        distance=1.0 - score,
        score=score,
    )


def axis_vector(axis: int, *, magnitude: float = 1.0) -> list[float]:
    """A unit vector along one axis, so two different axes are exactly orthogonal."""
    vector = [0.0] * EMBED_DIM
    vector[axis] = magnitude
    return vector


def leaning_vector(axis: int, other: int, weight: float) -> list[float]:
    """A normalised vector between two axes, for a controllable cosine."""
    vector = [0.0] * EMBED_DIM
    vector[axis] = (1.0 - weight**2) ** 0.5
    vector[other] = weight
    return vector


# --- cosine -----------------------------------------------------------------


def test_orthogonal_unit_vectors_have_zero_cosine_similarity() -> None:
    assert cosine(axis_vector(0), axis_vector(1)) == pytest.approx(0.0)


def test_a_vector_is_maximally_similar_to_itself() -> None:
    assert cosine(axis_vector(4), axis_vector(4)) == pytest.approx(1.0)


# --- abstention -------------------------------------------------------------


def test_a_question_with_no_candidate_above_the_abstain_score_never_reaches_the_llm() -> None:
    weak = [make_candidate(1, score=0.30), make_candidate(2, score=0.28)]
    abstain, reason = should_abstain(weak, abstain_score=0.55)
    assert abstain is True
    assert reason == "below_relevance_floor"


def test_a_single_strong_candidate_is_enough_not_to_abstain() -> None:
    """Abstention reads the BEST score, not the average: one good source is a
    perfectly good basis for an answer even if the other four are noise."""
    mixed = [make_candidate(1, score=0.71), make_candidate(2, score=0.20)]
    abstain, reason = should_abstain(mixed, abstain_score=0.55)
    assert abstain is False
    assert reason is None


def test_an_empty_corpus_abstains_with_its_own_distinct_reason() -> None:
    """"nothing is indexed" and "nothing matched well enough" need different reasons,
    because the first is fixed by uploading a document and the second by rephrasing."""
    abstain, reason = should_abstain([], abstain_score=0.55)
    assert abstain is True
    assert reason == "no_indexed_chunks_matched"


# --- the relevance floor ----------------------------------------------------


def test_the_relevance_floor_drops_a_candidate_scored_far_below_the_best_one() -> None:
    candidates = [
        make_candidate(1, score=0.82),
        make_candidate(2, score=0.78),
        make_candidate(3, score=0.46),  # inside the absolute floor, outside the margin
    ]
    kept = apply_relevance_floor(candidates, min_score=0.45, margin=0.12)
    assert [c.chunk_id for c in kept] == [1, 2]


def test_the_absolute_floor_drops_a_candidate_below_it_even_within_the_margin() -> None:
    candidates = [make_candidate(1, score=0.50), make_candidate(2, score=0.42)]
    kept = apply_relevance_floor(candidates, min_score=0.45, margin=0.20)
    assert [c.chunk_id for c in kept] == [1]


def test_the_top_candidate_survives_the_floor_however_low_it_scored() -> None:
    """A question that did NOT abstain must never end up with an empty context: an
    answer grounded in a weak source beats one grounded in nothing at all.
    """
    kept = apply_relevance_floor([make_candidate(1, score=0.10)], min_score=0.45, margin=0.05)
    assert [c.chunk_id for c in kept] == [1]


def test_the_floor_returns_candidates_in_descending_score_order() -> None:
    shuffled = [
        make_candidate(3, score=0.60),
        make_candidate(1, score=0.90),
        make_candidate(2, score=0.75),
    ]
    kept = apply_relevance_floor(shuffled, min_score=0.0, margin=1.0)
    assert [c.chunk_id for c in kept] == [1, 2, 3]


# --- deduplication ----------------------------------------------------------


def test_two_chunks_with_identical_normalised_text_are_deduplicated_to_the_higher_scoring_one() -> None:
    """documents.sha256 deduplicates identical FILES, not identical SECTIONS -- the
    same policy paragraph in two different reports is a real and unhandled case.
    """
    candidates = [
        make_candidate(1, score=0.60, content="Revenue grew 12% in the north region."),
        make_candidate(2, score=0.90, content="Revenue  grew 12%\nin the north region."),
    ]
    kept, dropped = deduplicate(candidates)
    assert [c.chunk_id for c in kept] == [2]
    assert dropped == [1]


def test_case_and_whitespace_differences_alone_do_not_defeat_deduplication() -> None:
    candidates = [
        make_candidate(1, score=0.90, content="Total: 4,201 units"),
        make_candidate(2, score=0.80, content="TOTAL:   4,201    units"),
    ]
    kept, dropped = deduplicate(candidates)
    assert [c.chunk_id for c in kept] == [1]
    assert dropped == [2]


def test_near_duplicate_neighbours_created_by_the_chunk_overlap_are_deduplicated() -> None:
    """CHUNK_OVERLAP_TOKENS = 64 means adjacent prose chunks share text outright, and
    every chunk in a section carries the same heading prefix. Their embeddings are
    therefore near-identical without the text being equal, which is why the cosine
    pass exists alongside the hash pass.
    """
    candidates = [
        make_candidate(1, score=0.88, content="first half of the argument"),
        make_candidate(2, score=0.86, content="second half of the argument"),
    ]
    vectors = {1: leaning_vector(0, 1, 0.10), 2: leaning_vector(0, 1, 0.11)}
    kept, dropped = deduplicate(candidates, vectors, similarity=0.97)
    assert [c.chunk_id for c in kept] == [1]
    assert dropped == [2]


def test_genuinely_distinct_chunks_are_not_deduplicated() -> None:
    candidates = [make_candidate(1, score=0.88), make_candidate(2, score=0.86)]
    vectors = {1: axis_vector(0), 2: axis_vector(1)}
    kept, dropped = deduplicate(candidates, vectors, similarity=0.97)
    assert [c.chunk_id for c in kept] == [1, 2]
    assert dropped == []


def test_deduplication_without_vectors_still_catches_identical_text() -> None:
    """The retrieval path always supplies vectors, but the hash pass must stand alone:
    it is the half that needs no I/O at all.
    """
    candidates = [
        make_candidate(1, score=0.90, content="same"),
        make_candidate(2, score=0.80, content="same"),
    ]
    kept, _ = deduplicate(candidates, None)
    assert [c.chunk_id for c in kept] == [1]


# --- MMR and the per-document cap -------------------------------------------


@pytest.mark.parametrize("lambda_", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_mmr_keeps_the_top_hit_first_however_low_lambda_is(lambda_: float) -> None:
    """With nothing selected yet the redundancy term is zero, so the first pick is
    the relevance argmax for every lambda. Diversity must never displace the best hit.
    """
    candidates = [
        make_candidate(1, score=0.95, document_id=1),
        make_candidate(2, score=0.70, document_id=2),
        make_candidate(3, score=0.60, document_id=3),
    ]
    vectors = {1: axis_vector(0), 2: axis_vector(0), 3: axis_vector(1)}
    selected = select_context(candidates, vectors, k=2, lambda_=lambda_, per_document_cap=5)
    assert selected[0].chunk_id == 1


def test_mmr_prefers_a_slightly_weaker_chunk_from_another_document_over_a_near_duplicate() -> None:
    candidates = [
        make_candidate(1, score=0.90, document_id=1),
        make_candidate(2, score=0.88, document_id=1),  # near-identical to 1
        make_candidate(3, score=0.80, document_id=2),  # weaker but orthogonal
    ]
    vectors = {1: axis_vector(0), 2: axis_vector(0), 3: axis_vector(1)}
    selected = select_context(candidates, vectors, k=2, lambda_=0.7, per_document_cap=5)
    assert [c.chunk_id for c in selected] == [1, 3]


def test_plain_top_k_would_have_picked_the_near_duplicate_that_mmr_rejects() -> None:
    """Pins the value of the whole exercise: without MMR the second slot goes to the
    redundant chunk, and the answer has one source pretending to be two.
    """
    candidates = [
        make_candidate(1, score=0.90, document_id=1),
        make_candidate(2, score=0.88, document_id=1),
        make_candidate(3, score=0.80, document_id=2),
    ]
    vectors = {1: axis_vector(0), 2: axis_vector(0), 3: axis_vector(1)}

    top_k = select_context(candidates, vectors, k=2, lambda_=1.0, per_document_cap=5)
    diversified = select_context(candidates, vectors, k=2, lambda_=0.7, per_document_cap=5)

    assert [c.chunk_id for c in top_k] == [1, 2]
    assert [c.chunk_id for c in diversified] == [1, 3]


def test_the_per_document_cap_stops_one_section_from_filling_every_context_slot() -> None:
    """Six strong chunks from one document plus one weak chunk from another. Plain
    top-k would take all four slots from the first document; the cap forces the second
    document in, so the answer can draw on more than one source.

    k=3 rather than 4 on purpose: with two documents and a cap of 2 the pool can only
    supply 3 under the cap, and asking for 4 would exercise the relaxing pass instead
    of the cap. That case is the next test.
    """
    candidates = [make_candidate(i, score=0.9 - i * 0.01, document_id=1) for i in range(6)]
    candidates.append(make_candidate(99, score=0.50, document_id=2))

    selected = select_context(candidates, {}, k=3, lambda_=1.0, per_document_cap=2)
    assert len([c for c in selected if c.document_id == 1]) == 2
    assert 99 in {c.chunk_id for c in selected}


def test_the_cap_is_lifted_rather_than_returning_a_short_context() -> None:
    """Two documents, cap 2, asking for 4: only 3 chunks exist under the cap, so the
    fourth slot comes from the relaxing pass and exceeds the cap deliberately.

    A short context is the worse failure. The cap exists to promote diversity when
    diversity is available, not to withhold context that has nowhere else to come from.
    """
    candidates = [make_candidate(i, score=0.9 - i * 0.01, document_id=1) for i in range(6)]
    candidates.append(make_candidate(99, score=0.50, document_id=2))

    selected = select_context(candidates, {}, k=4, lambda_=1.0, per_document_cap=2)
    assert len(selected) == 4
    assert len([c for c in selected if c.document_id == 1]) == 3


def test_the_per_document_cap_relaxes_when_the_corpus_holds_only_one_document() -> None:
    """The normal state of a fresh install. Without the relaxing pass a one-document
    corpus would silently get 3 chunks of context instead of 5.
    """
    candidates = [make_candidate(i, score=0.9 - i * 0.01, document_id=1) for i in range(6)]
    selected = select_context(candidates, {}, k=5, lambda_=1.0, per_document_cap=2)
    assert len(selected) == 5


def test_the_cap_is_applied_inside_the_selection_loop_and_not_afterwards() -> None:
    """Selecting k by MMR and *then* discarding cap violations returns fewer than k.
    Asking for 3 from a two-document pool with a cap of 1 must therefore still return
    3 -- two under the cap, one from the relaxing pass -- and never 2.
    """
    candidates = [
        make_candidate(1, score=0.90, document_id=1),
        make_candidate(2, score=0.85, document_id=1),
        make_candidate(3, score=0.80, document_id=2),
    ]
    selected = select_context(candidates, {}, k=3, lambda_=1.0, per_document_cap=1)
    assert len(selected) == 3
    assert {c.chunk_id for c in selected} == {1, 2, 3}


def test_selection_is_deterministic_when_two_candidates_score_identically() -> None:
    """Without a tie-break the same question returns different citations on different
    runs, which makes every answer unreproducible.
    """
    candidates = [
        make_candidate(7, score=0.80, document_id=1),
        make_candidate(3, score=0.80, document_id=2),
    ]
    first = select_context(candidates, {}, k=1, lambda_=1.0, per_document_cap=5)
    second = select_context(list(reversed(candidates)), {}, k=1, lambda_=1.0, per_document_cap=5)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second] == [3]


def test_a_candidate_with_no_stored_vector_is_ranked_on_relevance_rather_than_dropped() -> None:
    """A chunk row whose vector is missing is a bookkeeping gap, not evidence that the
    chunk is irrelevant. Failing open is the right default.
    """
    candidates = [make_candidate(1, score=0.90), make_candidate(2, score=0.85)]
    selected = select_context(candidates, {}, k=2, lambda_=0.7, per_document_cap=5)
    assert [c.chunk_id for c in selected] == [1, 2]


def test_asking_for_more_context_than_exists_returns_everything_available() -> None:
    selected = select_context([make_candidate(1)], {}, k=5, lambda_=0.7, per_document_cap=5)
    assert len(selected) == 1


def test_selecting_from_an_empty_candidate_list_returns_nothing_rather_than_raising() -> None:
    assert select_context([], {}, k=5) == []


# --- reciprocal rank fusion -------------------------------------------------


def test_reciprocal_rank_fusion_ranks_a_chunk_found_by_both_queries_above_one_found_by_either() -> None:
    raw = [make_candidate(1, score=0.90), make_candidate(2, score=0.85)]
    condensed = [make_candidate(3, score=0.88), make_candidate(2, score=0.80)]

    fused = reciprocal_rank_fusion([raw, condensed])
    assert fused[0].chunk_id == 2, "found by both queries, so it should lead"


def test_fusion_keeps_the_best_distance_for_each_chunk_so_the_relevance_floor_still_applies() -> None:
    """The subtle one. RRF produces an ordering and discards scores, but the floor and
    MMR both read `score`. Returning a fused pseudo-score (which lives near 1/60)
    would silently make every question abstain.
    """
    raw = [make_candidate(2, score=0.85)]
    condensed = [make_candidate(2, score=0.40)]

    fused = reciprocal_rank_fusion([raw, condensed])
    assert len(fused) == 1
    assert fused[0].score == pytest.approx(0.85)

    abstain, _ = should_abstain(fused, abstain_score=0.55)
    assert abstain is False


def test_fusion_of_a_single_result_set_preserves_its_order() -> None:
    single = [make_candidate(5, score=0.9), make_candidate(6, score=0.8)]
    assert [c.chunk_id for c in reciprocal_rank_fusion([single])] == [5, 6]


def test_fusion_deduplicates_a_chunk_that_appears_in_both_result_sets() -> None:
    fused = reciprocal_rank_fusion([[make_candidate(1)], [make_candidate(1)]])
    assert len(fused) == 1


def test_fusion_of_nothing_returns_nothing() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


# --- observability ----------------------------------------------------------


def test_distinct_documents_counts_sources_and_not_chunks() -> None:
    """The observable for whether the diversity machinery is doing anything; logged on
    every turn so CHAT_MMR_LAMBDA can be tuned against real data.
    """
    candidates = [
        make_candidate(1, document_id=1),
        make_candidate(2, document_id=1),
        make_candidate(3, document_id=2),
    ]
    assert distinct_documents(candidates) == 2
