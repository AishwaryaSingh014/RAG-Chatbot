"""Tier 1: citation markers. Pure string work -- no database, no model, no network.

The rule this file pins down: citations are the markers the model emitted, filtered
against the closed set we offered. Not "everything we retrieved", which cannot be wrong
and therefore cannot be informative; and never by rewriting the model's text, which
would make the stored answer differ from what the model actually said.
"""

from __future__ import annotations

from graph_rag.chat.citations import (
    map_citations,
    parse_citation_markers,
    source_snapshots,
    strip_citation_markers,
)
from graph_rag.chat.types import Candidate, Source
from graph_rag.db.enums import PageSource


def make_source(marker: int, *, chunk_id: int | None = None, page: int | None = 7) -> Source:
    chunk_id = marker * 10 if chunk_id is None else chunk_id
    return Source(
        marker=marker,
        candidate=Candidate(
            chunk_id=chunk_id,
            document_id=marker,
            chunk_index=0,
            content=f"body of source {marker}",
            content_type="prose",
            heading_path=f"Section {marker}",
            page_no=page,
            page_source=PageSource.PROVENANCE if page else PageSource.UNKNOWN,
            token_count=40,
            original_filename=f"doc{marker}.pdf",
            doc_format="pdf",
            distance=0.2,
            score=0.8,
        ),
    )


# --- parsing ----------------------------------------------------------------


def test_a_marker_maps_to_the_chunk_and_page_it_was_numbered_from() -> None:
    sources = [make_source(1), make_source(2)]
    citations, invalid = map_citations("Revenue rose [2].", sources)

    assert invalid == []
    assert len(citations) == 1
    assert citations[0].marker == 2
    assert citations[0].chunk_id == 20
    assert citations[0].page_no == 7
    assert citations[0].original_filename == "doc2.pdf"


def test_repeated_markers_produce_one_citation_each_in_order_of_first_appearance() -> None:
    """Order is reading order, not retrieval-rank order, so the numbering in the prose
    and the numbering in the citation list agree for the reader.
    """
    sources = [make_source(1), make_source(2), make_source(3)]
    citations, _ = map_citations("First [3], then [1], then [3] again.", sources)
    assert [c.marker for c in citations] == [3, 1]


def test_a_grouped_marker_like_one_comma_three_becomes_two_citations() -> None:
    sources = [make_source(1), make_source(2), make_source(3)]
    citations, _ = map_citations("Both agree [1, 3].", sources)
    assert [c.marker for c in citations] == [1, 3]


def test_adjacent_markers_are_parsed_as_two_citations() -> None:
    sources = [make_source(1), make_source(2)]
    citations, _ = map_citations("Both agree [1][2].", sources)
    assert [c.marker for c in citations] == [1, 2]


def test_a_four_digit_bracketed_year_does_not_become_a_citation() -> None:
    """Documents are full of bracketed years and bracketed reference numbers. The
    two-digit bound loses nothing real, because the context never has 100 sources.
    """
    assert parse_citation_markers("Published [2024] and revised [1998].") == []


def test_a_bracketed_non_number_is_not_a_citation() -> None:
    assert parse_citation_markers("See [table 1] and [Fig. 2].") == []


# --- validation -------------------------------------------------------------


def test_a_marker_the_prompt_never_offered_is_reported_invalid_and_is_not_a_citation() -> None:
    sources = [make_source(1), make_source(2)]
    citations, invalid = map_citations("As shown in [7].", sources)
    assert invalid == [7]
    assert citations == []


def test_the_answer_text_is_returned_exactly_as_the_model_produced_it() -> None:
    """Rewriting model output is its own bug class: a bracketed number that was never
    meant as a citation gets mangled, and the stored text stops matching what was said.
    """
    answer = "Revenue rose [1] and, oddly, [42]."
    citations, invalid = map_citations(answer, [make_source(1)])
    assert invalid == [42]
    # map_citations returns no new text at all -- the caller keeps the original.
    assert [c.marker for c in citations] == [1]


def test_an_answer_with_no_markers_still_returns_the_sources_that_were_retrieved() -> None:
    """A model that ignores rule 2 must degrade to "here is what I looked at", not to
    an empty result.
    """
    sources = [make_source(1), make_source(2)]
    citations, invalid = map_citations("Revenue rose sharply.", sources)
    assert citations == []
    assert invalid == []

    snapshots = source_snapshots(sources, citations)
    assert len(snapshots) == 2
    assert all(snapshot["cited"] is False for snapshot in snapshots)


# --- history hygiene --------------------------------------------------------


def test_citation_markers_are_stripped_from_historical_answers() -> None:
    """Numbering is per-turn. A stale [2] in history invites the model to reuse a
    number that now points at a different chunk, producing a confidently wrong citation
    that nothing downstream can detect.
    """
    assert strip_citation_markers("Revenue rose [1] and costs fell [2].") == (
        "Revenue rose and costs fell."
    )


def test_stripping_markers_leaves_ordinary_brackets_alone() -> None:
    assert strip_citation_markers("See table [A] from [2024].") == "See table [A] from [2024]."


# --- the persisted snapshot -------------------------------------------------


def test_the_snapshot_records_which_sources_the_model_actually_cited() -> None:
    """One list with a `cited` flag rather than two lists, which is what makes "how
    often is the top-ranked source the cited one?" a query rather than a project.
    """
    sources = [make_source(1), make_source(2)]
    citations, _ = map_citations("Only the second one matters [2].", sources)
    snapshots = source_snapshots(sources, citations)

    assert [(s["marker"], s["cited"]) for s in snapshots] == [(1, False), (2, True)]


def test_the_snapshot_denormalises_the_filename_so_it_survives_a_reindex() -> None:
    """chunk_id is not a foreign key: reindexing a document deletes and recreates its
    chunk rows. Without the copied filename, heading and page, every past citation
    would become a blank row after a reindex.
    """
    snapshot = source_snapshots([make_source(1)], [])[0]
    assert snapshot["original_filename"] == "doc1.pdf"
    assert snapshot["heading_path"] == "Section 1"
    assert snapshot["page_no"] == 7
    assert snapshot["page_source"] == "provenance"
