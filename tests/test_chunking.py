"""Tier 1: chunking. Loads the tokenizer (~200ms) but never the encoder weights.

That is the point of `get_tokenizer()` being separate from `get_model()`: chunk sizes
are measured with the same tokenizer the encoder uses, but these tests do not pay for
440 MB of weights. The assertions inside `get_model()` are what make the shortcut safe.

`docling.json` inputs here are hand-written minimal dicts. Chunking consumes a plain
dict through `parsing.provenance`, so nothing in this file imports docling.

Named for the POC defects each one pins down.
"""

from __future__ import annotations

import pytest

from graph_rag.db.enums import ChunkContentType, PageSource
from graph_rag.indexing.chunking import (
    HEADING_SEPARATOR,
    chunk_document,
)
from graph_rag.indexing.embeddings import (
    CONTENT_TOKEN_BUDGET,
    MAX_SEQ_TOKENS,
    count_content_tokens,
    count_tokens,
)

TABLE = "| region | docs |\n| --- | --- |\n| north | 1204 |\n| south | 980 |"


def make_docling(items: list[dict]) -> dict:
    """A minimal DoclingDocument dict: body children referencing texts/tables.

    `items` entries are {"kind": "text"|"table", "text": ..., "page": ..., "label": ...}.
    """
    texts: list[dict] = []
    tables: list[dict] = []
    children: list[dict] = []

    for item in items:
        page = item.get("page")
        prov = (
            [{"page_no": page, "bbox": {"l": 0, "t": 0, "r": 10, "b": 10}, "charspan": [0, 1]}]
            if page is not None
            else []
        )
        if item["kind"] == "table":
            ref = f"#/tables/{len(tables)}"
            tables.append(
                {
                    "self_ref": ref,
                    "label": "table",
                    "prov": prov,
                    "data": {"num_rows": 3, "num_cols": 2, "table_cells": []},
                }
            )
        else:
            ref = f"#/texts/{len(texts)}"
            texts.append(
                {
                    "self_ref": ref,
                    "label": item.get("label", "text"),
                    "text": item.get("text", ""),
                    "prov": prov,
                }
            )
        children.append({"$ref": ref})

    return {
        "schema_name": "DoclingDocument",
        "version": "1.7.0",
        "name": "test",
        "body": {"self_ref": "#/body", "children": children},
        "groups": [],
        "texts": texts,
        "tables": tables,
        "pictures": [],
        "pages": {"1": {"page_no": 1, "size": {"width": 595, "height": 842}}},
    }


EMPTY_DOCLING = make_docling([])


# --- prose and tables -------------------------------------------------------


def test_splits_prose_and_keeps_tables_whole() -> None:
    markdown = f"# Report\n\n## Results\n\nSome prose here.\n\n{TABLE}\n\nMore prose.\n"
    result = chunk_document(markdown, EMPTY_DOCLING)

    tables = [c for c in result.chunks if c.content_type is ChunkContentType.TABLE]
    assert len(tables) == 1
    # Every row present, in one chunk, uncut.
    assert "north" in tables[0].content
    assert "south" in tables[0].content
    assert TABLE in tables[0].content


def test_never_emits_a_table_twice() -> None:
    """The POC wrote tables inline in the markdown AND as separate `_table_N.md` files
    which it indexed as their own chunks, so every table competed with itself.
    """
    markdown = f"## Results\n\nIntro.\n\n{TABLE}\n\nOutro.\n"
    result = chunk_document(markdown, EMPTY_DOCLING)

    occurrences = sum(1 for chunk in result.chunks if "north | 1204" in chunk.content)
    assert occurrences == 1, "table content must appear in exactly one chunk"

    # And no prose chunk may contain a table row.
    for chunk in result.chunks:
        if chunk.content_type is ChunkContentType.PROSE:
            assert "| north" not in chunk.content


def test_preserves_positional_order_of_prose_and_tables() -> None:
    """The POC appended all table chunks after all prose chunks, so a table lost its
    adjacency to the sentence that introduced it.
    """
    markdown = (
        "## Section\n\nFirst prose paragraph.\n\n"
        f"{TABLE}\n\n"
        "Second prose paragraph.\n\n"
        f"{TABLE}\n\n"
        "Third prose paragraph.\n"
    )
    result = chunk_document(markdown, EMPTY_DOCLING)

    sequence = [chunk.content_type for chunk in result.chunks]
    assert sequence == [
        ChunkContentType.PROSE,
        ChunkContentType.TABLE,
        ChunkContentType.PROSE,
        ChunkContentType.TABLE,
        ChunkContentType.PROSE,
    ]

    # chunk_index is gapless and starts at 0.
    assert [chunk.chunk_index for chunk in result.chunks] == list(range(len(result.chunks)))


def test_a_pipe_table_in_a_code_fence_stays_in_the_prose_chunk() -> None:
    markdown = (
        "## Example\n\nBefore.\n\n"
        "```text\n| not | a |\n| --- | --- |\n| x | y |\n```\n\n"
        "After.\n"
    )
    result = chunk_document(markdown, EMPTY_DOCLING)
    assert all(c.content_type is ChunkContentType.PROSE for c in result.chunks)
    assert any("| not | a |" in chunk.content for chunk in result.chunks)


# --- heading paths ----------------------------------------------------------


def test_prepends_the_heading_path_from_markdown_headers() -> None:
    """The context the POC never attached. "the mean was 4.2" is nearly useless alone
    and quite useful as "Results > Cohort A > Baseline -- the mean was 4.2".
    """
    markdown = "# Report\n\n## Results\n\n### Cohort A\n\nThe mean was 4.2.\n"
    result = chunk_document(markdown, EMPTY_DOCLING)

    chunk = result.chunks[-1]
    assert chunk.heading_path == f"Report{HEADING_SEPARATOR}Results{HEADING_SEPARATOR}Cohort A"
    assert chunk.heading_level == 3
    assert chunk.content.startswith(chunk.heading_path)
    # `body` excludes the prefix, so provenance matching does not match the heading.
    assert chunk.body == "The mean was 4.2."


def test_heading_path_follows_declared_order_not_dict_order() -> None:
    markdown = "# One\n\n## Two\n\nBody text here.\n"
    result = chunk_document(markdown, EMPTY_DOCLING)
    assert result.chunks[-1].heading_path == f"One{HEADING_SEPARATOR}Two"


def test_a_chunk_never_crosses_a_section_boundary() -> None:
    markdown = (
        "## Alpha\n\n" + "alpha content. " * 20 + "\n\n"
        "## Beta\n\n" + "beta content. " * 20 + "\n"
    )
    result = chunk_document(markdown, EMPTY_DOCLING)
    for chunk in result.chunks:
        assert not ("alpha content" in chunk.body and "beta content" in chunk.body)


def test_a_document_with_no_headings_still_chunks() -> None:
    result = chunk_document("Just prose, no headings at all.\n", EMPTY_DOCLING)
    assert len(result.chunks) == 1
    assert result.chunks[0].heading_path is None
    assert result.chunks[0].heading_level is None
    assert result.chunks[0].content == "Just prose, no headings at all."


# --- token budget -----------------------------------------------------------


def test_every_prose_chunk_fits_the_model_window_including_its_prefix() -> None:
    """The subtle one. The prefix is added AFTER splitting, so a budget that ignores it
    produces chunks of `budget + prefix` tokens which bge then truncates.
    """
    long_heading = "Introduction and Detailed Methodological Considerations"
    body = "This sentence exists to consume tokens. " * 400
    markdown = f"# {long_heading}\n\n## {long_heading} Continued\n\n{body}\n"

    result = chunk_document(markdown, EMPTY_DOCLING)
    assert len(result.chunks) > 1, "expected the body to be split"

    for chunk in result.chunks:
        if chunk.content_type is ChunkContentType.PROSE:
            assert chunk.token_count <= MAX_SEQ_TOKENS, (
                f"chunk {chunk.chunk_index} is {chunk.token_count} model-input tokens, "
                f"over the {MAX_SEQ_TOKENS} window"
            )


def test_token_count_is_the_model_input_count_including_special_tokens() -> None:
    """The stored number must be the one that decides truncation, so it includes
    [CLS]/[SEP] -- which is NOT what LangChain's own length function measures.
    """
    result = chunk_document("## S\n\nA short body.\n", EMPTY_DOCLING)
    chunk = result.chunks[0]
    assert chunk.token_count == count_tokens(chunk.content)
    assert chunk.token_count == count_content_tokens(chunk.content) + 2


def test_always_sets_a_positive_token_count_and_char_count() -> None:
    """The POC had a token_count column and never populated it; it was NULL for the
    life of the project. The database now rejects a missing value, and this catches a
    zero before it gets there.
    """
    markdown = f"## S\n\nProse.\n\n{TABLE}\n\nMore.\n"
    result = chunk_document(markdown, EMPTY_DOCLING)
    assert result.chunks
    for chunk in result.chunks:
        assert chunk.token_count > 0
        assert chunk.char_count > 0
        assert chunk.char_count == len(chunk.content)


def test_the_content_budget_leaves_room_for_the_special_tokens() -> None:
    assert CONTENT_TOKEN_BUDGET == MAX_SEQ_TOKENS - 2


# --- empty and degenerate input ---------------------------------------------


@pytest.mark.parametrize("markdown", ["", "   ", "\n\n\n", "\t\n"])
def test_whitespace_only_markdown_produces_no_chunks(markdown: str) -> None:
    """Zero chunks is not a silent success -- the handler turns it into a SKIPPED job
    with EMPTY_DOCUMENT rather than a SUCCEEDED job with nothing to retrieve.
    """
    result = chunk_document(markdown, EMPTY_DOCLING)
    assert result.chunks == ()


def test_a_heading_with_no_body_produces_no_empty_chunk() -> None:
    result = chunk_document("## Heading With No Body\n", EMPTY_DOCLING)
    assert all(chunk.body.strip() for chunk in result.chunks)


# --- oversized tables -------------------------------------------------------


def test_flags_an_oversized_table_without_splitting_it() -> None:
    """A wide table stays one chunk, per the design -- but it is counted and logged, so
    "do we need row-wise table splitting?" is answerable from the data.
    """
    rows = "\n".join(f"| region{i} | {i * 137} | some padding text |" for i in range(400))
    big_table = f"| a | b | c |\n| --- | --- | --- |\n{rows}"
    markdown = f"## Wide\n\n{big_table}\n"

    result = chunk_document(markdown, EMPTY_DOCLING)
    tables = [c for c in result.chunks if c.content_type is ChunkContentType.TABLE]

    assert len(tables) == 1, "an oversized table must not be split"
    assert tables[0].token_count > MAX_SEQ_TOKENS
    assert tables[0].is_oversized
    assert result.oversized_table_count == 1


def test_result_counts_tables() -> None:
    markdown = f"## S\n\ntext\n\n{TABLE}\n\ntext\n\n{TABLE}\n"
    result = chunk_document(markdown, EMPTY_DOCLING)
    assert result.table_chunk_count == 2
    assert result.oversized_table_count == 0


# --- page provenance --------------------------------------------------------


def test_resolves_a_prose_page_number_from_docling_prov() -> None:
    """The POC could not do this at all: it discarded the DoclingDocument and kept only
    Markdown, so `prov` -- the only page-number source -- was gone.
    """
    body = "Median ingestion latency fell to four point two seconds."
    docling = make_docling(
        [
            {"kind": "text", "label": "section_header", "text": "Results", "page": 3},
            {"kind": "text", "text": body, "page": 3},
        ]
    )
    result = chunk_document(f"## Results\n\n{body}\n", docling)

    chunk = result.chunks[-1]
    assert chunk.page_no == 3
    assert chunk.page_source is PageSource.PROVENANCE
    assert chunk.bbox is not None


def test_maps_the_nth_markdown_table_to_the_nth_docling_table(
) -> None:
    docling = make_docling(
        [
            {"kind": "text", "text": "intro", "page": 1},
            {"kind": "table", "page": 5},
            {"kind": "text", "text": "middle", "page": 6},
            {"kind": "table", "page": 7},
        ]
    )
    markdown = f"## S\n\nintro\n\n{TABLE}\n\nmiddle\n\n{TABLE}\n"
    result = chunk_document(markdown, docling)

    tables = [c for c in result.chunks if c.content_type is ChunkContentType.TABLE]
    assert [chunk.page_no for chunk in tables] == [5, 7]
    assert all(chunk.page_source is PageSource.PROVENANCE for chunk in tables)


def test_downgrades_table_pages_to_unknown_on_a_count_mismatch() -> None:
    """A confidently wrong citation is worse than an absent one. If the markdown and
    docling.json disagree about how many tables exist, the ordinal mapping is
    meaningless and every table page becomes UNKNOWN.
    """
    # Markdown has two tables; docling.json claims one.
    docling = make_docling([{"kind": "table", "page": 5}])
    markdown = f"## S\n\n{TABLE}\n\ntext\n\n{TABLE}\n"

    result = chunk_document(markdown, docling)
    assert not result.table_pages_trustworthy

    tables = [c for c in result.chunks if c.content_type is ChunkContentType.TABLE]
    assert all(chunk.page_no is None for chunk in tables)
    assert all(chunk.page_source is PageSource.UNKNOWN for chunk in tables)


def test_marks_a_page_inferred_when_no_item_matches() -> None:
    """An unmatched chunk falls back to its section's page, labelled INFERRED -- never
    presented as PROVENANCE.
    """
    docling = make_docling(
        [
            {"kind": "text", "label": "section_header", "text": "Results", "page": 4},
            {"kind": "text", "text": "completely unrelated stored text", "page": 4},
        ]
    )
    result = chunk_document(
        "## Results\n\nText that appears nowhere in the docling document at all.\n",
        docling,
    )

    chunk = result.chunks[-1]
    assert chunk.page_source is PageSource.INFERRED
    assert chunk.page_no == 4
    # bbox is dropped for an inferred page: it belonged to a different item, and a
    # highlight in the wrong place is worse than none.
    assert chunk.bbox is None


def test_pageless_documents_report_unknown_rather_than_a_fabricated_page_one() -> None:
    """xlsx, csv, md and transcripts genuinely have no pages."""
    docling = make_docling([{"kind": "text", "text": "some content here", "page": None}])
    docling["pages"] = {}
    result = chunk_document("## S\n\nsome content here\n", docling)

    chunk = result.chunks[-1]
    assert chunk.page_no is None
    assert chunk.page_source is PageSource.UNKNOWN
