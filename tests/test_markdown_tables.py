"""Tier 1: table excision. No database, no model, no network.

Table detection is where a subtle bug does the most damage: treat prose as a table and
it silently leaves the index; miss a table and it gets split mid-row.
"""

from __future__ import annotations

from graph_rag.indexing.markdown_tables import (
    count_tables,
    excise_tables,
    find_tables,
    is_delimiter_row,
    is_table_row,
)

SIMPLE_TABLE = "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"


def test_a_table_is_replaced_by_a_sentinel_at_its_original_position() -> None:
    markdown = f"Before the table.\n\n{SIMPLE_TABLE}\n\nAfter the table."
    excision = excise_tables(markdown)

    assert excision.table_count == 1
    assert excision.tables[0] == SIMPLE_TABLE
    assert "| a | b |" not in excision.masked_markdown

    lines = [line for line in excision.masked_markdown.splitlines() if line.strip()]
    # Position preserved: the sentinel sits between the two paragraphs, which is what
    # keeps a table chunk adjacent to the sentence introducing it.
    assert lines == ["Before the table.", "@@DOCLING_TABLE_0@@", "After the table."]


def test_tables_round_trip_byte_identically() -> None:
    markdown = f"# Title\n\n{SIMPLE_TABLE}\n\ntext\n\n{SIMPLE_TABLE}\n"
    excision = excise_tables(markdown)
    assert excision.table_count == 2
    assert all(table == SIMPLE_TABLE for table in excision.tables)


def test_a_pipe_table_inside_a_code_fence_is_not_a_table() -> None:
    """Regression for the POC splitting mid-code-fence.

    A fenced block is prose as far as chunking is concerned; treating its contents as a
    table would remove them from the text entirely.
    """
    markdown = (
        "Example:\n\n"
        "```text\n"
        "| not | a | table |\n"
        "| --- | --- |\n"
        "| x | y |\n"
        "```\n\n"
        "Done.\n"
    )
    excision = excise_tables(markdown)
    assert excision.table_count == 0
    assert excision.masked_markdown == markdown


def test_a_tilde_fence_is_respected_too() -> None:
    markdown = "~~~\n| a | b |\n| --- | --- |\n~~~\n"
    assert count_tables(markdown) == 0


def test_a_table_after_a_closed_fence_is_still_found() -> None:
    """Fence state must be tracked, not merely detected once."""
    markdown = (
        "```\ncode\n```\n\n" + SIMPLE_TABLE + "\n"
    )
    assert count_tables(markdown) == 1


def test_a_pipe_bearing_sentence_is_not_mistaken_for_a_table() -> None:
    """The delimiter row is required precisely so that this cannot happen."""
    markdown = "Use the | character to pipe output.\nAnother | line here.\n"
    assert count_tables(markdown) == 0


def test_a_table_needs_its_delimiter_row() -> None:
    without = "| a | b |\n| 1 | 2 |\n"
    assert count_tables(without) == 0
    with_delimiter = "| a | b |\n| --- | --- |\n| 1 | 2 |\n"
    assert count_tables(with_delimiter) == 1


def test_alignment_markers_are_valid_delimiter_rows() -> None:
    for row in ("| --- | --- |", "|:---|---:|", "| :-: | :- |", "|---|"):
        assert is_delimiter_row(row), row
    for row in ("| a | b |", "|   |", "", "| ::: |"):
        assert not is_delimiter_row(row), row


def test_padded_docling_style_tables_are_detected() -> None:
    """Docling's serialiser pads cells, so detection must not depend on exact spacing."""
    markdown = (
        "|   id | region   |   documents |\n"
        "|------|----------|-------------|\n"
        "|    1 | north    |        1204 |\n"
    )
    assert count_tables(markdown) == 1


def test_consecutive_tables_are_separate() -> None:
    markdown = f"{SIMPLE_TABLE}\n{SIMPLE_TABLE}\n"
    # Adjacent with no blank line: the second table's header row follows the first
    # table's last row, so both are absorbed into one span. Documented rather than
    # worked around -- Docling always emits a blank line between tables.
    spans = find_tables(markdown)
    assert len(spans) == 1

    separated = f"{SIMPLE_TABLE}\n\n{SIMPLE_TABLE}\n"
    assert count_tables(separated) == 2


def test_a_document_containing_the_sentinel_prefix_gets_a_nonce() -> None:
    """Removes the whole class of "the document contained our magic string" bug."""
    markdown = f"The marker @@DOCLING_TABLE_0@@ appears here.\n\n{SIMPLE_TABLE}\n"
    excision = excise_tables(markdown)

    assert excision.nonce, "expected a nonce when the prefix is already present"
    assert excision.table_count == 1
    # The real table's sentinel is nonce-qualified and therefore distinguishable from
    # the literal text.
    assert f"@@DOCLING_TABLE_{excision.nonce}_0@@" in excision.masked_markdown


def test_sentinel_ordinal_recognises_only_real_sentinels() -> None:
    excision = excise_tables(f"a\n\n{SIMPLE_TABLE}\n\nb\n")
    assert excision.sentinel_ordinal("@@DOCLING_TABLE_0@@") == 0
    assert excision.sentinel_ordinal("  @@DOCLING_TABLE_0@@  ") == 0
    assert excision.sentinel_ordinal("text @@DOCLING_TABLE_0@@ text") is None
    assert excision.sentinel_ordinal("| a | b |") is None
    assert excision.sentinel_ordinal("") is None


def test_markdown_with_no_tables_is_returned_unchanged() -> None:
    markdown = "# Title\n\nJust prose.\n"
    excision = excise_tables(markdown)
    assert excision.masked_markdown == markdown
    assert excision.tables == ()


def test_a_table_at_the_very_start_and_end_of_a_document() -> None:
    assert count_tables(SIMPLE_TABLE) == 1
    excision = excise_tables(SIMPLE_TABLE)
    assert excision.tables[0] == SIMPLE_TABLE
    assert excision.sentinel_ordinal(excision.masked_markdown.strip()) == 0
