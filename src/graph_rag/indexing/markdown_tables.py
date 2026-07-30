"""Excise GFM tables from Markdown without losing their position: mask, split, unmask.

The problem
-----------
`content.md` has tables inline, in reading order. They must leave the prose stream
*before* any splitting, so that:

  * a table is never cut mid-row (the POC's character-based splitter did exactly that),
  * a table is embedded exactly once (the POC also wrote `_table_N.md` and indexed
    those separately, so every table competed with itself at retrieval time),

while their **position** survives, so a table chunk still sits between the paragraph
that introduces it and the one that follows.

Why a sentinel and not offsets
------------------------------
Recording `(start, end)` character offsets does not survive `MarkdownHeaderTextSplitter`:
it re-joins lines and strips whitespace, so offsets into the original string are
meaningless afterwards. A sentinel travels *with* the text. And because the sentinel is
a whole line containing no Markdown-special characters, neither splitter can break it
in half -- the header splitter only cuts at heading lines, and the recursive splitter
never sees one, because segmentation on sentinels happens first.

Table detection is line-oriented and deterministic, with no Markdown parser:

1. Fenced-code state is tracked on ``` and ~~~. **Nothing inside a fence is ever a
   table.** This is also what stops the POC's other bug, splitting mid-code-fence.
2. A table starts where a `|...|` row is followed by a GFM delimiter row
   (`|---|:--:|`). Requiring the delimiter row is what prevents a stray
   pipe-containing sentence from being eaten.
3. It continues while lines keep starting with `|`.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass

_SENTINEL_PREFIX = "@@DOCLING_TABLE_"
_SENTINEL_RE_TEMPLATE = r"^@@DOCLING_TABLE_(?:{nonce}_)?(\d+)@@$"


@dataclass(frozen=True, slots=True)
class TableExcision:
    """The masked Markdown plus the tables that were removed from it."""

    masked_markdown: str
    tables: tuple[str, ...]
    """`tables[n]` is the full Markdown of the table replaced by sentinel n."""
    sentinel_re: re.Pattern[str]
    nonce: str = ""
    """Non-empty only when the source already contained the sentinel prefix."""

    @property
    def table_count(self) -> int:
        return len(self.tables)

    def sentinel_ordinal(self, line: str) -> int | None:
        """The table ordinal if `line` is a sentinel, else None."""
        match = self.sentinel_re.match(line.strip())
        return int(match.group(1)) if match else None


def is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1


def is_delimiter_row(line: str) -> bool:
    """A GFM delimiter row: `|---|`, `|:--|`, `| --- | ---: |`.

    Requiring this is what makes detection safe. A sentence containing pipes is not a
    table, and treating one as a table would silently drop prose from the index.
    """
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    body = stripped[1:-1]
    if not body or "-" not in body:
        return False
    return all(char in " :-|" for char in body)


def find_tables(markdown: str) -> list[tuple[int, int]]:
    """Half-open `[start, end)` line ranges of every GFM table, fences excluded."""
    lines = markdown.splitlines()
    spans: list[tuple[int, int]] = []
    index = 0
    in_fence = False
    fence_marker = ""

    while index < len(lines):
        stripped = lines[index].lstrip()

        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            index += 1
            continue

        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = True
            fence_marker = stripped[:3]
            index += 1
            continue

        if (
            is_table_row(lines[index])
            and index + 1 < len(lines)
            and is_delimiter_row(lines[index + 1])
        ):
            end = index + 2
            while end < len(lines) and is_table_row(lines[end]):
                end += 1
            spans.append((index, end))
            index = end
            continue

        index += 1

    return spans


def count_tables(markdown: str) -> int:
    return len(find_tables(markdown))


def excise_tables(markdown: str) -> TableExcision:
    """Replace every GFM table with a one-line sentinel at its exact position."""
    spans = find_tables(markdown)

    # Collision guard: if the document already contains our marker, add a nonce. Cheap,
    # and it removes the entire class of "the document contained our magic string" bug.
    nonce = ""
    if _SENTINEL_PREFIX in markdown:
        nonce = secrets.token_hex(4)

    def sentinel(ordinal: int) -> str:
        middle = f"{nonce}_" if nonce else ""
        return f"{_SENTINEL_PREFIX}{middle}{ordinal}@@"

    pattern = re.compile(
        _SENTINEL_RE_TEMPLATE.format(nonce=re.escape(nonce) if nonce else r"[0-9a-f]+")
    )

    if not spans:
        return TableExcision(
            masked_markdown=markdown, tables=(), sentinel_re=pattern, nonce=nonce
        )

    lines = markdown.splitlines()
    out: list[str] = []
    tables: list[str] = []
    cursor = 0

    for ordinal, (start, end) in enumerate(spans):
        out.extend(lines[cursor:start])
        tables.append("\n".join(lines[start:end]))
        # Blank-line padded so MarkdownHeaderTextSplitter treats the sentinel as its
        # own paragraph rather than gluing it onto the previous one.
        out.extend(["", sentinel(ordinal), ""])
        cursor = end

    out.extend(lines[cursor:])

    return TableExcision(
        masked_markdown="\n".join(out),
        tables=tuple(tables),
        sentinel_re=pattern,
        nonce=nonce,
    )
