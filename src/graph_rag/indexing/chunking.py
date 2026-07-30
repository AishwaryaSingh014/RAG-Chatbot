"""Header-aware, token-counted chunking with positional table preservation.

The pipeline, in order:

    content.md
       |
       1  excise_tables()          tables -> one-line sentinels, positions preserved
       |
       2  MarkdownHeaderTextSplitter([("#","h1"),("##","h2"),("###","h3")])
       |                            no chunk can cross a section boundary
       3  heading_path = "Results > Regional breakdown"; prefix added to every chunk
       |
       4  budget = CONTENT_TOKEN_BUDGET - count_content_tokens(prefix)   [per section]
       |
       5  RecursiveCharacterTextSplitter(length_function=count_content_tokens,
       |      chunk_size=budget, chunk_overlap=64,
       |      separators=["\\n\\n", "\\n", ". ", " ", ""])
       |
       6  segment each section on sentinels -> [prose, table, prose, ...] in order
       |
       7  emit: prose -> N chunks;  table -> exactly ONE chunk, never split

What each step fixes, relative to the POC's plain
`RecursiveCharacterTextSplitter(1000, 150)` over raw Markdown:

* **1 + 6 + 7** -- tables leave the prose stream before splitting, so no chunk is cut
  mid-row, and each table is embedded exactly once. Combined with the parser contract
  forbidding per-table artifact files, the double-indexing is dead from both ends.
* **2 + 3** -- headings become metadata and are re-attached as a prefix, so
  "the mean was 4.2" is indexed as "Results > Cohort A -- the mean was 4.2". The POC's
  `"\\n## "` separators were attempting heading work that the header splitter does
  properly.
* **4 + 5** -- token counting rather than character counting, so
  `document_chunks.token_count` is real (it was permanently NULL in the POC) and the
  budget reserves room for the heading prefix. Getting this wrong is subtle: the prefix
  is added *after* splitting, so a naive `chunk_size=510` yields
  `510 + prefix` content tokens and bge silently truncates the tail.

The one genuine loss, stated rather than hidden: Docling emits table captions as
separate text items, so a caption stays in the prose stream next to its table rather
than moving into the table chunk. Moving it would duplicate that sentence across two
embeddings -- a small reintroduction of the double-indexing this design exists to
remove -- so it stays in prose.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

from graph_rag.config.logging import log_event
from graph_rag.db.enums import ChunkContentType, PageSource
from graph_rag.indexing.embeddings import (
    CONTENT_TOKEN_BUDGET,
    MAX_SEQ_TOKENS,
    count_content_tokens,
    count_tokens,
)
from graph_rag.indexing.markdown_tables import TableExcision, excise_tables
from graph_rag.parsing.provenance import PageResolver

CHUNK_OVERLAP_TOKENS: Final[int] = 64
"""Content tokens repeated between adjacent prose chunks, so a sentence spanning a
boundary is retrievable from either side."""

MIN_PROSE_BUDGET_TOKENS: Final[int] = 128
"""Floor on the per-section budget. A pathologically long heading path could otherwise
starve the budget to nothing; a deep chunk with a truncated prefix beats no chunk."""

HEADERS_TO_SPLIT_ON: Final[tuple[tuple[str, str], ...]] = (
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
)

HEADING_SEPARATOR: Final[str] = " > "

_SEPARATORS: Final[list[str]] = ["\n\n", "\n", ". ", " ", ""]
"""Starts at paragraph breaks because headings are already gone by step 5."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """One unit of text to embed, with everything needed to cite it."""

    chunk_index: int
    content: str
    """EXACTLY the bytes that get embedded, heading prefix included. Storing anything
    else would make the vector unexplainable."""
    body: str
    """`content` without the heading prefix. Used for provenance matching, because the
    heading is its own docling item and would otherwise match itself."""
    content_type: ChunkContentType
    heading_path: str | None
    heading_level: int | None
    page_no: int | None
    page_source: PageSource
    bbox: dict | None
    token_count: int
    """Model-input tokens, specials included -- the number that decides truncation."""
    char_count: int

    @property
    def is_oversized(self) -> bool:
        return self.token_count > MAX_SEQ_TOKENS


@dataclass(frozen=True, slots=True)
class _Segment:
    """One positional slice of a section: either prose or a single table."""

    kind: ChunkContentType
    text: str
    table_ordinal: int | None = None


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    chunks: tuple[Chunk, ...]
    table_chunk_count: int
    oversized_table_count: int
    table_pages_trustworthy: bool
    """False when the markdown and docling.json disagree on how many tables exist, in
    which case every table page was downgraded to UNKNOWN."""

    def __len__(self) -> int:
        return len(self.chunks)


@lru_cache(maxsize=64)
def _prose_splitter(budget_tokens: int):
    """A recursive splitter for one token budget. Memoised; construction is trivial.

    `length_function=count_content_tokens` rather than
    `RecursiveCharacterTextSplitter.from_huggingface_tokenizer(...)`, for two reasons.
    First, that classmethod's length function is `len(tokenizer.tokenize(text))` --
    read from its source -- which excludes `[CLS]`/`[SEP]`, so budgeting 512 there
    yields 514 model inputs and silent truncation; we budget 510 explicitly instead.
    Second, the function used for the budget must be the same one used to measure, and
    passing it directly removes a dependency on a LangChain internal.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=budget_tokens,
        chunk_overlap=min(CHUNK_OVERLAP_TOKENS, max(0, budget_tokens // 4)),
        length_function=count_content_tokens,
        separators=_SEPARATORS,
        keep_separator=True,
    )


def _heading_path(metadata: Mapping[str, str]) -> tuple[str | None, int | None]:
    """Assemble "h1 > h2 > h3" from the splitter's metadata.

    Iterates `HEADERS_TO_SPLIT_ON` rather than the metadata dict, so the order is the
    declared heading order and not dict insertion order.
    """
    parts = [
        metadata[key].strip()
        for _, key in HEADERS_TO_SPLIT_ON
        if metadata.get(key) and metadata[key].strip()
    ]
    if not parts:
        return None, None
    return HEADING_SEPARATOR.join(parts), len(parts)


def _heading_prefix(heading_path: str | None) -> str:
    if not heading_path:
        return ""
    return f"{heading_path}\n\n"


def _sections(masked_markdown: str) -> list[tuple[str, Mapping[str, str]]]:
    """Split on `#`/`##`/`###`, returning (body, heading-metadata) per section.

    `strip_headers=True`: the heading text moves into metadata and is re-attached as a
    normalised prefix, so it appears exactly once per chunk instead of once in the
    first chunk of the section.
    """
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=list(HEADERS_TO_SPLIT_ON),
        strip_headers=True,
    )
    documents = splitter.split_text(masked_markdown)
    return [(document.page_content, document.metadata) for document in documents]


def _segments(section_text: str, excision: TableExcision) -> list[_Segment]:
    """Cut a section into prose runs and single-table segments, preserving order.

    This is what keeps `prose, table, prose, table` in document order. The POC appended
    all its table chunks after all its prose chunks, so a table lost its adjacency to
    the sentence that introduced it.
    """
    segments: list[_Segment] = []
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        buffer.clear()
        if text:
            segments.append(_Segment(kind=ChunkContentType.PROSE, text=text))

    for line in section_text.splitlines():
        ordinal = excision.sentinel_ordinal(line)
        if ordinal is None:
            buffer.append(line)
            continue
        flush()
        if ordinal < len(excision.tables):
            segments.append(
                _Segment(
                    kind=ChunkContentType.TABLE,
                    text=excision.tables[ordinal],
                    table_ordinal=ordinal,
                )
            )
    flush()
    return segments


def chunk_document(markdown: str, docling: Mapping) -> ChunkingResult:
    """Chunk one parsed document.

    `markdown` is `content.md`; `docling` is the parsed `docling.json` dict. Nothing
    here imports docling itself -- provenance is read through
    `parsing.provenance`, which consumes a plain dict, so these tests need no models.
    """
    excision = excise_tables(markdown)
    resolver = PageResolver(docling)

    # Ordinal table->page mapping is only valid if both views hold the same tables in
    # the same order. On a mismatch every table page is downgraded to UNKNOWN, because a
    # confidently wrong citation is worse than an absent one.
    trustworthy = resolver.check_table_count(excision.table_count)
    if not trustworthy:
        log_event(
            logging.WARNING,
            "table_count_mismatch",
            markdown_tables=excision.table_count,
            docling_tables=resolver.document_table_count,
            effect="all table page numbers downgraded to unknown",
        )

    chunks: list[Chunk] = []
    table_chunks = 0
    oversized_tables = 0
    index = 0

    for section_text, metadata in _sections(excision.masked_markdown):
        heading_path, heading_level = _heading_path(metadata)
        prefix = _heading_prefix(heading_path)

        # The budget is per-section because the prefix length varies by section, and it
        # is subtracted BEFORE splitting -- otherwise every chunk overshoots the window
        # by however long its heading path happens to be.
        budget = max(
            MIN_PROSE_BUDGET_TOKENS,
            CONTENT_TOKEN_BUDGET - count_content_tokens(prefix),
        )
        splitter = _prose_splitter(budget)

        # Lets an unmatched prose chunk fall back to its section's page, labelled
        # INFERRED rather than dressed up as PROVENANCE.
        resolver.note_section(heading_path.split(HEADING_SEPARATOR)[-1] if heading_path else None)

        for segment in _segments(section_text, excision):
            if segment.kind is ChunkContentType.TABLE:
                page_no, bbox, page_source = resolver.for_table(segment.table_ordinal or 0)
                chunk = _make_chunk(
                    index=index,
                    prefix=prefix,
                    body=segment.text,
                    content_type=ChunkContentType.TABLE,
                    heading_path=heading_path,
                    heading_level=heading_level,
                    page_no=page_no,
                    page_source=page_source,
                    bbox=bbox,
                )
                chunks.append(chunk)
                table_chunks += 1
                index += 1

                if chunk.is_oversized:
                    # Still one chunk -- splitting tables row-wise is deliberately not
                    # built -- but never silently. token_count records the TRUE count,
                    # so `WHERE token_count > 512` finds every one of these.
                    oversized_tables += 1
                    log_event(
                        logging.WARNING,
                        "table_chunk_oversized",
                        chunk_index=chunk.chunk_index,
                        token_count=chunk.token_count,
                        limit=MAX_SEQ_TOKENS,
                        note="bge will truncate this chunk; see documents.oversized_table_count",
                    )
                continue

            for piece in splitter.split_text(segment.text):
                body = piece.strip()
                if not body:
                    continue
                page_no, bbox, page_source = resolver.for_prose(body)
                chunks.append(
                    _make_chunk(
                        index=index,
                        prefix=prefix,
                        body=body,
                        content_type=ChunkContentType.PROSE,
                        heading_path=heading_path,
                        heading_level=heading_level,
                        page_no=page_no,
                        page_source=page_source,
                        bbox=bbox,
                    )
                )
                index += 1

    return ChunkingResult(
        chunks=tuple(chunks),
        table_chunk_count=table_chunks,
        oversized_table_count=oversized_tables,
        table_pages_trustworthy=trustworthy,
    )


def _make_chunk(
    *,
    index: int,
    prefix: str,
    body: str,
    content_type: ChunkContentType,
    heading_path: str | None,
    heading_level: int | None,
    page_no: int | None,
    page_source: PageSource,
    bbox: dict | None,
) -> Chunk:
    content = f"{prefix}{body}"
    return Chunk(
        chunk_index=index,
        content=content,
        body=body,
        content_type=content_type,
        heading_path=heading_path,
        heading_level=heading_level,
        page_no=page_no,
        page_source=page_source,
        bbox=bbox,
        # The model-input count, including specials -- the number that decides whether
        # bge truncated this chunk.
        token_count=count_tokens(content),
        char_count=len(content),
    )


def describe(chunks: Sequence[Chunk]) -> str:
    """A one-line-per-chunk table for eyeballing. Used by scripts, not by the app."""
    lines = [
        f"{'idx':>4s}  {'type':6s} {'tok':>4s} {'page':>5s} {'source':11s} heading",
        "-" * 88,
    ]
    for chunk in chunks:
        page = str(chunk.page_no) if chunk.page_no is not None else "-"
        lines.append(
            f"{chunk.chunk_index:>4d}  {chunk.content_type.value:6s} "
            f"{chunk.token_count:>4d} {page:>5s} {chunk.page_source.value:11s} "
            f"{(chunk.heading_path or '-')[:40]}"
        )
    return "\n".join(lines)
