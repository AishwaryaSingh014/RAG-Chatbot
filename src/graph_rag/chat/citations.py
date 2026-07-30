"""Marker parsing, and mapping `[n]` back to the chunk it was numbered from.

The design decision here is worth stating because the alternative is tempting:
**citations are the markers the model emitted, filtered against the closed set we
offered -- not simply "everything we retrieved".**

"Everything retrieved" cannot be wrong, which means it cannot be informative: the UI
would show five sources for a one-line answer with no way to tell which sentence came
from where, and no signal about whether the model used the context at all. Markers give
inline attribution, and because the mapping is a set of 1..N *we* constructed,
validation is total -- a marker either exists or it does not.

What this layer cannot do, stated rather than hidden: a model that cites a *valid*
number for a claim that chunk does not support is undetectable here. The only honest
mitigation is showing the user the source text, which is why the response carries the
full `sources` list alongside `citations`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from graph_rag.chat.types import Citation, Source

_MARKER = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
"""One or two digits per number, and that bound is deliberate.

`\\d{1,2}` will not match `[2024]`, and documents are full of bracketed years and
bracketed reference numbers. Since the context never exceeds a handful of sources,
nothing legitimate is lost by refusing three-digit markers, and a great deal of noise
is avoided. Grouped forms -- `[1,3]` and `[1, 3]` -- are split into separate markers.
"""


def parse_citation_markers(answer: str) -> list[int]:
    """Every marker in order of first appearance, deduplicated.

    Order matters for the UI: citations are listed in the order the reader meets them,
    not in retrieval-rank order, so the numbering in the prose and the numbering in the
    citation list agree.
    """
    seen: list[int] = []
    for group in _MARKER.findall(answer):
        for part in group.split(","):
            marker = int(part.strip())
            if marker not in seen:
                seen.append(marker)
    return seen


def map_citations(
    answer: str, sources: Sequence[Source]
) -> tuple[list[Citation], list[int]]:
    """Return `(citations, invalid_markers)`. Never modifies `answer`.

    Not rewriting the answer is a decision, not an omission. Mutating model output is
    its own bug class -- a bracketed number that was never meant as a citation gets
    mangled -- and it would make the stored text differ from what the model actually
    said. Instead the front-end contract is one line: render `[n]` as a link only if
    `n` appears in `citations`; otherwise leave it as plain text.
    """
    by_marker = {source.marker: source for source in sources}

    citations: list[Citation] = []
    invalid: list[int] = []

    for marker in parse_citation_markers(answer):
        source = by_marker.get(marker)
        if source is None:
            invalid.append(marker)
            continue
        candidate = source.candidate
        citations.append(
            Citation(
                marker=marker,
                chunk_id=candidate.chunk_id,
                document_id=candidate.document_id,
                original_filename=candidate.original_filename,
                heading_path=candidate.heading_path,
                page_no=candidate.page_no,
                page_source=candidate.page_source,
                score=candidate.score,
            )
        )

    return citations, invalid


def strip_citation_markers(text: str) -> str:
    """Remove markers from text that is about to re-enter a prompt as history.

    Numbering is per-turn: source `[2]` in this turn is a different chunk from source
    `[2]` in the last one. Leaving a stale marker in a historical answer invites the
    model to reuse a number that now means something else, and the resulting citation
    is confidently wrong in a way nothing downstream can detect.
    """
    return re.sub(r"\s*" + _MARKER.pattern, "", text).strip()


def source_snapshots(
    sources: Sequence[Source], citations: Sequence[Citation]
) -> list[dict]:
    """The JSONB payload for `chat_messages.sources`.

    Every source that went into the prompt, each flagged with whether the model
    actually cited it. One list rather than two makes "how often is the top-ranked
    source the one that gets cited?" -- the empirical check on the whole retrieval
    design -- a query over `jsonb_array_elements` rather than a research project.
    """
    cited_markers = {citation.marker for citation in citations}
    return [source.as_snapshot(cited=source.marker in cited_markers) for source in sources]
