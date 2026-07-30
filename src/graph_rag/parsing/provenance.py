"""Read page numbers, bounding boxes and heading paths back out of `docling.json`.

This module is the reason `docling.json` is persisted at all. The POC kept only
`export_to_markdown()`, which discards `prov` -- so no chunk could ever cite a page,
and "where did this answer come from?" had no answer beyond the filename.

The structure relied on, verified against docling-core 2.75.0:

    {
      "body":     {"self_ref": "#/body", "children": [{"$ref": "#/texts/0"}, ...]},
      "groups":   [{"self_ref": "#/groups/0", "children": [...]}],
      "texts":    [{"self_ref": "#/texts/0", "label": "section_header"|"text"|...,
                    "text": "...", "level": 1,
                    "prov": [{"page_no": 1,
                              "bbox": {"l":..,"t":..,"r":..,"b":..,
                                       "coord_origin":"BOTTOMLEFT"},
                              "charspan": [0, 45]}]}],
      "tables":   [{"self_ref": "#/tables/0", "prov": [...], "data": {...}}],
      "pictures": [...],
      "pages":    {"1": {"page_no": 1, "size": {"width":.., "height":..}}}
    }

Two details that bite:

* The serializer **deletes empty fields**. `source` and `comments` are dropped when
  empty, as are `field_regions`/`field_items`. Every read therefore uses
  `.get(key, default)` and never `[key]`.
* Transcripts have no `prov` at all. Their items carry
  `source: [{"kind": "track", "start_time": 11.0, "end_time": 12.0, "voice": "John"}]`,
  so time takes the place of page provenance.

Nothing downstream of this module imports `docling`. It consumes a plain dict, which
means `indexing/` can be tested with a hand-written fixture and never loads a model.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from graph_rag.db.enums import PageSource

# Labels docling uses for headings. `title` counts: it is the document's h1.
HEADING_LABELS = frozenset({"section_header", "title"})

# Labels that carry no indexable prose. `furniture` (running headers/footers) is not
# in export_to_markdown() either, so excluding it keeps the two views consistent.
SKIP_LABELS = frozenset({"page_header", "page_footer", "furniture"})

_REF_PATTERN = re.compile(r"^#/(?P<collection>[a-z_]+)/(?P<index>\d+)$")

_WHITESPACE = re.compile(r"\W+")

# Guards against a malformed or maliciously self-referential document: `groups` can
# nest, and a cycle would otherwise recurse forever.
_MAX_DEPTH = 64


@dataclass(frozen=True, slots=True)
class DocItem:
    """One flattened item in document reading order."""

    ref: str
    """e.g. "#/texts/42". A stable citation anchor."""
    label: str
    text: str
    """Empty for tables and pictures."""
    page_no: int | None
    bbox: dict | None
    charspan: tuple[int, int] | None
    level: int | None
    """Heading depth, for section_header items."""
    start_time: float | None = None
    end_time: float | None = None
    speaker: str | None = None
    normalised: str = field(default="", compare=False)
    """Whitespace-collapsed lowercase text, precomputed for prose matching."""

    @property
    def is_heading(self) -> bool:
        return self.label in HEADING_LABELS

    @property
    def is_table(self) -> bool:
        return self.label == "table"


def _normalise(text: str) -> str:
    """Collapse to lowercase alphanumerics separated by single spaces.

    Markdown export reflows text, changes quote characters and drops emphasis
    markers, so a literal comparison against the source item almost never matches.
    """
    return _WHITESPACE.sub(" ", text).strip().lower()


def _parse_ref(ref: str) -> tuple[str, int] | None:
    match = _REF_PATTERN.match(ref)
    if match is None:
        return None
    return match.group("collection"), int(match.group("index"))


def _resolve(docling: Mapping, ref: str) -> Mapping | None:
    parsed = _parse_ref(ref)
    if parsed is None:
        return None
    collection, index = parsed
    if collection == "body":
        return docling.get("body")
    items = docling.get(collection)
    if not isinstance(items, Sequence) or index >= len(items):
        return None
    item = items[index]
    return item if isinstance(item, Mapping) else None


def _first_prov(item: Mapping) -> Mapping:
    prov = item.get("prov") or []
    return prov[0] if prov and isinstance(prov[0], Mapping) else {}


def _track_source(item: Mapping) -> Mapping:
    """The transcript-cue source, if this item has one.

    `.get("source", [])` and not `item["source"]`: the serializer removes the key
    entirely when the list is empty, which is the case for every non-transcript item.
    """
    for source in item.get("source", []) or []:
        if isinstance(source, Mapping) and source.get("kind") == "track":
            return source
    return {}


def _to_doc_item(ref: str, item: Mapping) -> DocItem:
    prov = _first_prov(item)
    charspan = prov.get("charspan")
    track = _track_source(item)
    text = item.get("text") or ""

    return DocItem(
        ref=ref,
        label=str(item.get("label") or "unknown"),
        text=text,
        page_no=prov.get("page_no"),
        bbox=prov.get("bbox"),
        charspan=(int(charspan[0]), int(charspan[1]))
        if isinstance(charspan, Sequence) and len(charspan) == 2
        else None,
        level=item.get("level"),
        start_time=track.get("start_time"),
        end_time=track.get("end_time"),
        speaker=track.get("voice"),
        normalised=_normalise(text),
    )


def iter_items(docling: Mapping) -> Iterator[DocItem]:
    """Walk `body.children` depth-first, yielding items in reading order.

    Follows `$ref` into `texts`/`tables`/`pictures` and descends through `groups`
    (lists, inline runs) without yielding the group container itself. This is the
    same traversal `export_to_markdown()` performs, which is what makes the ordinal
    table mapping in `chunking` valid.
    """
    body = docling.get("body") or {}
    seen: set[str] = set()

    def walk(node: Mapping, depth: int) -> Iterator[DocItem]:
        if depth > _MAX_DEPTH:
            return
        for child in node.get("children", []) or []:
            if not isinstance(child, Mapping):
                continue
            ref = child.get("$ref") or child.get("cref")
            if not isinstance(ref, str) or ref in seen:
                continue
            seen.add(ref)

            item = _resolve(docling, ref)
            if item is None:
                continue

            parsed = _parse_ref(ref)
            collection = parsed[0] if parsed else ""

            if collection == "groups":
                yield from walk(item, depth + 1)
                continue

            label = str(item.get("label") or "")
            if label in SKIP_LABELS:
                continue

            yield _to_doc_item(ref, item)
            # A table or picture may itself have children (captions).
            if item.get("children"):
                yield from walk(item, depth + 1)

    yield from walk(body, 0)


def read_items(docling: Mapping) -> list[DocItem]:
    return list(iter_items(docling))


def table_items(docling: Mapping) -> list[DocItem]:
    """Tables in *reading* order.

    Deliberately a filter over `read_items`, not `docling["tables"]`. The `tables`
    array is storage order, which need not match body order -- and body order is what
    `export_to_markdown()` emits, so it is what the Nth markdown table corresponds to.
    """
    return [item for item in read_items(docling) if item.is_table]


def page_count(docling: Mapping) -> int:
    pages = docling.get("pages") or {}
    return len(pages) if isinstance(pages, Mapping) else 0


def has_page_provenance(docling: Mapping) -> bool:
    """True if any item carries a page number.

    False for xlsx/csv/md/txt and for transcripts, which is not a failure -- it is
    why `PageSource.UNKNOWN` exists rather than a fabricated page 1.
    """
    return any(item.page_no is not None for item in iter_items(docling))


class PageResolver:
    """Maps chunks back to page numbers, honestly.

    Two mechanisms, because tables and prose have different reliable anchors:

    * **Tables: ordinal.** The Nth pipe table in the markdown is the Nth table in
      body order. `check_table_count` verifies the two agree and downgrades every
      table page to UNKNOWN if they do not -- a wrong citation is worse than none.

    * **Prose: a forward-only cursor with text matching.** Chunks arrive in reading
      order and so do the items, so one monotone pass resolves the document in O(n).
      Matching on text rather than position because `export_to_markdown()` may merge,
      reflow or omit items relative to `body.children` (list flattening, captions,
      inline formatting), so markdown index k is not reliably item k.

    Every result is labelled with a `PageSource`, so the API can decline to render
    "p. 7" for a guess.
    """

    _MIN_PROBE_CHARS = 12
    _PROBE_CHARS = 48
    _PREFIX_CHARS = 24

    def __init__(self, docling: Mapping) -> None:
        self._items = read_items(docling)
        self._tables = [item for item in self._items if item.is_table]
        self._cursor = 0
        self._last_page: int | None = None
        self._last_bbox: dict | None = None
        self._section_page: int | None = None
        self._tables_trustworthy = True
        self._has_pages = any(item.page_no is not None for item in self._items)

    # --- tables -------------------------------------------------------------

    def check_table_count(self, markdown_table_count: int) -> bool:
        """Compare the markdown's table count with the document's. Returns agreement.

        On a mismatch every table page becomes UNKNOWN. The ordinal mapping is only
        valid if the two views contain the same tables in the same order; if they do
        not, we have no idea which is which, and confidently-wrong page citations are
        the worst possible outcome.
        """
        self._tables_trustworthy = markdown_table_count == len(self._tables)
        return self._tables_trustworthy

    @property
    def document_table_count(self) -> int:
        return len(self._tables)

    def for_table(self, ordinal: int) -> tuple[int | None, dict | None, PageSource]:
        if not self._tables_trustworthy or ordinal >= len(self._tables):
            return None, None, PageSource.UNKNOWN
        item = self._tables[ordinal]
        if item.page_no is None:
            return None, None, PageSource.UNKNOWN
        self._last_page = item.page_no
        return item.page_no, item.bbox, PageSource.PROVENANCE

    # --- prose --------------------------------------------------------------

    def note_section(self, heading_text: str | None) -> None:
        """Record the page of the section a following chunk belongs to.

        Called once per section. Gives an unmatched chunk a sensible fallback page --
        labelled INFERRED, never dressed up as PROVENANCE.
        """
        if not heading_text:
            return
        probe = _normalise(heading_text)
        if not probe:
            return
        for item in self._items:
            if item.is_heading and (
                probe in item.normalised or item.normalised.startswith(probe[:24])
            ):
                if item.page_no is not None:
                    self._section_page = item.page_no
                return

    def for_prose(self, body_text: str) -> tuple[int | None, dict | None, PageSource]:
        """Resolve a prose chunk's page.

        `body_text` must be the chunk WITHOUT its heading prefix -- the heading is its
        own docling item, so including it would match the heading rather than the body.
        """
        if not self._has_pages:
            return None, None, PageSource.UNKNOWN

        probe = _normalise(body_text)[: self._PROBE_CHARS]
        if len(probe) < self._MIN_PROBE_CHARS:
            # Too short to identify anything. Carry the last known page.
            return self._fallback()

        hit = self._scan(probe, self._cursor)
        if hit is None:
            # One rescan from the top, cheap insurance against reordering.
            hit = self._scan(probe, 0)
        if hit is None:
            return self._fallback()

        index, item = hit
        self._cursor = index
        if item.page_no is not None:
            self._last_page = item.page_no
            self._last_bbox = item.bbox
            return item.page_no, item.bbox, PageSource.PROVENANCE
        return self._fallback()

    def _scan(self, probe: str, start: int) -> tuple[int, DocItem] | None:
        prefix = probe[: self._PREFIX_CHARS]
        for index in range(start, len(self._items)):
            item = self._items[index]
            if not item.normalised:
                continue
            if probe in item.normalised or item.normalised.startswith(prefix):
                return index, item
        return None

    def _fallback(self) -> tuple[int | None, dict | None, PageSource]:
        page = self._section_page if self._section_page is not None else self._last_page
        if page is None:
            return None, None, PageSource.UNKNOWN
        # bbox is deliberately dropped: it belonged to a different item, and a
        # highlight in the wrong place is worse than no highlight.
        return page, None, PageSource.INFERRED


def heading_path_for(docling: Mapping, ref: str) -> list[str]:
    """The chain of headings preceding `ref`, outermost first.

    Used by debugging tools; `chunking` gets its heading path from
    `MarkdownHeaderTextSplitter` metadata instead, since that is what actually
    determined the chunk boundaries.
    """
    path: list[str] = []
    for item in iter_items(docling):
        if item.ref == ref:
            break
        if item.is_heading and item.text.strip():
            level = item.level or 1
            del path[level - 1 :]
            path.append(item.text.strip())
    return path
