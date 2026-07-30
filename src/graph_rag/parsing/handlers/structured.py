"""JSON, NDJSON and YAML -> deterministic Markdown -> Docling.

These must never reach Docling directly. Verified: `FormatToExtensions[JSON_DOCLING]`
is `["json"]`, and that backend expects a *serialised DoclingDocument* -- so handing
it an ordinary JSON file makes it fail. `MOCK_DATA.json` is exactly that case, which
is why `FormatSpec.docling_format` is `None` for all three formats here.

The approach: render the data to Markdown ourselves, then feed that Markdown back
through Docling as `InputFormat.MD`. That is deliberately not a shortcut -- it means
these formats get a real `DoclingDocument` with real heading structure, so every
downstream invariant (a `docling.json` exists, `provenance.iter_items` works,
chunking sees `#`/`##` headings) holds without a special case anywhere else.

Rendering rules:

* A top-level array of flat objects with consistent keys -- the common "exported
  table" shape, and what `MOCK_DATA.json` is -- becomes one Markdown table.
* Anything else becomes nested `##`/`###` headings with `key: value` lines and
  bulleted arrays.
* A serialised `DoclingDocument` (`schema_name == "DoclingDocument"`) is recognised
  and passed straight through, since it is already parsed output.

Truncation is **recorded, never silent**. The POC did `df.head(500)` and
`LIMIT 100 per table`, noted it in the Markdown, and left nothing queryable -- so no
one could ask "which documents are incomplete?". Here, hitting a cap sets
`is_truncated=True` and `truncation_note`, which `ParsedDocument.__post_init__`
requires to be non-empty.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from graph_rag.parsing import docling_engine
from graph_rag.parsing.artifacts_writer import write_document
from graph_rag.parsing.errors import EmptyDocument, ParseFailed
from graph_rag.parsing.formats import FormatKind
from graph_rag.parsing.models import (
    ParseContext,
    ParsedDocument,
    ParsedImage,
    ParseRequest,
)
from graph_rag.parsing.registry import register

MAX_RECORDS = 10_000
"""Rows rendered from an array before truncating. Hitting it sets is_truncated."""

MAX_DEPTH = 8
"""Nesting depth before collapsing to a JSON literal. Guards pathological documents."""

MAX_CELL_CHARS = 300
"""Per-cell cap in a rendered table, so one huge field cannot destroy the layout."""


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _cell(value: Any) -> str:
    """Render one table cell: escaped, newline-free, length-capped."""
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif _is_scalar(value):
        text = str(value)
    else:
        text = json.dumps(value, ensure_ascii=False)

    # A literal pipe would break the table; a newline would end the row.
    text = text.replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    if len(text) > MAX_CELL_CHARS:
        text = text[: MAX_CELL_CHARS - 1] + "…"
    return text


def _looks_like_a_table(data: Any) -> bool:
    """A non-empty list of flat dicts -- the shape worth rendering as a table."""
    if not isinstance(data, list) or not data:
        return False
    sample = data[: min(50, len(data))]
    if not all(isinstance(row, dict) for row in sample):
        return False
    return all(_is_scalar(value) for row in sample for value in row.values())


def _render_table(rows: list[dict]) -> tuple[list[str], bool]:
    """Render a list of flat dicts as one GFM table. Returns (lines, truncated)."""
    # Union of keys in first-seen order, so a row missing a field still lines up.
    columns: list[str] = []
    for row in rows[:MAX_RECORDS]:
        for key in row:
            if key not in columns:
                columns.append(key)

    visible = rows[:MAX_RECORDS]
    truncated = len(rows) > MAX_RECORDS

    lines = [
        "| " + " | ".join(_cell(column) for column in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_cell(row.get(column)) for column in columns) + " |"
        for row in visible
    )
    return lines, truncated


def _render_value(key: str, value: Any, depth: int, lines: list[str]) -> None:
    """Render one key/value pair as headings, bullets or a `key: value` line."""
    if depth > MAX_DEPTH:
        lines.append(f"- **{key}**: `{json.dumps(value, ensure_ascii=False)[:200]}`")
        return

    if _is_scalar(value):
        lines.append(f"- **{key}**: {_cell(value)}")
        return

    if isinstance(value, dict):
        lines.append("")
        lines.append(f"{'#' * min(depth + 2, 6)} {key}")
        lines.append("")
        for sub_key, sub_value in value.items():
            _render_value(str(sub_key), sub_value, depth + 1, lines)
        return

    if isinstance(value, list):
        if _looks_like_a_table(value):
            lines.append("")
            lines.append(f"{'#' * min(depth + 2, 6)} {key}")
            lines.append("")
            table_lines, _ = _render_table(value)
            lines.extend(table_lines)
            return
        lines.append("")
        lines.append(f"{'#' * min(depth + 2, 6)} {key}")
        lines.append("")
        for index, item in enumerate(value[:MAX_RECORDS]):
            if _is_scalar(item):
                lines.append(f"- {_cell(item)}")
            else:
                _render_value(f"[{index}]", item, depth + 1, lines)
        return

    lines.append(f"- **{key}**: {_cell(value)}")


def render_markdown(data: Any, title: str) -> tuple[str, str | None]:
    """Render parsed data as Markdown. Returns (markdown, truncation_note)."""
    lines = [f"# {title}", ""]
    note: str | None = None

    if _looks_like_a_table(data):
        table_lines, truncated = _render_table(data)
        lines.append(f"{len(data)} records.")
        lines.append("")
        lines.extend(table_lines)
        if truncated:
            note = (
                f"rendered the first {MAX_RECORDS} of {len(data)} records "
                f"(MAX_RECORDS)"
            )
    elif isinstance(data, dict):
        for key, value in data.items():
            _render_value(str(key), value, 0, lines)
    elif isinstance(data, list):
        for index, item in enumerate(data[:MAX_RECORDS]):
            _render_value(f"[{index}]", item, 0, lines)
        if len(data) > MAX_RECORDS:
            note = f"rendered the first {MAX_RECORDS} of {len(data)} items (MAX_RECORDS)"
    else:
        lines.append(_cell(data))

    if note:
        lines.extend(["", f"> **Note:** {note}."])

    return "\n".join(lines) + "\n", note


def _parse_payload(raw: bytes, kind: FormatKind, label: str) -> Any:
    text = raw.decode("utf-8", errors="replace")
    try:
        if kind is FormatKind.NDJSON:
            return [
                json.loads(line)
                for line in text.splitlines()
                if line.strip()
            ]
        if kind is FormatKind.YAML:
            # safe_load, never load: YAML tags can otherwise construct arbitrary
            # Python objects from an untrusted upload.
            documents = list(yaml.safe_load_all(text))
            return documents[0] if len(documents) == 1 else documents
        return json.loads(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise ParseFailed(f"{label}: could not parse {kind.value}: {exc}") from exc


@register
class StructuredDataParser:
    """JSON / NDJSON / YAML, rendered to Markdown and then parsed by Docling."""

    name = "structured_data"
    version = 1
    priority = 0
    claims = frozenset({FormatKind.JSON, FormatKind.NDJSON, FormatKind.YAML})

    def parse(self, request: ParseRequest, ctx: ParseContext) -> ParsedDocument:
        log = ctx.log.bind(handler=self.name)

        raw = request.source_path.read_bytes()
        data = _parse_payload(raw, request.kind, request.label)

        # A serialised DoclingDocument is already parsed output; do not re-render it.
        if isinstance(data, dict) and data.get("schema_name") == "DoclingDocument":
            log.info("structured_input_is_a_docling_document")
            return self._passthrough(request, ctx, raw)

        title = request.original_filename or "document"
        markdown, note = render_markdown(data, title)
        if len(markdown.strip()) <= len(f"# {title}"):
            raise EmptyDocument(f"{request.label}: rendered to no content")

        if note:
            log.warning("structured_truncated", note=note)

        # Back through docling as Markdown, so these formats get a real
        # DoclingDocument and every downstream invariant holds unchanged.
        outcome = docling_engine.convert(
            (f"{title}.md", markdown.encode("utf-8")), FormatKind.MARKDOWN
        )
        doc = outcome.document
        if doc is None:  # pragma: no cover - convert() raises instead
            raise ParseFailed(f"{request.label}: markdown conversion produced nothing")

        written = write_document(doc, request.sha256, log)

        return ParsedDocument(
            sha256=request.sha256,
            original_filename=request.original_filename,
            byte_size=request.byte_size,
            mime_type=request.detected.mime,
            doc_format=request.kind.value,
            page_count=None,  # structured data has no pages
            artifact_dir=written.artifact_dir,
            content_md_path=written.content_md_path,
            docling_json_path=written.docling_json_path,
            original_path="",
            images=tuple(
                ParsedImage(ordinal=ordinal, rel_path=rel_path, page_no=page_no)
                for ordinal, rel_path, page_no in written.images
            ),
            is_truncated=note is not None,
            truncation_note=note,
            handler=self.name,
            handler_version=self.version,
            engine_fingerprint=docling_engine.engine_fingerprint(),
            docling_status=outcome.status,
        )

    def _passthrough(
        self, request: ParseRequest, ctx: ParseContext, raw: bytes
    ) -> ParsedDocument:
        """Re-hydrate an uploaded DoclingDocument and write it as our own artifacts."""
        from docling_core.types.doc import DoclingDocument

        doc = DoclingDocument.model_validate_json(raw.decode("utf-8"))
        written = write_document(doc, request.sha256, ctx.log.bind(handler=self.name))
        return ParsedDocument(
            sha256=request.sha256,
            original_filename=request.original_filename,
            byte_size=request.byte_size,
            mime_type=request.detected.mime,
            doc_format=request.kind.value,
            page_count=len(doc.pages) if getattr(doc, "pages", None) else None,
            artifact_dir=written.artifact_dir,
            content_md_path=written.content_md_path,
            docling_json_path=written.docling_json_path,
            original_path="",
            images=tuple(
                ParsedImage(ordinal=ordinal, rel_path=rel_path, page_no=page_no)
                for ordinal, rel_path, page_no in written.images
            ),
            handler=self.name,
            handler_version=self.version,
            engine_fingerprint=docling_engine.engine_fingerprint(),
            docling_status="success",
        )
