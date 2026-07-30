"""Persist a converted `DoclingDocument` as `content.md` + `docling.json` + images.

This is where the two representation decisions in the design actually get enforced.

**One representation for tables.** `content.md` is `doc.export_to_markdown()` and
tables live *inline* in it. No `_table_N.md` files, ever. The POC wrote both, so
every table was embedded twice and competed with itself at retrieval time; for
`.xlsx` the main markdown and `_table_1.md` were byte-identical. Verified on a real
26-page PDF: `export_to_markdown()` emitted 179 pipe-table lines inline, so the
duplication was real and total. Structure is not lost -- `docling.json["tables"][i]`
keeps `data.table_cells` with row/column offsets, spans and header flags.

**Images written once, and referenced.** Measured, not assumed: for
`covid-report.pdf` (5 pictures) `json.dumps(doc.export_to_dict())` is **1.82 MB and
contains base64**, because `generate_picture_images=True` populates
`PictureItem.image` with a data URI. So the pixels must not go in the JSON.

`save_as_json(..., artifacts_dir=..., image_mode=REFERENCED)` does solve the base64
problem, but it writes its *own* copy of every image into `artifacts_dir` -- so
combining it with our own extraction produced ten files for five figures. That is the
same double-storage mistake as the POC's `_table_N.md`, just in a different place.

So we do it all ourselves: extract each `PictureItem` once through the atomic writer,
then take `export_to_dict()` and rewrite `pictures[*].image.uri` to point at the file
we wrote, keyed on `self_ref` rather than array position. One copy of the bytes, a
JSON that references them, and full control over the filenames -- which matters
because the ordinal is the filename stem, so the HTTP route can take an integer and
never a user-supplied path fragment.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graph_rag.config.logging import JobLogger
from graph_rag.parsing.errors import StorageFailed
from graph_rag.storage import artifacts


@dataclass(frozen=True, slots=True)
class WrittenArtifacts:
    artifact_dir: str
    content_md_path: str
    docling_json_path: str
    images: tuple[tuple[int, str, int | None], ...]
    """(ordinal, rel_path, page_no) per extracted picture."""
    markdown_chars: int
    table_count: int
    """Pipe tables counted in the markdown, for the provenance consistency check."""


def _page_of(element: Any) -> int | None:
    prov = getattr(element, "prov", None) or []
    if not prov:
        return None
    return getattr(prov[0], "page_no", None)


def write_document(
    doc: Any,
    sha256: str,
    log: JobLogger,
) -> WrittenArtifacts:
    """Write `content.md`, `docling.json` and `images/` for one converted document.

    Order matters: pictures are written first so that the JSON can reference them by
    relative path instead of carrying them as base64.
    """
    from io import BytesIO

    from docling_core.types.doc import PictureItem

    parsed_dir = artifacts.parsed_dir(sha256)
    images_dir = artifacts.images_dir(sha256)

    try:
        # --- 1. pictures, written exactly once ----------------------------------
        written_images: list[tuple[int, str, int | None]] = []
        # self_ref -> the relative path we chose, so the JSON rewrite below can key on
        # identity rather than on array position (`data["pictures"]` is storage order,
        # which need not match reading order).
        uri_by_ref: dict[str, str] = {}
        ordinal = 0

        for element, _level in doc.iterate_items():
            if not isinstance(element, PictureItem):
                continue
            try:
                image = element.get_image(doc)
            except Exception as exc:  # noqa: BLE001 - one bad figure must not fail the doc
                log.warning("picture_extract_failed", ordinal=ordinal, error=repr(exc))
                continue
            if image is None:
                continue

            target = images_dir / f"{ordinal:04d}.png"
            # PIL writes to a path, so encode into memory first and then hand the
            # bytes to the atomic writer.
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            artifacts.write_bytes(target, buffer.getvalue())

            rel_path = artifacts.rel(target)
            written_images.append((ordinal, rel_path, _page_of(element)))
            self_ref = getattr(element, "self_ref", None)
            if isinstance(self_ref, str):
                # Relative to the parse dir, so docling.json stays portable.
                uri_by_ref[self_ref] = f"{artifacts.IMAGES_DIRNAME}/{target.name}"
            ordinal += 1

        # --- 2. markdown, the single canonical text -----------------------------
        markdown = doc.export_to_markdown()
        md_target = parsed_dir / artifacts.CONTENT_MD_NAME
        artifacts.write_text(md_target, markdown)

        # --- 3. docling.json, referencing the images we just wrote --------------
        json_target = parsed_dir / artifacts.DOCLING_JSON_NAME
        payload = _serialise_document(doc, uri_by_ref)
        artifacts.write_bytes(json_target, payload)

    except OSError as exc:
        # Retryable: almost always a full or unmounted disk rather than bad input.
        raise StorageFailed(f"could not write artifacts for {sha256[:12]}: {exc}") from exc

    table_count = _count_markdown_tables(markdown)

    log.info(
        "artifacts_written",
        sha256=sha256[:12],
        markdown_chars=len(markdown),
        docling_json_bytes=len(payload),
        images=len(written_images),
        markdown_tables=table_count,
    )

    return WrittenArtifacts(
        artifact_dir=artifacts.rel(parsed_dir),
        content_md_path=artifacts.rel(md_target),
        docling_json_path=artifacts.rel(json_target),
        images=tuple(written_images),
        markdown_chars=len(markdown),
        table_count=table_count,
    )


def _serialise_document(doc: Any, uri_by_ref: dict[str, str]) -> bytes:
    """`export_to_dict()` with every embedded image replaced by a relative path.

    Deliberately not `save_as_json(artifacts_dir=...)`: that writes a second copy of
    every image. We already wrote them once, so this only has to fix up the URIs.
    """
    data = doc.export_to_dict()
    _rewrite_image_uris(data, uri_by_ref)
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")

    if b"base64," in payload:
        # Should be unreachable; if docling grows a new place to stash pixels, fail
        # loudly rather than silently persisting megabytes per document.
        raise StorageFailed(
            "docling.json still contains base64 image data after rewriting; "
            "_rewrite_image_uris needs updating for this docling version"
        )
    return payload


def _rewrite_image_uris(data: dict, uri_by_ref: dict[str, str]) -> None:
    """Point `pictures[*].image.uri` at the PNG we wrote; drop page-image data URIs.

    Keyed on `self_ref`, not array index: `data["pictures"]` is storage order while
    the extraction loop walks reading order, and the two need not agree.
    """
    for picture in data.get("pictures") or []:
        if not isinstance(picture, dict):
            continue
        image = picture.get("image")
        if not isinstance(image, dict):
            continue
        replacement = uri_by_ref.get(picture.get("self_ref", ""))
        if replacement is not None:
            image["uri"] = replacement
        elif isinstance(image.get("uri"), str) and image["uri"].startswith("data:"):
            # A picture we could not extract. Drop the payload rather than keep
            # base64, and leave a marker so the gap is visible.
            image.pop("uri", None)
            image["_extraction_failed"] = True

    # Page images are only generated when DOCLING_GENERATE_PAGE_IMAGES is on, and we
    # never persist them, so their data URIs are pure weight.
    pages = data.get("pages")
    if isinstance(pages, dict):
        for page in pages.values():
            if isinstance(page, dict) and isinstance(page.get("image"), dict):
                page["image"].pop("uri", None)


def _count_markdown_tables(markdown: str) -> int:
    """Count GFM pipe tables, using the same rules as `indexing.markdown_tables`.

    Duplicated deliberately rather than imported: `parsing/` must not depend on
    `indexing/`. `tests/test_table_counting_agrees_across_layers.py` asserts the two
    implementations stay in agreement.
    """
    lines = markdown.splitlines()
    count = 0
    index = 0
    in_fence = False

    while index < len(lines):
        stripped = lines[index].lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            index += 1
            continue
        if in_fence:
            index += 1
            continue

        if _is_table_row(lines[index]) and index + 1 < len(lines) and _is_delimiter_row(
            lines[index + 1]
        ):
            count += 1
            index += 2
            while index < len(lines) and _is_table_row(lines[index]):
                index += 1
            continue
        index += 1
    return count


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1


def _is_delimiter_row(line: str) -> bool:
    stripped = line.strip()
    if not (stripped.startswith("|") and stripped.endswith("|")):
        return False
    body = stripped[1:-1]
    return bool(body) and all(char in " :-|" for char in body) and "-" in body
