"""Parse one file from disk. No server, no database, no worker.

    .venv/bin/python -m scripts.parse_local FILE
    .venv/bin/python -m scripts.parse_local FILE --show-markdown 40
    .venv/bin/python -m scripts.parse_local FILE --show-items 12
    .venv/bin/python -m scripts.parse_local FILE --json

This is the development loop for the parsing layer, and the fastest way to see what
Docling actually produced for a document. It writes real artifacts under
`ARTIFACT_ROOT`.

For a document to try it on without reaching for anything of your own, generate the
test corpus first -- it writes a PDF, DOCX, XLSX, PPTX, PNG and the text formats:

    .venv/bin/python -m tests.fixtures.generate /tmp/fx
    .venv/bin/python -m scripts.parse_local /tmp/fx/report.pdf --show-items 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from graph_rag.config.logging import configure_logging
from graph_rag.parsing import provenance
from graph_rag.parsing.errors import ParseError
from graph_rag.parsing.orchestrator import parse_local
from graph_rag.storage import artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse one document with Docling and write its artifacts."
    )
    parser.add_argument("path", type=Path, help="file to parse")
    parser.add_argument(
        "--show-markdown",
        type=int,
        metavar="N",
        default=0,
        help="print the first N lines of content.md",
    )
    parser.add_argument(
        "--show-items",
        type=int,
        metavar="N",
        default=0,
        help="print the first N docling items with their page numbers -- use this to "
        "eyeball provenance against the real document",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    configure_logging()

    try:
        parsed = parse_local(args.path)
    except ParseError as exc:
        print(f"\n{type(exc).__name__} [{exc.code.value}]: {exc}", file=sys.stderr)
        return 1

    if args.json:
        from dataclasses import asdict

        print(json.dumps(asdict(parsed), indent=2, default=str))
        return 0

    print()
    print(f"  format          {parsed.doc_format}")
    print(f"  sha256          {parsed.sha256}")
    print(f"  size            {parsed.byte_size:,} bytes")
    print(f"  pages           {parsed.page_count}")
    print(f"  handler         {parsed.handler} v{parsed.handler_version}")
    print(f"  engine          {parsed.engine_fingerprint}")
    print(f"  docling status  {parsed.docling_status}")
    print(f"  images          {len(parsed.images)}")
    print(f"  truncated       {parsed.is_truncated}")
    for warning in parsed.warnings:
        print(f"  warning         {warning}")

    md_path = artifacts.absolute(parsed.content_md_path)
    json_path = artifacts.absolute(parsed.docling_json_path)
    markdown = md_path.read_text(encoding="utf-8")
    docling = json.loads(json_path.read_text(encoding="utf-8"))

    print()
    print(f"  content.md      {parsed.content_md_path}  ({len(markdown):,} chars)")
    print(f"  docling.json    {parsed.docling_json_path}  ({json_path.stat().st_size:,} bytes)")
    if parsed.images:
        print(f"  images/         {len(parsed.images)} PNG(s)")

    items = provenance.read_items(docling)
    tables = [item for item in items if item.is_table]
    paged = [item for item in items if item.page_no is not None]
    print()
    print(f"  docling items   {len(items)} ({len(tables)} tables)")
    print(f"  with a page_no  {len(paged)}/{len(items)}")
    print(f"  page provenance {provenance.has_page_provenance(docling)}")

    # The base64 check matters: export_to_dict() embeds images by default, which for a
    # 5-figure PDF is ~1.8 MB of JSON re-read on every chunking run.
    embedded = b"base64," in json_path.read_bytes()
    print(f"  base64 in json  {embedded}  (must be False)")

    if args.show_items:
        print()
        print("  first docling items:")
        for item in items[: args.show_items]:
            page = item.page_no if item.page_no is not None else "-"
            text = item.text[:58].replace("\n", " ")
            print(f"    {item.ref:16s} p{str(page):>4s} {item.label:16s} {text}")

    if args.show_markdown:
        print()
        print(f"  first {args.show_markdown} lines of content.md:")
        for line in markdown.splitlines()[: args.show_markdown]:
            print(f"    {line}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
