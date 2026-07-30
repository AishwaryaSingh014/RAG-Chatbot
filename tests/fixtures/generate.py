"""Generate every test document programmatically. No external data files.

The test suite must be self-contained: it creates the documents it parses, using only
libraries already installed as dependencies. Nothing is read from the developer's
machine, so the suite is reproducible on a clean checkout and cannot be affected by
whatever happens to be sitting in a local folder.

Everything here is deterministic -- fixed text, fixed row values, no timestamps and no
randomness -- so a failure is reproducible and a diff is meaningful.

    from tests.fixtures.generate import build_corpus
    corpus = build_corpus(tmp_path)      # {"pdf": Path, "xlsx": Path, ...}

The PDF is emitted by `_write_minimal_pdf` below, a small hand-rolled writer. Two
alternatives were tried and rejected: no pure-Python PDF *writer* is in the dependency
set (pypdfium2 is a renderer), and routing DOCX through LibreOffice fails in a
sandboxed environment -- `soffice --convert-to pdf` there reports "source file could
not be loaded" for any input, including plain text. Hand-writing the file keeps the
suite dependency-free and hermetic, and a PDF built from Helvetica needs no font
embedding, so it stays short.
"""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import yaml

# --- deterministic source content -------------------------------------------

TITLE = "Quarterly Platform Report"

SECTIONS: tuple[tuple[str, str], ...] = (
    (
        "Introduction",
        "This report reviews platform performance for the quarter. "
        "Ingestion throughput, retrieval quality and infrastructure cost are covered "
        "in turn. The vaccination outcomes discussed later are illustrative only.",
    ),
    (
        "Methodology",
        "Measurements were collected from application logs over ninety days. "
        "Latency figures are reported at the ninety-fifth percentile. "
        "Documents were sampled uniformly across tenants to avoid bias.",
    ),
    (
        "Results",
        "Median ingestion latency fell to four point two seconds. "
        "Retrieval precision at five improved by eleven percent after the switch to "
        "header-aware chunking. Total revenue attributable to the platform grew.",
    ),
    (
        "Conclusion",
        "The pipeline meets its throughput target. Remaining work concerns table "
        "extraction on scanned documents, where optical character recognition "
        "quality remains the limiting factor.",
    ),
)

TABLE_HEADER: tuple[str, ...] = ("region", "documents", "latency_ms", "precision")
TABLE_ROWS: tuple[tuple[str, int, int, str], ...] = (
    ("north", 1204, 4200, "0.81"),
    ("south", 980, 4610, "0.78"),
    ("east", 1533, 3980, "0.84"),
    ("west", 1102, 4405, "0.80"),
)

RECORDS: tuple[dict[str, object], ...] = tuple(
    {
        "id": index,
        "region": row[0],
        "documents": row[1],
        "latency_ms": row[2],
        "precision": row[3],
    }
    for index, row in enumerate(TABLE_ROWS, start=1)
)

TRANSCRIPT_CUES: tuple[tuple[str, str, str], ...] = (
    ("00:00:00,000", "00:00:04,000", "Priya: Good morning. Let us review the quarter."),
    ("00:00:04,500", "00:00:08,000", "Rahul: Ingestion latency is down to four seconds."),
    ("00:00:08,500", "00:00:13,000", "Anita: Retrieval precision improved after chunking."),
    ("00:00:13,500", "00:00:17,000", "Priya: Good. Table extraction is the open item."),
)


# --- text formats -----------------------------------------------------------


def _markdown_table() -> str:
    lines = [
        "| " + " | ".join(TABLE_HEADER) + " |",
        "| " + " | ".join("---" for _ in TABLE_HEADER) + " |",
    ]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in TABLE_ROWS]
    return "\n".join(lines)


def markdown_document() -> str:
    """A Markdown document with three `##` sections, two tables and a fenced block.

    The fenced block deliberately contains a pipe table: that is the case the table
    excision logic must NOT treat as a table, and it is the shape the POC's
    character-based splitter cut through the middle of.
    """
    parts = [f"# {TITLE}", ""]
    for index, (heading, body) in enumerate(SECTIONS):
        parts += [f"## {heading}", "", body, ""]
        if heading == "Results":
            parts += ["### Regional breakdown", "", _markdown_table(), ""]
        if heading == "Methodology":
            parts += [
                "A pipe table inside a fence must not be treated as a table:",
                "",
                "```text",
                "| not | a | table |",
                "| --- | --- | --- |",
                "| x | y | z |",
                "```",
                "",
            ]
        if index == len(SECTIONS) - 1:
            parts += ["### Cost summary", "", _markdown_table(), ""]
    return "\n".join(parts)


def write_markdown(directory: Path) -> Path:
    path = directory / "report.md"
    path.write_text(markdown_document(), encoding="utf-8")
    return path


def write_text(directory: Path) -> Path:
    path = directory / "notes.txt"
    body = "\n\n".join(f"{heading}\n{text}" for heading, text in SECTIONS)
    path.write_text(body + "\n", encoding="utf-8")
    return path


def write_markdown_with_frontmatter(directory: Path) -> Path:
    """Regression fixture: frontmatter starts with `---`, which `sniff_yaml` matches."""
    path = directory / "frontmatter.md"
    path.write_text(
        "---\ntitle: Quarterly Report\nauthor: platform-team\n---\n\n"
        "# Heading\n\nBody text.\n",
        encoding="utf-8",
    )
    return path


def write_html(directory: Path) -> Path:
    path = directory / "report.html"
    rows = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in TABLE_ROWS
    )
    header = "".join(f"<th>{column}</th>" for column in TABLE_HEADER)
    path.write_text(
        "<!DOCTYPE html><html><head><title>"
        f"{TITLE}</title></head><body>"
        f"<h1>{TITLE}</h1>"
        + "".join(f"<h2>{h}</h2><p>{b}</p>" for h, b in SECTIONS)
        + f"<table><tr>{header}</tr>{rows}</table>"
        "</body></html>",
        encoding="utf-8",
    )
    return path


def write_csv(directory: Path) -> Path:
    path = directory / "regions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(TABLE_HEADER)
        writer.writerows(TABLE_ROWS)
    return path


def write_json(directory: Path) -> Path:
    """A JSON array with one object per line -- the shape that looks like NDJSON."""
    path = directory / "records.json"
    body = "[" + ",\n".join(json.dumps(record) for record in RECORDS) + "]"
    path.write_text(body, encoding="utf-8")
    return path


def write_ndjson(directory: Path) -> Path:
    path = directory / "records.ndjson"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in RECORDS), encoding="utf-8"
    )
    return path


def write_yaml(directory: Path) -> Path:
    path = directory / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {"title": TITLE, "regions": [dict(record) for record in RECORDS]},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def write_srt(directory: Path) -> Path:
    path = directory / "meeting.srt"
    blocks = [
        f"{index}\n{start} --> {end}\n{text}\n"
        for index, (start, end, text) in enumerate(TRANSCRIPT_CUES, start=1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def write_vtt(directory: Path) -> Path:
    path = directory / "meeting.vtt"
    blocks = [
        f"{index}\n{start.replace(',', '.')} --> {end.replace(',', '.')}\n{text}\n"
        for index, (start, end, text) in enumerate(TRANSCRIPT_CUES, start=1)
    ]
    path.write_text("WEBVTT\n\n" + "\n".join(blocks), encoding="utf-8")
    return path


def write_eml(directory: Path) -> Path:
    """An RFC822 message. Header block is shaped exactly like YAML, which is the point."""
    path = directory / "message.eml"
    path.write_text(
        "Received: from mail.example.com (mail.example.com [203.0.113.4])\r\n"
        "Message-ID: <quarterly-report@example.com>\r\n"
        "MIME-Version: 1.0\r\n"
        "From: platform@example.com\r\n"
        "To: leadership@example.com\r\n"
        "Subject: Quarterly Platform Report\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        "\r\n"
        "The report is attached. Ingestion latency is down to four seconds.\r\n",
        encoding="utf-8",
    )
    return path


# --- binary formats ---------------------------------------------------------


def write_png(directory: Path) -> Path:
    from PIL import Image, ImageDraw

    path = directory / "chart.png"
    image = Image.new("RGB", (320, 200), "white")
    draw = ImageDraw.Draw(image)
    for index, row in enumerate(TABLE_ROWS):
        height = row[1] // 12
        draw.rectangle([20 + index * 70, 180 - height, 70 + index * 70, 180], fill="steelblue")
    draw.text((20, 8), "Documents by region", fill="black")
    image.save(path, format="PNG")
    return path


def write_docx(directory: Path) -> Path:
    from docx import Document

    path = directory / "report.docx"
    document = Document()
    document.add_heading(TITLE, level=1)
    for heading, body in SECTIONS:
        document.add_heading(heading, level=2)
        document.add_paragraph(body)
        if heading == "Results":
            document.add_heading("Regional breakdown", level=3)
            table = document.add_table(rows=1, cols=len(TABLE_HEADER))
            for cell, column in zip(table.rows[0].cells, TABLE_HEADER, strict=True):
                cell.text = column
            for row in TABLE_ROWS:
                cells = table.add_row().cells
                for cell, value in zip(cells, row, strict=True):
                    cell.text = str(value)
    document.save(path)
    return path


def write_xlsx(directory: Path) -> Path:
    from openpyxl import Workbook

    path = directory / "regions.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Regions"
    sheet.append(list(TABLE_HEADER))
    for row in TABLE_ROWS:
        sheet.append(list(row))

    second = workbook.create_sheet("Notes")
    second.append(["note"])
    second.append(["Latency is reported at p95."])
    workbook.save(path)
    return path


def write_pptx(directory: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    path = directory / "deck.pptx"
    presentation = Presentation()

    title_layout = presentation.slide_layouts[0]
    slide = presentation.slides.add_slide(title_layout)
    slide.shapes.title.text = TITLE
    slide.placeholders[1].text = "Platform team"

    bullet_layout = presentation.slide_layouts[1]
    for heading, body in SECTIONS:
        slide = presentation.slides.add_slide(bullet_layout)
        slide.shapes.title.text = heading
        slide.placeholders[1].text_frame.text = body

    blank = presentation.slides.add_slide(presentation.slide_layouts[5])
    blank.shapes.title.text = "Regional breakdown"
    rows, cols = len(TABLE_ROWS) + 1, len(TABLE_HEADER)
    shape = blank.shapes.add_table(
        rows, cols, Inches(0.5), Inches(1.8), Inches(9), Inches(0.8 * rows)
    )
    for index, column in enumerate(TABLE_HEADER):
        shape.table.cell(0, index).text = column
    for row_index, row in enumerate(TABLE_ROWS, start=1):
        for col_index, value in enumerate(row):
            shape.table.cell(row_index, col_index).text = str(value)

    presentation.save(path)
    return path


def write_zip(directory: Path) -> Path:
    """A plain archive: no OOXML marker members, so it must detect as ZIP."""
    path = directory / "bundle.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "Bundle of reports.\n")
        archive.writestr("records.ndjson", "".join(json.dumps(r) + "\n" for r in RECORDS))
    return path


def _escape_pdf_text(text: str) -> str:
    """Escape a string for a PDF literal, and drop anything outside WinAnsi.

    Helvetica's default encoding is single-byte, so non-Latin characters cannot be
    represented without embedding a font. The fixture text is deliberately ASCII, so
    this only guards against an accidental smart quote creeping in later.
    """
    out = []
    for char in text:
        if char in "()\\":
            out.append("\\" + char)
        elif 32 <= ord(char) < 127:
            out.append(char)
        else:
            out.append(" ")
    return "".join(out)


def _pdf_page_content(lines: list[tuple[str, int, int, int]]) -> bytes:
    """Build a content stream. Each line is (text, x, y, font_size)."""
    parts = []
    for text, x, y, size in lines:
        parts.append(
            f"BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({_escape_pdf_text(text)}) Tj ET"
        )
    return "\n".join(parts).encode("latin-1")


def _write_minimal_pdf(path: Path, pages: list[list[tuple[str, int, int, int]]]) -> Path:
    """Write a valid multi-page PDF using only the base-14 Helvetica font.

    Structure, in object order:
        1  Catalog
        2  Pages tree
        3  Font (Helvetica, no embedding -- one of the base-14 fonts every reader has)
        4..           Page objects
        4+n..         Content streams

    The cross-reference table is byte-offset based, so offsets are recorded while the
    body is assembled rather than computed afterwards.
    """
    objects: list[bytes] = []
    page_count = len(pages)

    first_page_obj = 4
    first_content_obj = first_page_obj + page_count

    kids = " ".join(f"{first_page_obj + i} 0 R" for i in range(page_count))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Count {page_count} /Kids [{kids}] >>".encode("latin-1")
    )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )

    for index in range(page_count):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                "/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {first_content_obj + index} 0 R >>"
            ).encode("latin-1")
        )

    for page_lines in pages:
        stream = _pdf_page_content(page_lines)
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("latin-1") + body + b"\nendobj\n"

    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("latin-1")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")

    path.write_bytes(bytes(out))
    return path


def write_pdf(directory: Path) -> Path:
    """A three-page PDF: prose sections plus a text-positioned table.

    Three pages rather than one so provenance tests can assert that different chunks
    resolve to *different* page numbers -- a single-page document would pass a broken
    page resolver.
    """
    path = directory / "report.pdf"

    def wrap(text: str, width: int = 88) -> list[str]:
        words, lines, current = text.split(), [], ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines

    pages: list[list[tuple[str, int, int, int]]] = []

    # Page 1: title + the first two sections.
    page: list[tuple[str, int, int, int]] = [(TITLE, 60, 780, 18)]
    y = 740
    for heading, body in SECTIONS[:2]:
        page.append((heading, 60, y, 14))
        y -= 24
        for line in wrap(body):
            page.append((line, 60, y, 11))
            y -= 16
        y -= 12
    pages.append(page)

    # Page 2: Results, then the table laid out as positioned text.
    heading, body = SECTIONS[2]
    page = [(heading, 60, 780, 14)]
    y = 750
    for line in wrap(body):
        page.append((line, 60, y, 11))
        y -= 16
    y -= 20
    page.append(("Regional breakdown", 60, y, 12))
    y -= 24
    columns = [60, 200, 320, 440]
    for column_x, column in zip(columns, TABLE_HEADER, strict=True):
        page.append((column, column_x, y, 11))
    y -= 18
    for row in TABLE_ROWS:
        for column_x, value in zip(columns, row, strict=True):
            page.append((str(value), column_x, y, 11))
        y -= 16
    pages.append(page)

    # Page 3: conclusion.
    heading, body = SECTIONS[3]
    page = [(heading, 60, 780, 14)]
    y = 750
    for line in wrap(body):
        page.append((line, 60, y, 11))
        y -= 16
    pages.append(page)

    return _write_minimal_pdf(path, pages)


# --- the corpus -------------------------------------------------------------


def build_corpus(directory: Path, *, include_pdf: bool = True) -> dict[str, Path]:
    """Write every fixture into `directory` and return {name: path}.

    Names are the FormatKind values where they correspond, so a test can iterate
    `corpus.items()` and assert detection directly.
    """
    directory.mkdir(parents=True, exist_ok=True)

    corpus: dict[str, Path] = {
        "markdown": write_markdown(directory),
        "text": write_text(directory),
        "html": write_html(directory),
        "csv": write_csv(directory),
        "json": write_json(directory),
        "ndjson": write_ndjson(directory),
        "yaml": write_yaml(directory),
        "srt": write_srt(directory),
        "vtt": write_vtt(directory),
        "eml": write_eml(directory),
        "image": write_png(directory),
        "docx": write_docx(directory),
        "xlsx": write_xlsx(directory),
        "pptx": write_pptx(directory),
        "zip": write_zip(directory),
        "frontmatter_md": write_markdown_with_frontmatter(directory),
    }

    if include_pdf:
        corpus["pdf"] = write_pdf(directory)

    return corpus


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1] if len(sys.argv) > 1 else "./_fixtures").resolve()
    built = build_corpus(target)
    print(f"wrote {len(built)} fixtures to {target}")
    for name, path in sorted(built.items()):
        print(f"  {name:16s} {path.name:22s} {path.stat().st_size:>9,} bytes")
