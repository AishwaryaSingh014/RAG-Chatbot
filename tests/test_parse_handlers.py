"""Tier 3: real Docling parses of generated documents. Loads models, so `@slow`.

These are the tests that would have caught the POC's two structural defects:

* `test_docling_json_never_contains_embedded_images` -- `export_to_dict()` embeds
  pictures as base64 data URIs by default. For a 5-figure PDF that is ~1.8 MB of JSON
  re-read on every chunking run.
* `test_pictures_are_written_exactly_once` -- combining our own extraction with
  `save_as_json(artifacts_dir=...)` produced two copies of every image, which is the
  same double-storage mistake as the POC's `_table_N.md` files.

Plus the one that makes page citations possible at all:
`test_pdf_items_carry_page_provenance`.

No database and no HTTP: this exercises `parsing/` on its own.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from graph_rag.parsing import provenance
from graph_rag.parsing.errors import ParseSkipped
from graph_rag.parsing.formats import FormatKind
from graph_rag.parsing.orchestrator import parse_local
from graph_rag.storage import artifacts

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def parsed_pdf(corpus: dict[str, Path], tmp_path_factory: pytest.TempPathFactory):
    """Parse the generated PDF once for the whole module.

    Module-scoped because a Docling conversion costs seconds; monkeypatch is
    function-scoped, so ARTIFACT_ROOT is set directly here instead.
    """
    from graph_rag.config import settings

    root = tmp_path_factory.mktemp("pdf_artifacts")
    original = settings.ARTIFACT_ROOT
    settings.ARTIFACT_ROOT = str(root)
    try:
        yield parse_local(corpus["pdf"])
    finally:
        settings.ARTIFACT_ROOT = original


def test_pdf_parses_to_multiple_pages(parsed_pdf) -> None:
    assert parsed_pdf.doc_format == FormatKind.PDF.value
    assert parsed_pdf.handler == "docling_native"
    assert parsed_pdf.docling_status == "success"
    # The fixture is deliberately three pages: a single-page document would let a
    # broken page resolver pass.
    assert parsed_pdf.page_count == 3


def test_pdf_writes_content_md_and_docling_json(parsed_pdf) -> None:
    markdown = artifacts.read_text(parsed_pdf.content_md_path)
    docling = artifacts.load_json(parsed_pdf.docling_json_path)

    assert "Quarterly Platform Report" in markdown
    assert "Introduction" in markdown
    assert docling["schema_name"] == "DoclingDocument"
    assert docling["texts"], "expected text items"
    assert docling["pages"], "expected a pages map"


def test_pdf_items_carry_page_provenance(parsed_pdf) -> None:
    """The reason `docling.json` is persisted at all.

    The POC kept only the Markdown, which discards `prov`, so no chunk could ever cite
    a page. Asserting more than one distinct page matters: a resolver that returns 1
    for everything would satisfy a weaker check.
    """
    docling = artifacts.load_json(parsed_pdf.docling_json_path)
    items = provenance.read_items(docling)

    assert items
    assert provenance.has_page_provenance(docling)

    pages = {item.page_no for item in items if item.page_no is not None}
    assert len(pages) > 1, f"expected items across several pages, got {pages}"
    assert min(pages) == 1


def test_docling_json_never_contains_embedded_images(
    corpus: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`export_to_dict()` embeds pictures as base64 by default -- megabytes per document.

    Uses the PNG fixture, since it is guaranteed to produce a picture item.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    parsed = parse_local(corpus["image"])

    raw = artifacts.absolute(parsed.docling_json_path).read_bytes()
    assert b"base64," not in raw, "docling.json must reference images, never embed them"

    # And the reference must actually point at a file that exists.
    docling = json.loads(raw)
    for picture in docling.get("pictures", []):
        uri = (picture.get("image") or {}).get("uri")
        if uri:
            assert not uri.startswith("data:")
            resolved = artifacts.absolute(f"{parsed.artifact_dir}/{uri}")
            assert resolved.is_file(), f"dangling image reference: {uri}"


def test_pictures_are_written_exactly_once(
    corpus: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: `save_as_json(artifacts_dir=...)` writes its own copy of every image.

    Combined with our own extraction that produced ten files for five figures -- the
    same double-storage mistake as the POC's per-table markdown files.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    parsed = parse_local(corpus["image"])

    on_disk = sorted(artifacts.images_dir(parsed.sha256).glob("*.png"))
    assert len(on_disk) == len(parsed.images), (
        f"{len(on_disk)} files on disk but {len(parsed.images)} recorded -- "
        "something is writing images twice"
    )
    # Ordinal-named, so the HTTP route takes an integer rather than a user path.
    assert [path.name for path in on_disk] == [
        f"{index:04d}.png" for index in range(len(on_disk))
    ]


def test_no_per_table_artifact_files_are_written(parsed_pdf) -> None:
    """Tables live inline in content.md and structurally in docling.json. Nowhere else.

    The POC wrote `_table_N.md` as well, so every table was embedded twice and the two
    copies competed at retrieval time.
    """
    directory = artifacts.absolute(parsed_pdf.artifact_dir)
    names = {path.name for path in directory.iterdir()}
    assert not any("table" in name for name in names), names
    assert names >= {"content.md", "docling.json"}


def test_no_part_files_are_left_behind(parsed_pdf) -> None:
    root = artifacts.artifact_root()
    assert list(root.rglob("*.part")) == []


@pytest.mark.parametrize(
    ("fixture_name", "expected_kind", "expected_handler"),
    [
        ("docx", FormatKind.DOCX, "docling_native"),
        ("xlsx", FormatKind.XLSX, "docling_native"),
        ("pptx", FormatKind.PPTX, "docling_native"),
        ("html", FormatKind.HTML, "docling_native"),
        ("markdown", FormatKind.MARKDOWN, "docling_native"),
        ("csv", FormatKind.CSV, "docling_native"),
        ("vtt", FormatKind.VTT, "docling_native"),
        ("srt", FormatKind.SRT, "transcript_srt"),
        ("json", FormatKind.JSON, "structured_data"),
        ("ndjson", FormatKind.NDJSON, "structured_data"),
        ("yaml", FormatKind.YAML, "structured_data"),
    ],
)
def test_every_phase_1_format_parses_to_artifacts(
    corpus: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_name: str,
    expected_kind: FormatKind,
    expected_handler: str,
) -> None:
    """One test covering every phase-1 format, routed through the registry.

    This is what the POC's if/elif ladder made hard: adding a format there meant three
    coordinated edits, and nothing verified the format was reachable end to end.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    parsed = parse_local(corpus[fixture_name])

    assert parsed.doc_format == expected_kind.value
    assert parsed.handler == expected_handler

    markdown = artifacts.read_text(parsed.content_md_path)
    assert markdown.strip(), f"{fixture_name} produced empty content.md"

    docling = artifacts.load_json(parsed.docling_json_path)
    assert docling["schema_name"] == "DoclingDocument"

    # Every format satisfies the same downstream invariant, which is exactly why
    # structured.py renders to Markdown and feeds it back through Docling rather than
    # hand-building a document.
    assert provenance.read_items(docling), f"{fixture_name} produced no docling items"


def test_srt_is_normalised_to_webvtt_and_keeps_time_provenance(
    corpus: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docling has no SRT backend, and `WebVTTDocumentBackend.is_valid()` is a
    signature check -- so the normalisation is required, not stylistic.

    Transcripts get time provenance in place of page provenance, which is why
    `page_count` is None rather than a fabricated 1.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    parsed = parse_local(corpus["srt"])

    normalised = artifacts.absolute(f"{parsed.artifact_dir}/normalized.vtt").read_text()
    assert normalised.startswith("WEBVTT")
    assert "-->" in normalised
    assert ",000 -->" not in normalised, "commas must become dots for WebVTT"

    assert parsed.page_count is None

    docling = artifacts.load_json(parsed.docling_json_path)
    timed = [item for item in provenance.read_items(docling) if item.start_time is not None]
    assert timed, "expected cue time provenance"
    assert timed[0].start_time == 0.0
    assert timed[0].end_time == 4.0


def test_arbitrary_json_never_reaches_the_docling_json_backend(
    corpus: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.json` maps to InputFormat.JSON_DOCLING, whose backend expects a serialised
    DoclingDocument and rejects ordinary JSON. `docling_format=None` makes that
    unreachable; this asserts the resulting document is genuinely ours.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    parsed = parse_local(corpus["json"])

    markdown = artifacts.read_text(parsed.content_md_path)

    # The renderer turns a list of flat dicts into one GFM table. Compared with
    # whitespace collapsed, because the round-trip back through Docling re-serialises
    # the table with padded cells (`|   id | region   |`).
    collapsed = " ".join(markdown.split())
    assert "| id | region | documents | latency_ms | precision |" in collapsed
    assert "north" in markdown
    assert parsed.handler == "structured_data"


def test_an_empty_file_is_skipped_not_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deliberate no-op, so it must be a skip carrying a queryable code -- not a
    failure with the reason buried in prose, which is what the POC did.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")

    with pytest.raises(ParseSkipped) as excinfo:
        parse_local(empty)
    assert excinfo.value.code.value == "empty_document"


def test_the_same_bytes_under_two_names_share_one_stored_original(
    corpus: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Content-addressed identity, from the direction the POC got wrong.

    Its storage key was the filename, so two different files named report.pdf
    collided. Here identity is the hash, so the same bytes under different names are
    one document -- and different bytes under the same name are two.
    """
    monkeypatch.setattr(
        "graph_rag.config.settings.ARTIFACT_ROOT", str(tmp_path / "artifacts")
    )
    copy = tmp_path / "renamed.md"
    copy.write_bytes(corpus["markdown"].read_bytes())

    first = parse_local(corpus["markdown"])
    second = parse_local(copy)

    assert first.sha256 == second.sha256
    assert first.original_path == second.original_path
    assert first.artifact_dir == second.artifact_dir
