"""One handler for every format Docling parses natively.

Ten formats, one `parse()`. That is the point of replacing the POC's if/elif ladder:
PDF, DOCX, XLSX, PPTX, images, HTML, Markdown, plain text, CSV and VTT all produce a
`DoclingDocument`, so they all share the same conversion, the same artifact writing
and the same result assembly. The ladder had a separate branch for each, which is why
adding a format there meant editing three places.

Format-specific notes:

**PPTX -- native, not LibreOffice.** The POC routed every deck through
`soffice --convert-to pdf` and then the PDF pipeline. Docling 2.93 has a native
`MsPowerpointDocumentBackend` (verified: `InputFormat.PPTX` exists and
`PowerpointFormatOption` is a real class). The trade-off, stated plainly: the
soffice detour gives layout analysis, TableFormer table structure and OCR of text
baked into slide bitmaps, which is genuinely richer. The native backend is a
structural XML read -- no models, deterministic, roughly two orders of magnitude
faster, keeps slide text and table cells -- but cannot recover text that exists only
inside a slide image. For a RAG index over decks, native is the right default.
It also avoids the concurrent-`soffice`-profile hazard that forced the POC's
`-env:UserInstallation` workaround.

**Plain text routes to InputFormat.MD.** That is docling's own mapping --
`FormatToExtensions[MD]` includes `txt` -- and the accepted cost is that a `.txt`
line beginning `#` or `-` is read as Markdown structure. Harmless for retrieval.

**VTT has no format option.** It is in `allowed_formats` and picks up docling's
built-in default. Its items carry time provenance (`source[].start_time`) instead of
page provenance, which `provenance.py` handles.
"""

from __future__ import annotations

from graph_rag.parsing import docling_engine
from graph_rag.parsing.artifacts_writer import write_document
from graph_rag.parsing.errors import EmptyDocument
from graph_rag.parsing.formats import FormatKind
from graph_rag.parsing.models import (
    ParseContext,
    ParsedDocument,
    ParsedImage,
    ParseRequest,
)
from graph_rag.parsing.provenance import has_page_provenance, page_count
from graph_rag.parsing.registry import register


@register
class DoclingNativeParser:
    """Handles every format with a non-None `docling_format` in the FORMATS table."""

    name = "docling_native"
    version = 1
    priority = 0
    claims = frozenset(
        {
            FormatKind.PDF,
            FormatKind.DOCX,
            FormatKind.XLSX,
            FormatKind.PPTX,
            FormatKind.IMAGE,
            FormatKind.HTML,
            FormatKind.MARKDOWN,
            FormatKind.TEXT,
            FormatKind.CSV,
            FormatKind.VTT,
        }
    )

    def parse(self, request: ParseRequest, ctx: ParseContext) -> ParsedDocument:
        log = ctx.log.bind(handler=self.name, kind=request.kind.value)

        outcome = docling_engine.convert(request.source_path, request.kind)
        doc = outcome.document
        assert doc is not None  # convert() raises rather than returning ok=False

        written = write_document(doc, request.sha256, log)

        if not written.markdown_chars:
            # A skip, not a success. The POC reported `done` with zero chunks, which
            # is indistinguishable from a working document nobody can retrieve.
            raise EmptyDocument(
                f"{request.label}: docling produced no text "
                f"(status={outcome.status}, pages={outcome.page_count})"
            )

        docling_dict = doc.export_to_dict()
        pages = page_count(docling_dict) or outcome.page_count or None
        # xlsx/csv/md/txt genuinely have no pages, and transcripts have times instead.
        # Recording None is the honest answer; PageSource.UNKNOWN follows from it.
        if not has_page_provenance(docling_dict):
            pages = pages if request.kind in _PAGED_KINDS else None

        warnings: list[str] = []
        if outcome.partial:
            warnings.append(
                f"docling returned partial_success: {'; '.join(outcome.errors)[:300]}"
            )

        return ParsedDocument(
            sha256=request.sha256,
            original_filename=request.original_filename,
            byte_size=request.byte_size,
            mime_type=request.detected.mime,
            doc_format=request.kind.value,
            page_count=pages,
            artifact_dir=written.artifact_dir,
            content_md_path=written.content_md_path,
            docling_json_path=written.docling_json_path,
            original_path="",  # filled in by the orchestrator, which owns the original
            images=tuple(
                ParsedImage(ordinal=ordinal, rel_path=rel_path, page_no=page_no)
                for ordinal, rel_path, page_no in written.images
            ),
            handler=self.name,
            handler_version=self.version,
            engine_fingerprint=docling_engine.engine_fingerprint(),
            docling_status=outcome.status,
            warnings=tuple(warnings),
        )


_PAGED_KINDS = frozenset({FormatKind.PDF, FormatKind.IMAGE, FormatKind.PPTX})
"""Formats where a page count is meaningful even without per-item provenance.

PPTX pages are slides; images are a single page. DOCX is deliberately absent: docling
reports no page count for it, because pagination is a rendering decision rather than
a property of the file.
"""
