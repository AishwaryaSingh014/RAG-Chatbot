"""SubRip (.srt) -> WebVTT -> Docling.

Docling has no SRT backend. `InputFormat` has VTT but not SRT, and
`WebVTTDocumentBackend.is_valid()` is literally a signature check on the content, so
an SRT file handed to the VTT backend is rejected outright.

Normalising rather than hand-rolling a parser is the right call: docling-core already
models cues, voice spans and formatting, and its VTT items carry
`source: [{"kind": "track", "start_time": ..., "end_time": ..., "voice": ...}]`, which
`provenance.py` reads as time provenance in place of page provenance. Writing our own
SRT parser would produce a synthetic document with none of that.

The conversion itself is three mechanical changes:
  1. prepend the `WEBVTT` signature
  2. `,` -> `.` in the milliseconds field of timestamp lines
  3. keep the numeric cue index as the WebVTT cue identifier (legal in WebVTT, and it
     preserves the original numbering for citation)

The normalised text is persisted as `normalized.vtt` next to the other artifacts,
because "why did cue 12 come out wrong" is otherwise unanswerable.
"""

from __future__ import annotations

import re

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
from graph_rag.storage import artifacts

# 00:00:01,000 --> 00:00:04,000   (also tolerates the 2-field MM:SS,mmm form)
_TIMESTAMP_LINE = re.compile(
    r"^(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}[,.]\d{1,3})(?P<rest>.*)$"
)

NORMALIZED_VTT_NAME = "normalized.vtt"


def srt_to_webvtt(text: str) -> str:
    """Convert SubRip text to WebVTT text.

    Total by design: anything that is not a timestamp line passes through untouched,
    so a malformed cue degrades to a cue docling will skip rather than raising here.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = ["WEBVTT", ""]

    for line in lines:
        match = _TIMESTAMP_LINE.match(line.strip())
        if match is None:
            out.append(line)
            continue
        # WebVTT requires a dot before the milliseconds; SubRip uses a comma. The
        # timestamps must also be zero-padded to HH:MM:SS.mmm for WebVTT.
        start = _normalise_timestamp(match.group("start"))
        end = _normalise_timestamp(match.group("end"))
        out.append(f"{start} --> {end}{match.group('rest')}")

    normalised = "\n".join(out)
    if not normalised.endswith("\n"):
        normalised += "\n"
    return normalised


def _normalise_timestamp(stamp: str) -> str:
    """`MM:SS,mmm` or `HH:MM:SS,mmm` -> `HH:MM:SS.mmm`."""
    stamp = stamp.replace(",", ".")
    clock, _, millis = stamp.partition(".")
    parts = clock.split(":")
    if len(parts) == 2:
        parts = ["00", *parts]
    hours, minutes, seconds = (part.zfill(2) for part in parts)
    return f"{hours}:{minutes}:{seconds}.{millis.ljust(3, '0')[:3]}"


@register
class SrtParser:
    """SubRip subtitles, normalised to WebVTT and then parsed by Docling."""

    name = "transcript_srt"
    version = 1
    priority = 0
    claims = frozenset({FormatKind.SRT})

    def parse(self, request: ParseRequest, ctx: ParseContext) -> ParsedDocument:
        log = ctx.log.bind(handler=self.name)

        raw = request.source_path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            # SRT files in the wild are frequently cp1252 or latin-1.
            text = raw.decode("utf-8", errors="replace")
            log.warning("srt_decoded_with_replacement", filename=request.original_filename)

        normalised = srt_to_webvtt(text)
        if normalised.strip() == "WEBVTT":
            raise EmptyDocument(f"{request.label}: no cues found")

        # Persist the normalised form for debuggability BEFORE converting, so a
        # docling failure still leaves the intermediate to inspect.
        vtt_path = artifacts.parsed_dir(request.sha256) / NORMALIZED_VTT_NAME
        artifacts.write_text(vtt_path, normalised)

        # The stream name MUST end in .vtt: docling re-runs its own format guess on
        # whatever it is handed, so the extension here is load-bearing.
        outcome = docling_engine.convert(
            ("normalized.vtt", normalised.encode("utf-8")), FormatKind.VTT
        )
        doc = outcome.document
        if doc is None:  # pragma: no cover - convert() raises instead
            raise ParseFailed(f"{request.label}: VTT conversion produced no document")

        written = write_document(doc, request.sha256, log)
        if not written.markdown_chars:
            raise EmptyDocument(f"{request.label}: transcript produced no text")

        return ParsedDocument(
            sha256=request.sha256,
            original_filename=request.original_filename,
            byte_size=request.byte_size,
            mime_type=request.detected.mime,
            doc_format=request.kind.value,
            # Transcripts have time provenance, not pages. None is the honest answer.
            page_count=None,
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
            docling_status=outcome.status,
        )
