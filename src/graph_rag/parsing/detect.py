"""Format detection: magic bytes, then container probe, then sniffer, then extension.

The POC detected format with `os.path.splitext(filename)[1].lower()` and nothing
else. It had `filetype` in requirements.txt and never imported it. Consequences it
actually shipped: a mislabelled file was routed to the wrong backend, an
extensionless file could not be handled at all, and `.doc`/`.xls` were allowlisted
and fell through to Docling, which cannot read legacy OLE binaries.

The order here is deliberate, strongest evidence first:

1. **Magic bytes** (`filetype`) -- unforgeable for PDF, images, zip, 7z, gzip.
2. **Container probe** -- magic bytes only get you as far as "this is a zip" or
   "this is OLE2". Which zip (docx? xlsx? pptx? odt? plain zip?) and which OLE2
   (doc? xls? ppt? Outlook msg?) needs a look inside.
3. **Content sniffer** -- for text formats magic bytes cannot see: json, ndjson,
   srt, vtt, yaml, html.
4. **Extension** -- last, and only when nothing above spoke.

Disagreements are recorded rather than hidden. `DetectedFormat.disagreement` and
`.confidence` are persisted and logged, so "we thought this .docx was really a PDF"
is queryable instead of being a mystery mis-parse.

The client's `Content-Type` header is captured for the record and **never** used for
routing. It is trivially wrong (browsers guess from the extension) and trivially
forged.

Docling has its own detection (`filetype.guess_mime` -> extension map -> OOXML zip
inspection -> html/csv sniff -> text/plain), but it is entirely private inside
`_DocumentConversionInput`. We reimplement and reuse only the public tables.
"""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

import filetype

from graph_rag.parsing.formats import (
    BY_EXTENSION,
    BY_MAGIC_MIME,
    FORMATS,
    FormatKind,
    FormatSpec,
)

Detector = Literal[
    "magic", "extension", "magic+extension", "container_probe", "content_sniff", "none"
]
Confidence = Literal["high", "medium", "low"]

# OOXML and ODF are both zips. These member paths identify which is which.
_ZIP_MARKERS: tuple[tuple[str, FormatKind], ...] = (
    ("word/document.xml", FormatKind.DOCX),
    ("xl/workbook.xml", FormatKind.XLSX),
    ("ppt/presentation.xml", FormatKind.PPTX),
)

# ODF stores its type in a `mimetype` member, which must be the first entry.
_ODF_MIMETYPES: dict[bytes, FormatKind] = {
    b"application/vnd.oasis.opendocument.text": FormatKind.ODT,
    b"application/vnd.oasis.opendocument.spreadsheet": FormatKind.ODS,
    b"application/vnd.oasis.opendocument.presentation": FormatKind.ODP,
}

# OLE2 stream names that identify the legacy Office application. Outlook .msg files
# are also OLE2, which is exactly why extension-only detection confused them.
_OLE2_STREAMS: tuple[tuple[str, FormatKind], ...] = (
    ("WordDocument", FormatKind.DOC),
    ("Workbook", FormatKind.XLS),
    ("Book", FormatKind.XLS),
    ("PowerPoint Document", FormatKind.PPT),
    ("__properties_version1.0", FormatKind.MSG),
    ("__substg1.0_", FormatKind.MSG),
)

_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"

WEAK_SNIFF_PRIORITY = 50
"""Sniffers at or above this priority are too permissive to override an extension.

Only YAML qualifies today, and it earns it: `sniff_yaml` matches any `key: value`
text and any document starting with `---`. Since Markdown frontmatter starts with
`---`, without this rule every `notes.md` with frontmatter is detected as YAML.

A weak sniffer still wins when the extension is unknown -- it is better evidence
than nothing. It only loses a direct conflict with a recognised extension.
"""


@dataclass(frozen=True, slots=True)
class DetectedFormat:
    kind: FormatKind
    mime: str
    extension: str
    """Normalised, no leading dot, "" when the filename had none."""
    detector: Detector
    magic_mime: str | None = None
    ext_mime: str | None = None
    declared_mime: str | None = None
    """What the client claimed. Recorded, never routed on."""
    disagreement: bool = False
    confidence: Confidence = "low"
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_known(self) -> bool:
        return self.kind is not FormatKind.UNKNOWN


class UndetectableFormat(Exception):
    """Nothing identified the bytes. The caller turns this into HTTP 415."""

    def __init__(self, filename: str, extension: str) -> None:
        self.filename = filename
        self.extension = extension
        super().__init__(
            f"could not identify {filename!r} from its content or its "
            f"extension ({extension or 'none'})"
        )


def normalise_extension(filename: str | None) -> str:
    """The lowercase extension of `filename`, without the dot.

    `PurePosixPath` and not `os.path`: an upload filename may contain Windows
    separators, and we want its *last* component regardless of platform. The result
    is only ever used as a dict key, never as a path component.
    """
    if not filename:
        return ""
    name = filename.replace("\\", "/")
    return PurePosixPath(name).suffix.lower().lstrip(".")


# --- container probes -------------------------------------------------------


def _probe_zip(head: bytes, path: Path | None) -> tuple[FormatKind | None, str]:
    """Look inside a zip to see whether it is really an OOXML or ODF document.

    Prefers the real file when we have one, because the 64 KiB head is often not
    enough to hold the central directory of a large docx.
    """
    source: object
    if path is not None and path.exists():
        source = path
    else:
        source = io.BytesIO(head)

    try:
        with zipfile.ZipFile(source) as archive:  # type: ignore[arg-type]
            names = set(archive.namelist())

            for marker, kind in _ZIP_MARKERS:
                if marker in names:
                    return kind, f"zip member {marker!r} -> {kind}"

            if "mimetype" in names:
                declared = archive.read("mimetype").strip()
                if kind := _ODF_MIMETYPES.get(declared):
                    return kind, f"odf mimetype {declared.decode()!r} -> {kind}"

            return FormatKind.ZIP, "zip with no office marker -> plain archive"
    except (zipfile.BadZipFile, OSError, KeyError):
        # A truncated head is the common cause, not a corrupt file. Fall through
        # to the extension rather than rejecting the upload outright.
        return None, "zip central directory unreadable from the available bytes"


def _probe_ole2(head: bytes, path: Path | None) -> tuple[FormatKind | None, str]:
    """Distinguish legacy Office documents from Outlook .msg, both OLE2 containers."""
    try:
        import olefile
    except ImportError:  # pragma: no cover - olefile is a hard dependency
        return None, "olefile unavailable; cannot disambiguate OLE2"

    source: object = path if path is not None and path.exists() else io.BytesIO(head)
    try:
        if not olefile.isOleFile(source):  # type: ignore[arg-type]
            return None, "not a valid OLE2 container"
        with olefile.OleFileIO(source) as ole:  # type: ignore[arg-type]
            entries = ["/".join(entry) for entry in ole.listdir()]
    except Exception:  # noqa: BLE001 - olefile raises a variety of IO/struct errors
        return None, "OLE2 directory unreadable from the available bytes"

    for stream, kind in _OLE2_STREAMS:
        if any(entry.startswith(stream) or entry == stream for entry in entries):
            return kind, f"ole2 stream {stream!r} -> {kind}"
    return None, "OLE2 container with no recognised stream"


# --- the main entry point ---------------------------------------------------


def detect_format(
    head: bytes,
    filename: str | None = None,
    declared_mime: str | None = None,
    *,
    path: Path | None = None,
) -> DetectedFormat:
    """Identify `head` (the first N KiB of a file). Never raises for unknown input.

    `path`, when given, lets the zip and OLE2 probes read the whole file, which they
    need for large OOXML documents whose central directory sits at the end.

    Returns `FormatKind.UNKNOWN` rather than raising; the caller decides whether
    that is a 415. `detect_or_raise` is the raising variant.
    """
    notes: list[str] = []
    extension = normalise_extension(filename)
    ext_spec: FormatSpec | None = BY_EXTENSION.get(extension)
    ext_mime = ext_spec.canonical_mime if ext_spec else None

    magic_mime: str | None = None
    if head:
        try:
            guess = filetype.guess(head)
            magic_mime = guess.mime if guess else None
        except Exception:  # noqa: BLE001 - filetype should not raise, but it is data-driven
            magic_mime = None

    magic_spec: FormatSpec | None = BY_MAGIC_MIME.get(magic_mime) if magic_mime else None

    # --- 1 + 2. magic bytes, refined by a container probe --------------------
    container: str | None = None
    probed: FormatKind | None = None
    probe_ran = False

    if head.startswith(_ZIP_MAGIC) or magic_mime == "application/zip":
        probe_ran = True
        container = "zip"
        probed, note = _probe_zip(head, path)
        notes.append(note)
    elif head.startswith(_OLE2_MAGIC):
        probe_ran = True
        container = "ole2"
        probed, note = _probe_ole2(head, path)
        notes.append(note)

    if probed is not None:
        return _finalise(
            kind=probed,
            detector="container_probe",
            extension=extension,
            magic_mime=magic_mime,
            ext_mime=ext_mime,
            declared_mime=declared_mime,
            ext_kind=ext_spec.kind if ext_spec else None,
            notes=notes,
            container=container,
        )

    if probe_ran:
        # The probe could not read the container's directory -- almost always because
        # the 64 KiB head does not reach the central directory of a large OOXML file,
        # not because the file is corrupt. If the extension names a format in the
        # same container family, that is now the best evidence available. Returning
        # the generic container kind here would route a valid .docx to the archive
        # handler.
        if ext_spec is not None and ext_spec.container == container:
            notes.append(
                f"container probe inconclusive; extension says {ext_spec.kind} "
                f"which is also {container}, so trusting it"
            )
            return _finalise(
                kind=ext_spec.kind,
                detector="extension",
                extension=extension,
                magic_mime=magic_mime,
                ext_mime=ext_mime,
                declared_mime=declared_mime,
                ext_kind=ext_spec.kind,
                notes=notes,
                container=container,
            )
        if magic_spec is not None:
            return _finalise(
                kind=magic_spec.kind,
                detector="magic",
                extension=extension,
                magic_mime=magic_mime,
                ext_mime=ext_mime,
                declared_mime=declared_mime,
                ext_kind=ext_spec.kind if ext_spec else None,
                notes=notes,
                container=container,
            )

    if magic_spec is not None:
        return _finalise(
            kind=magic_spec.kind,
            detector="magic",
            extension=extension,
            magic_mime=magic_mime,
            ext_mime=ext_mime,
            declared_mime=declared_mime,
            ext_kind=ext_spec.kind if ext_spec else None,
            notes=notes,
            container=magic_spec.container,
        )

    # --- 3. content sniffers for text formats --------------------------------
    # Two-level ordering, both deliberate:
    #   1. the extension's own sniffer first, so a .jsonl whose head also satisfies
    #      sniff_json is not stolen by JSON;
    #   2. then by FormatSpec.sniff_priority, so specific formats beat permissive
    #      ones regardless of where they sit in the table. Without this, RFC822
    #      email headers are claimed by sniff_yaml -- they are `Key: value` lines --
    #      and every .eml is detected as YAML.
    candidates: list[FormatSpec] = []
    if ext_spec is not None and ext_spec.sniffer is not None:
        candidates.append(ext_spec)
    candidates.extend(
        sorted(
            (spec for spec in FORMATS if spec.sniffer is not None and spec is not ext_spec),
            key=lambda spec: (spec.sniff_priority, spec.kind.value),
        )
    )

    for spec in candidates:
        assert spec.sniffer is not None
        try:
            matched = spec.sniffer(head)
        except Exception:  # noqa: BLE001 - a sniffer must never break detection
            matched = False
        if not matched:
            continue

        # A permissive sniffer does not get to overrule a recognised extension.
        # Without this, `notes.md` with YAML frontmatter (which starts with `---`,
        # so sniff_yaml matches) is detected as YAML.
        if (
            spec.sniff_priority >= WEAK_SNIFF_PRIORITY
            and ext_spec is not None
            and ext_spec.kind is not spec.kind
        ):
            notes.append(
                f"weak sniffer matched {spec.kind} but the extension says "
                f"{ext_spec.kind}; keeping the extension"
            )
            return _finalise(
                kind=ext_spec.kind,
                detector="extension",
                extension=extension,
                magic_mime=magic_mime,
                ext_mime=ext_mime,
                declared_mime=declared_mime,
                ext_kind=ext_spec.kind,
                notes=notes,
            )

        notes.append(f"content sniffer matched {spec.kind}")
        return _finalise(
            kind=spec.kind,
            detector="content_sniff",
            extension=extension,
            magic_mime=magic_mime,
            ext_mime=ext_mime,
            declared_mime=declared_mime,
            ext_kind=ext_spec.kind if ext_spec else None,
            notes=notes,
        )

    # --- 4. extension, last resort -------------------------------------------
    if ext_spec is not None:
        notes.append("nothing in the content identified this; trusting the extension")
        return _finalise(
            kind=ext_spec.kind,
            detector="extension",
            extension=extension,
            magic_mime=magic_mime,
            ext_mime=ext_mime,
            declared_mime=declared_mime,
            ext_kind=ext_spec.kind,
            notes=notes,
        )

    # Printable bytes with no other signal: treat as plain text rather than
    # rejecting. This is also docling's own fallback.
    if head and _looks_like_text(head):
        notes.append("printable content with no signature or known extension")
        return _finalise(
            kind=FormatKind.TEXT,
            detector="content_sniff",
            extension=extension,
            magic_mime=magic_mime,
            ext_mime=ext_mime,
            declared_mime=declared_mime,
            ext_kind=None,
            notes=notes,
        )

    return DetectedFormat(
        kind=FormatKind.UNKNOWN,
        mime="application/octet-stream",
        extension=extension,
        detector="none",
        magic_mime=magic_mime,
        ext_mime=ext_mime,
        declared_mime=declared_mime,
        confidence="low",
        notes=tuple(notes),
    )


def detect_or_raise(
    head: bytes,
    filename: str | None = None,
    declared_mime: str | None = None,
    *,
    path: Path | None = None,
) -> DetectedFormat:
    """`detect_format`, raising `UndetectableFormat` instead of returning UNKNOWN."""
    detected = detect_format(head, filename, declared_mime, path=path)
    if not detected.is_known:
        raise UndetectableFormat(filename or "<unnamed>", detected.extension)
    return detected


def _looks_like_text(head: bytes, threshold: float = 0.90) -> bool:
    """Heuristic: mostly-printable, no NUL bytes.

    A NUL byte is decisive -- no text encoding we accept produces one -- so it
    short-circuits before the ratio is computed.
    """
    sample = head[:8192]
    if b"\x00" in sample:
        return False
    printable = sum(1 for byte in sample if byte in (9, 10, 13) or 32 <= byte < 127)
    return printable / len(sample) >= threshold


def _finalise(
    *,
    kind: FormatKind,
    detector: Detector,
    extension: str,
    magic_mime: str | None,
    ext_mime: str | None,
    declared_mime: str | None,
    ext_kind: FormatKind | None,
    notes: list[str],
    container: str | None = None,
) -> DetectedFormat:
    """Assemble the result, reconciling content evidence against the extension.

    Reconciliation is the point. When content and extension disagree the content
    wins -- it cannot be renamed -- but the disagreement is recorded so it can be
    logged and inspected. Silent disagreement is how the POC mis-parsed files.
    """
    spec = next((s for s in FORMATS if s.kind is kind), None)
    mime = spec.canonical_mime if spec else "application/octet-stream"

    disagreement = ext_kind is not None and ext_kind is not kind
    if disagreement:
        notes.append(
            f"extension suggested {ext_kind} but the content says {kind}; "
            "trusting the content"
        )

    if detector in ("magic", "container_probe"):
        confidence: Confidence = "medium" if disagreement else "high"
    elif detector == "content_sniff":
        confidence = "medium" if not disagreement else "low"
    else:  # extension only
        confidence = "low"

    if detector == "magic" and ext_kind is kind:
        detector = "magic+extension"

    if container:
        notes.append(f"container: {container}")

    return DetectedFormat(
        kind=kind,
        mime=mime,
        extension=extension,
        detector=detector,
        magic_mime=magic_mime,
        ext_mime=ext_mime,
        declared_mime=declared_mime,
        disagreement=disagreement,
        confidence=confidence,
        notes=tuple(notes),
    )
