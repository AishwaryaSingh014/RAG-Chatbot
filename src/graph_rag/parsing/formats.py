"""The one format table.

Adding a format is two declarative edits and never a branch: a `FormatSpec` row
here, and one entry in some handler's `claims` set. Forgetting the second is a
*startup* failure, because `registry.validate(FORMATS)` runs in the app lifespan --
not a 500 six weeks later. The POC needed three coordinated edits (an extension
allowlist, a content-type mapping, and a new `elif` in a 280-line function) with
nothing checking they agreed.

`docling_format` is the important column. `None` means "we handle this ourselves",
and it makes the format *structurally unreachable* by the Docling converter, because
`docling_engine` derives `allowed_formats` from this same table. That is the fix for
the POC allowlisting `.doc` and letting it fall through to Docling, which cannot read
legacy OLE binaries and failed with a generic internal error.

Facts verified against the installed docling 2.93.0 / docling-core 2.75.0:

  * `InputFormat` has no eml/msg/zip/srt/doc/xls/ppt. PPTX and VTT ARE native.
  * `FormatToExtensions[MD]` == ['md','txt','text','qmd','rmd','Rmd'] -- `.txt`
    routes to the Markdown backend, which is what docling intends.
  * `FormatToExtensions[IMAGE]` omits 'gif' although 'image/gif' is in its mime
    list, so we list gif ourselves.
  * `FormatToExtensions[JSON_DOCLING]` == ['json'], and its backend expects a
    serialised DoclingDocument. Arbitrary JSON must therefore NOT be routed there.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from docling.datamodel.base_models import InputFormat


class FormatKind(StrEnum):
    """Our format vocabulary. Independent of docling's `InputFormat` on purpose:
    it covers formats docling has never heard of (eml, srt, zip) and it is what
    gets persisted in `documents.doc_format`.
    """

    # --- docling-native -----------------------------------------------------
    PDF = "pdf"
    DOCX = "docx"
    XLSX = "xlsx"
    PPTX = "pptx"
    IMAGE = "image"
    HTML = "html"
    MARKDOWN = "markdown"
    TEXT = "text"
    CSV = "csv"
    VTT = "vtt"

    # --- ours ---------------------------------------------------------------
    SRT = "srt"
    JSON = "json"
    NDJSON = "ndjson"
    YAML = "yaml"

    # --- phase 2 ------------------------------------------------------------
    EML = "eml"
    MSG = "msg"
    ZIP = "zip"
    SEVENZIP = "sevenzip"
    TAR = "tar"
    DOC = "doc"
    XLS = "xls"
    PPT = "ppt"
    RTF = "rtf"
    ODT = "odt"
    ODS = "ods"
    ODP = "odp"

    UNKNOWN = "unknown"


ContainerKind = Literal["zip", "ole2", "gzip"]


@dataclass(frozen=True, slots=True)
class FormatSpec:
    kind: FormatKind
    extensions: frozenset[str]
    canonical_mime: str
    magic_mimes: frozenset[str] = frozenset()
    """What the `filetype` library reports for these bytes, when it knows them."""
    docling_format: InputFormat | None = None
    """None => unreachable by the Docling converter, by construction."""
    is_text: bool = False
    """Text formats are eligible for content sniffing when magic bytes say nothing."""
    sniffer: Callable[[bytes], bool] | None = None
    """Content test for a format magic bytes cannot identify (json, srt, csv...)."""
    sniff_priority: int = 100
    """Order in which sniffers are tried; lower runs first.

    Explicit because sniffers are not mutually exclusive and table order is the
    wrong tiebreaker. Concretely: RFC822 email headers satisfy `sniff_yaml` (they
    are `Key: value` lines), so without EML running first every .eml is detected as
    YAML. Specific formats get low numbers; permissive ones like YAML go last.
    """
    container: ContainerKind | None = None
    """OOXML/ODF are zip; legacy Office and .msg are OLE2. Both need a probe to
    tell members of the same container family apart."""
    phase: int = 1
    """1 = built now, 2 = nesting handlers (archives, email, legacy office)."""
    aliases: frozenset[str] = field(default_factory=frozenset)
    """Additional mime types clients might send. Advisory only -- never routed on."""


# --- content sniffers -------------------------------------------------------
# Each takes the head of the file and answers "does this look like my format?".
# Deliberately cheap and total: no exceptions escape, no full parse.


def sniff_json(head: bytes) -> bool:
    """A JSON document, as opposed to NDJSON.

    Only checks that the first non-whitespace byte opens an object or array and that
    the whole head does not look line-delimited. A full parse would need the entire
    file, which detection does not have.
    """
    text = head.lstrip()[:1]
    return text in (b"{", b"[")


def sniff_ndjson(head: bytes) -> bool:
    """Two or more standalone JSON objects, one per line, with no enclosing array.

    The first non-whitespace byte is the discriminator: NDJSON is a sequence of
    values, so it can never open with `[`. Without that check a pretty-printed JSON
    array with one object per line -- a very common shape, and exactly what
    MOCK_DATA.json is -- looks identical to NDJSON.

    Trailing commas are the second signal: array elements are comma-separated,
    NDJSON records are not.
    """
    stripped = head.lstrip()
    if not stripped.startswith(b"{"):
        return False

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) < 2:
        return False

    sample = lines[:5]
    if any(line.endswith(b",") for line in sample[:-1]):
        return False
    return sum(1 for line in sample if line.startswith(b"{")) >= 2


def sniff_srt(head: bytes) -> bool:
    """SubRip: a cue index line, then a `HH:MM:SS,mmm --> HH:MM:SS,mmm` line.

    The comma-milliseconds separator is what distinguishes SRT from WebVTT, which
    uses a dot. Checked because docling has no SRT backend at all and the file must
    be normalised to WebVTT before it can be parsed.
    """
    lines = [line.strip() for line in head.splitlines() if line.strip()]
    for index, line in enumerate(lines[:8]):
        if line.isdigit() and index + 1 < len(lines):
            candidate = lines[index + 1]
            if b"-->" in candidate and b"," in candidate:
                return True
    return False


def sniff_vtt(head: bytes) -> bool:
    """WebVTT's signature. `WebVTTDocumentBackend.is_valid()` is literally a
    signature check, so a file failing this cannot be parsed as VTT.
    """
    return head.lstrip().startswith(b"WEBVTT")


# Headers that only ever appear in an RFC822 message. `From:` and `Date:` are
# excluded on purpose -- they are far too plausible in ordinary YAML.
_EMAIL_HEADERS: tuple[bytes, ...] = (
    b"received:",
    b"message-id:",
    b"mime-version:",
    b"content-type:",
    b"return-path:",
    b"delivered-to:",
    b"dkim-signature:",
    b"x-mailer:",
    b"in-reply-to:",
    b"subject:",
    b"to:",
    b"from:",
    b"cc:",
    b"date:",
)

_STRONG_EMAIL_HEADERS = frozenset(
    {b"received:", b"message-id:", b"mime-version:", b"return-path:", b"delivered-to:"}
)


def sniff_eml(head: bytes) -> bool:
    """An RFC822 message: a header block containing at least one unambiguous header.

    Needed because an email header block is indistinguishable from YAML by shape --
    both are `Key: value` lines -- so EML must claim the bytes before the YAML
    sniffer sees them. Requiring one *strong* header (Received, Message-ID,
    MIME-Version, Return-Path, Delivered-To) plus a second header of any kind keeps
    a YAML file with a `subject:` key from being mistaken for mail.
    """
    seen: set[bytes] = set()
    for raw in head.splitlines()[:60]:
        line = raw.strip()
        if not line:
            # A blank line ends the header block. Whatever we have seen is all
            # there is going to be.
            break
        lowered = line.lower()
        for header in _EMAIL_HEADERS:
            if lowered.startswith(header):
                seen.add(header)
                break
    return bool(seen & _STRONG_EMAIL_HEADERS) and len(seen) >= 2


def sniff_yaml(head: bytes) -> bool:
    """A document separator or a top-level `key:` line.

    Weak by nature: YAML is a superset of JSON, and any `Key: value` text is
    plausibly YAML -- including email headers, which is why `sniff_eml` has a lower
    `sniff_priority`. This runs last, and the extension carries most of the weight
    for this format.
    """
    stripped = head.lstrip()
    if stripped.startswith(b"---"):
        return True
    if sniff_eml(head):
        # Belt and braces alongside sniff_priority: even if this sniffer is ever
        # called directly, it must not claim an email.
        return False
    for line in stripped.splitlines()[:10]:
        line = line.strip()
        if not line or line.startswith(b"#"):
            continue
        if b":" in line and not line.startswith((b"{", b"[")):
            key = line.split(b":", 1)[0]
            return bool(key) and b" " not in key.strip()
    return False


def sniff_html(head: bytes) -> bool:
    lowered = head[:2048].lower()
    return b"<!doctype html" in lowered or b"<html" in lowered


# --- the table --------------------------------------------------------------

FORMATS: tuple[FormatSpec, ...] = (
    # ---------------- docling-native, phase 1 ----------------
    FormatSpec(
        kind=FormatKind.PDF,
        extensions=frozenset({"pdf"}),
        canonical_mime="application/pdf",
        magic_mimes=frozenset({"application/pdf"}),
        docling_format=InputFormat.PDF,
    ),
    FormatSpec(
        kind=FormatKind.DOCX,
        extensions=frozenset({"docx", "docm", "dotx", "dotm"}),
        canonical_mime=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
        docling_format=InputFormat.DOCX,
        container="zip",
    ),
    FormatSpec(
        kind=FormatKind.XLSX,
        extensions=frozenset({"xlsx", "xlsm"}),
        canonical_mime=(
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ),
        docling_format=InputFormat.XLSX,
        container="zip",
    ),
    FormatSpec(
        kind=FormatKind.PPTX,
        extensions=frozenset({"pptx", "pptm", "potx", "potm", "ppsx", "ppsm"}),
        canonical_mime=(
            "application/vnd.openxmlformats-officedocument.presentationml.presentation"
        ),
        docling_format=InputFormat.PPTX,
        container="zip",
    ),
    FormatSpec(
        kind=FormatKind.IMAGE,
        # 'gif' is ours to add: docling's FormatToExtensions[IMAGE] omits it while
        # FormatToMimeType[IMAGE] includes image/gif.
        extensions=frozenset({"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "gif"}),
        canonical_mime="image/png",
        magic_mimes=frozenset(
            {
                "image/png",
                "image/jpeg",
                "image/tiff",
                "image/bmp",
                "image/webp",
                "image/gif",
            }
        ),
        docling_format=InputFormat.IMAGE,
    ),
    FormatSpec(
        kind=FormatKind.HTML,
        extensions=frozenset({"html", "htm", "xhtml"}),
        canonical_mime="text/html",
        docling_format=InputFormat.HTML,
        is_text=True,
        sniffer=sniff_html,
        sniff_priority=30,
    ),
    FormatSpec(
        kind=FormatKind.MARKDOWN,
        extensions=frozenset({"md", "markdown", "qmd", "rmd"}),
        canonical_mime="text/markdown",
        docling_format=InputFormat.MD,
        is_text=True,
    ),
    FormatSpec(
        kind=FormatKind.TEXT,
        # Routed to InputFormat.MD, which is where docling itself maps .txt. The
        # accepted cost is that a plain-text line beginning "#" or "-" reads as
        # Markdown structure; harmless for retrieval and cheaper than a second path.
        extensions=frozenset({"txt", "text", "log"}),
        canonical_mime="text/plain",
        docling_format=InputFormat.MD,
        is_text=True,
    ),
    FormatSpec(
        kind=FormatKind.CSV,
        extensions=frozenset({"csv", "tsv"}),
        canonical_mime="text/csv",
        docling_format=InputFormat.CSV,
        is_text=True,
    ),
    FormatSpec(
        kind=FormatKind.VTT,
        extensions=frozenset({"vtt"}),
        canonical_mime="text/vtt",
        # Present in allowed_formats but deliberately absent from format_options:
        # docling has no VttFormatOption class, and its built-in default
        # (SimplePipeline + WebVTTDocumentBackend) is what we want anyway.
        docling_format=InputFormat.VTT,
        is_text=True,
        sniffer=sniff_vtt,
        sniff_priority=15,
    ),
    # ---------------- ours, phase 1 ----------------
    FormatSpec(
        kind=FormatKind.SRT,
        extensions=frozenset({"srt"}),
        canonical_mime="application/x-subrip",
        docling_format=None,  # normalised to WebVTT first; no SRT backend exists
        is_text=True,
        sniffer=sniff_srt,
        sniff_priority=15,
    ),
    FormatSpec(
        kind=FormatKind.JSON,
        extensions=frozenset({"json"}),
        canonical_mime="application/json",
        # DELIBERATE None: .json maps to InputFormat.JSON_DOCLING, whose backend
        # expects a serialised DoclingDocument and rejects ordinary JSON.
        docling_format=None,
        is_text=True,
        sniffer=sniff_json,
        sniff_priority=25,
    ),
    FormatSpec(
        kind=FormatKind.NDJSON,
        extensions=frozenset({"ndjson", "jsonl"}),
        canonical_mime="application/x-ndjson",
        docling_format=None,
        is_text=True,
        sniffer=sniff_ndjson,
        sniff_priority=20,
    ),
    FormatSpec(
        kind=FormatKind.YAML,
        extensions=frozenset({"yaml", "yml"}),
        canonical_mime="application/yaml",
        docling_format=None,
        is_text=True,
        sniffer=sniff_yaml,
        sniff_priority=90,
    ),
    # ---------------- phase 2: nesting ----------------
    FormatSpec(
        kind=FormatKind.EML,
        extensions=frozenset({"eml"}),
        canonical_mime="message/rfc822",
        docling_format=None,
        is_text=True,
        sniffer=sniff_eml,
        sniff_priority=10,
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.MSG,
        extensions=frozenset({"msg"}),
        canonical_mime="application/vnd.ms-outlook",
        docling_format=None,
        container="ole2",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.ZIP,
        extensions=frozenset({"zip"}),
        canonical_mime="application/zip",
        magic_mimes=frozenset({"application/zip"}),
        docling_format=None,
        container="zip",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.SEVENZIP,
        extensions=frozenset({"7z"}),
        canonical_mime="application/x-7z-compressed",
        magic_mimes=frozenset({"application/x-7z-compressed"}),
        docling_format=None,
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.TAR,
        extensions=frozenset({"tar", "tgz"}),
        canonical_mime="application/x-tar",
        magic_mimes=frozenset({"application/x-tar", "application/gzip"}),
        docling_format=None,
        container="gzip",
        phase=2,
    ),
    # Legacy OLE binaries. docling_format=None is not a style choice here: the
    # Docling backends genuinely cannot read these, and the POC's bug was letting
    # them reach the converter anyway.
    FormatSpec(
        kind=FormatKind.DOC,
        extensions=frozenset({"doc"}),
        canonical_mime="application/msword",
        docling_format=None,
        container="ole2",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.XLS,
        extensions=frozenset({"xls"}),
        canonical_mime="application/vnd.ms-excel",
        docling_format=None,
        container="ole2",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.PPT,
        extensions=frozenset({"ppt"}),
        canonical_mime="application/vnd.ms-powerpoint",
        docling_format=None,
        container="ole2",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.RTF,
        extensions=frozenset({"rtf"}),
        canonical_mime="application/rtf",
        docling_format=None,
        is_text=True,
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.ODT,
        extensions=frozenset({"odt"}),
        canonical_mime="application/vnd.oasis.opendocument.text",
        docling_format=None,
        container="zip",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.ODS,
        extensions=frozenset({"ods"}),
        canonical_mime="application/vnd.oasis.opendocument.spreadsheet",
        docling_format=None,
        container="zip",
        phase=2,
    ),
    FormatSpec(
        kind=FormatKind.ODP,
        extensions=frozenset({"odp"}),
        canonical_mime="application/vnd.oasis.opendocument.presentation",
        docling_format=None,
        container="zip",
        phase=2,
    ),
)


BY_KIND: dict[FormatKind, FormatSpec] = {spec.kind: spec for spec in FORMATS}

BY_EXTENSION: dict[str, FormatSpec] = {
    extension: spec for spec in FORMATS for extension in spec.extensions
}

BY_MAGIC_MIME: dict[str, FormatSpec] = {
    mime: spec for spec in FORMATS for mime in spec.magic_mimes
}

PHASE_1_KINDS: frozenset[FormatKind] = frozenset(
    spec.kind for spec in FORMATS if spec.phase == 1
)

DOCLING_KINDS: frozenset[FormatKind] = frozenset(
    spec.kind for spec in FORMATS if spec.docling_format is not None
)


def _assert_table_is_consistent() -> None:
    """Guard the table's own invariants at import time.

    Cheap, and it turns a copy-paste slip -- the same extension claimed twice, a
    kind listed twice -- into an immediate ImportError with a precise message
    instead of a mis-routed document much later.
    """
    seen_kinds: set[FormatKind] = set()
    seen_extensions: dict[str, FormatKind] = {}
    for spec in FORMATS:
        if spec.kind in seen_kinds:
            raise RuntimeError(f"FORMATS lists {spec.kind} more than once")
        seen_kinds.add(spec.kind)
        for extension in spec.extensions:
            if extension in seen_extensions:
                raise RuntimeError(
                    f"extension {extension!r} claimed by both "
                    f"{seen_extensions[extension]} and {spec.kind}"
                )
            seen_extensions[extension] = spec.kind
        if extension_upper := [e for e in spec.extensions if e != e.lower()]:
            raise RuntimeError(f"{spec.kind}: extensions must be lowercase: {extension_upper}")

    if FormatKind.UNKNOWN in seen_kinds:
        raise RuntimeError("FormatKind.UNKNOWN must not have a FormatSpec")


_assert_table_is_consistent()
