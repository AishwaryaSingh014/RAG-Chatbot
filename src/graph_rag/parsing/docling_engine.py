"""The Docling converter: construction, options, and the conversion call.

The POC configured exactly one option, `generate_picture_images=True`, and ran
everything else on defaults. Several of those defaults are actively wrong for this
use case, and all of the following were verified against the installed
docling 2.93.0 rather than recalled:

  * `do_ocr` defaults to **True**, and `ocr_options` defaults to `OcrAutoOptions`
    whose `lang` is `[]` -- which defers to the engine's own default. For RapidOCR,
    the default backend, `RapidOcrOptions().lang == ["chinese"]`. So the POC was
    silently configured for Chinese OCR over English documents. We pin both the
    engine and the language and never use "auto".

    **But setting `lang` is not sufficient on its own, and the code below says so.**
    `RapidOcrModel.__init__` only resolves the language to a model set when
    `artifacts_path is not None`; with it unset, the explicit model paths stay None
    and RapidOCR downloads its own defaults, which are the Chinese PP-OCRv4 models
    regardless of `lang`. The practical impact is milder than it sounds -- the
    Chinese dictionary (`ppocr_keys_v1.txt`) contains all 52 Latin letters and 10
    digits, so English text is still recognised, just by a model tuned for mixed
    Chinese/English rather than English alone. To get the real English models
    (`en_PP-OCRv4_rec_mobile` + `en_dict.txt`), run `scripts/warmup_models.py` and
    set `DOCLING_ARTIFACTS_PATH`. `ocr_model_status()` reports which of the two
    situations you are in, and startup logs a warning when the language setting is
    inert.
  * `images_scale` defaults to `1.0`, which is ~72 dpi. That is why the POC's
    extracted figures were unusable. We default to 2.0 (~144 dpi).
  * `generate_picture_images` defaults to False, so figures are not extracted at all
    unless asked for.
  * `document_timeout` defaults to None, and is checked only *between page batches*
    inside `PaginatedPipeline`. It therefore covers PDF and IMAGE only; DOCX, XLSX,
    PPTX, HTML, MD, CSV and VTT run through `SimplePipeline`, which has no timeout at
    all. Hence the outer watchdog below.
  * There is no `VttFormatOption` class. VTT works by being in `allowed_formats` and
    picking up docling's built-in default (SimplePipeline + WebVTTDocumentBackend).

`allowed_formats` is derived from the FORMATS table, which is what makes
`docling_format=None` a structural guarantee: a format we handle ourselves cannot
reach the converter even by mistake. That is the fix for the POC allowlisting `.doc`
and letting it fall through to a backend that cannot read OLE binaries.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.parsing.errors import ConversionFailed, ConversionTimeout
from graph_rag.parsing.formats import FORMATS, BY_KIND, FormatKind
from graph_rag.parsing.registry import ConfigurationError

_converter: Any = None
_converter_lock = threading.Lock()
_fingerprint: str | None = None
_warm = False


@dataclass(slots=True)
class ConversionOutcome:
    """The result of one conversion, as data rather than as an exception.

    `convert()` passes `raises_on_error=False` and inspects the status, so a docling
    failure arrives here rather than as a traceback. `partial_success` is a real and
    useful outcome -- it means some pages converted before the timeout -- and is kept.
    """

    document: Any | None
    status: str
    """`ConversionStatus` value verbatim: success | partial_success | failure | skipped."""
    errors: list[str] = field(default_factory=list)
    page_count: int = 0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.status in ("success", "partial_success") and self.document is not None

    @property
    def partial(self) -> bool:
        return self.status == "partial_success"


def ocr_model_status() -> dict[str, Any]:
    """Report whether the configured OCR language is actually in effect.

    Exists because `RapidOcrOptions.lang` is silently inert unless
    `artifacts_path` is set -- see the module docstring. Rather than leave that as a
    footnote nobody reads, it is queryable and it is logged at startup.
    """
    engine = settings.DOCLING_OCR_ENGINE
    artifacts = settings.DOCLING_ARTIFACTS_PATH or None
    language_effective = not (engine == "rapidocr" and artifacts is None)
    return {
        "engine": engine,
        "requested_langs": settings.DOCLING_OCR_LANGS,
        "artifacts_path": artifacts,
        "language_selection_effective": language_effective,
        "note": (
            "OK"
            if language_effective
            else "RapidOCR will use its default Chinese-trained PP-OCRv4 models "
            "because DOCLING_ARTIFACTS_PATH is unset. Latin text is still "
            "recognised (the dictionary covers ASCII) but the English-specific "
            "models are not used. Run `python -m scripts.warmup_models` and set "
            "DOCLING_ARTIFACTS_PATH to change that."
        ),
    }


def _ocr_options() -> Any:
    """Build OCR options with the engine AND the language pinned.

    Never `OcrAutoOptions`: its `lang=[]` defers to the engine default, and
    `RapidOcrOptions().lang` is `["chinese"]` (verified). Combined with
    `do_ocr=True` by default, "auto" means silently OCRing English documents with
    Chinese models.

    See `ocr_model_status()` for the caveat that `lang` alone does not switch the
    RapidOCR model set unless `DOCLING_ARTIFACTS_PATH` is configured.
    """
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        OcrAutoOptions,
        RapidOcrOptions,
        TesseractCliOcrOptions,
    )

    langs = [part.strip() for part in settings.DOCLING_OCR_LANGS.split(",") if part.strip()]
    engine = settings.DOCLING_OCR_ENGINE
    force = settings.DOCLING_FORCE_FULL_PAGE_OCR

    if engine == "rapidocr":
        return RapidOcrOptions(
            lang=langs or ["english"], force_full_page_ocr=force
        )
    if engine == "easyocr":
        return EasyOcrOptions(lang=langs or ["en"], force_full_page_ocr=force)
    if engine == "tesseract":
        return TesseractCliOcrOptions(lang=langs or ["eng"], force_full_page_ocr=force)
    if engine == "auto":
        # Reachable only by explicitly setting DOCLING_OCR_ENGINE=auto. Loud, because
        # the language will not be what you expect.
        log_event(
            logging.WARNING,
            "docling_ocr_auto_selected",
            note="OcrAutoOptions leaves lang=[]; RapidOCR then defaults to Chinese",
        )
        return OcrAutoOptions()
    raise ConfigurationError(f"unknown DOCLING_OCR_ENGINE={engine!r}")


def _pdf_options() -> Any:
    """Pipeline options for PDF and IMAGE.

    Shared between the two on purpose: docling caches pipelines under
    `(pipeline_cls, md5(options.model_dump()))`, so two distinct option objects mean
    two `StandardPdfPipeline` instances, and the layout + TableFormer + OCR weights
    get loaded twice for no benefit.
    """
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )

    return PdfPipelineOptions(
        # --- text ---
        do_ocr=settings.DOCLING_DO_OCR,
        ocr_options=_ocr_options(),
        force_backend_text=False,  # trust the layout model's reading order
        # --- tables ---
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            mode=TableFormerMode(settings.DOCLING_TABLE_MODE),
            do_cell_matching=True,
        ),
        # --- images ---
        images_scale=settings.DOCLING_IMAGES_SCALE,
        generate_picture_images=True,
        generate_page_images=settings.DOCLING_GENERATE_PAGE_IMAGES,
        generate_parsed_pages=False,  # memory; we never read them back
        # --- enrichments: each is another model download and a large slowdown ---
        do_code_enrichment=settings.DOCLING_CODE_ENRICHMENT,
        do_formula_enrichment=settings.DOCLING_FORMULA_ENRICHMENT,
        do_picture_classification=False,
        do_picture_description=False,  # would pull a VLM
        do_chart_extraction=False,
        enable_remote_services=False,
        allow_external_plugins=False,
        # --- resources ---
        accelerator_options=AcceleratorOptions(
            num_threads=settings.DOCLING_NUM_THREADS,
            device=AcceleratorDevice(settings.DOCLING_DEVICE),
        ),
        artifacts_path=settings.DOCLING_ARTIFACTS_PATH or None,
        # Cooperative, paginated pipelines only. Yields PARTIAL_SUCCESS and keeps the
        # pages already done.
        document_timeout=settings.DOCLING_DOC_TIMEOUT_S,
    )


def allowed_input_formats() -> list[Any]:
    """The docling `InputFormat`s we permit, derived from the FORMATS table.

    Deriving rather than listing is what makes `docling_format=None` load-bearing:
    a format absent from this list cannot be converted, so a handler mistake becomes
    a docling rejection rather than a mis-parse.
    """
    formats = {spec.docling_format for spec in FORMATS if spec.docling_format is not None}
    return sorted(formats, key=lambda fmt: fmt.value)


def _build_converter() -> Any:
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import (
        CsvFormatOption,
        DocumentConverter,
        ExcelFormatOption,
        HTMLFormatOption,
        ImageFormatOption,
        MarkdownFormatOption,
        PdfFormatOption,
        PowerpointFormatOption,
        WordFormatOption,
    )

    pdf_options = _pdf_options()

    log_event(
        logging.INFO,
        "docling_converter_building",
        ocr=settings.DOCLING_DO_OCR,
        ocr_engine=settings.DOCLING_OCR_ENGINE,
        ocr_langs=settings.DOCLING_OCR_LANGS,
        table_mode=settings.DOCLING_TABLE_MODE,
        images_scale=settings.DOCLING_IMAGES_SCALE,
        device=settings.DOCLING_DEVICE,
    )

    status = ocr_model_status()
    if settings.DOCLING_DO_OCR and not status["language_selection_effective"]:
        # Said once, loudly, rather than silently doing the wrong-ish thing -- which
        # is exactly what the POC did.
        log_event(
            logging.WARNING,
            "docling_ocr_language_not_applied",
            requested_langs=status["requested_langs"],
            reason="DOCLING_ARTIFACTS_PATH is unset",
            effect="RapidOCR uses its default Chinese-trained PP-OCRv4 models",
            impact="Latin text is still recognised; English-specific models are not used",
            fix="python -m scripts.warmup_models && set DOCLING_ARTIFACTS_PATH",
        )

    converter = DocumentConverter(
        allowed_formats=allowed_input_formats(),
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            # ImageFormatOption, not PdfFormatOption: passing a non-image backend for
            # InputFormat.IMAGE emits a DeprecationWarning and is silently rewritten.
            # Same options object, so one shared pipeline (see _pdf_options).
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pdf_options),
            InputFormat.DOCX: WordFormatOption(),
            InputFormat.XLSX: ExcelFormatOption(),
            InputFormat.PPTX: PowerpointFormatOption(),
            InputFormat.HTML: HTMLFormatOption(),
            InputFormat.MD: MarkdownFormatOption(),
            InputFormat.CSV: CsvFormatOption(),
            # InputFormat.VTT deliberately omitted: docling has no VttFormatOption,
            # and its built-in default (SimplePipeline + WebVTTDocumentBackend) is
            # exactly what we want. Being in allowed_formats is enough.
        },
    )
    log_event(logging.INFO, "docling_converter_built")
    return converter


def get_converter() -> Any:
    """The process-wide converter, built once.

    Lazy double-checked-lock singleton (the POC's pattern, kept): model loading takes
    tens of seconds, and the worker thread plus any warm-up thread must share one
    instance or the weights are loaded twice.
    """
    global _converter
    if _converter is None:  # fast path, no lock
        with _converter_lock:
            if _converter is None:  # re-check under the lock
                _converter = _build_converter()
    return _converter


def engine_fingerprint() -> str:
    """A short digest of the docling versions plus every option that affects output.

    Recorded with each parse so it is possible to tell which documents were produced
    under which settings -- and therefore which need reparsing after a change to,
    say, `DOCLING_TABLE_MODE`. Stable across processes for identical settings.
    """
    global _fingerprint
    if _fingerprint is not None:
        return _fingerprint

    payload = {
        "docling": _package_version("docling"),
        "docling_core": _package_version("docling-core"),
        "docling_parse": _package_version("docling-parse"),
        "do_ocr": settings.DOCLING_DO_OCR,
        "ocr_engine": settings.DOCLING_OCR_ENGINE,
        "ocr_langs": settings.DOCLING_OCR_LANGS,
        "force_full_page_ocr": settings.DOCLING_FORCE_FULL_PAGE_OCR,
        "table_mode": settings.DOCLING_TABLE_MODE,
        "images_scale": settings.DOCLING_IMAGES_SCALE,
        "page_images": settings.DOCLING_GENERATE_PAGE_IMAGES,
        "code_enrichment": settings.DOCLING_CODE_ENRICHMENT,
        "formula_enrichment": settings.DOCLING_FORMULA_ENRICHMENT,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    _fingerprint = hashlib.sha256(encoded).hexdigest()[:12]
    return _fingerprint


def _package_version(name: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:  # pragma: no cover
        return "unknown"


def warm() -> None:
    """Build the converter and load the PDF pipeline's models.

    Called from the app lifespan in a background thread: boot is not blocked, but the
    first upload does not pay a 30-second model load either. `/health` reports
    `warm` so a caller can tell the difference.
    """
    global _warm
    from docling.datamodel.base_models import InputFormat

    converter = get_converter()
    try:
        converter.initialize_pipeline(InputFormat.PDF)
    except Exception as exc:  # noqa: BLE001 - warming is best-effort by design
        log_event(logging.WARNING, "docling_warm_failed", error=repr(exc))
        return
    _warm = True
    log_event(logging.INFO, "docling_warm_complete", fingerprint=engine_fingerprint())


def is_warm() -> bool:
    return _warm


def health() -> dict[str, Any]:
    """Engine facts for `/health`, cheap enough to call on every request."""
    return {
        "warm": _warm,
        "converter_built": _converter is not None,
        "fingerprint": engine_fingerprint(),
        "device": settings.DOCLING_DEVICE,
        "ocr": settings.DOCLING_DO_OCR,
        "ocr_engine": settings.DOCLING_OCR_ENGINE,
        "ocr_langs": settings.DOCLING_OCR_LANGS,
        "table_mode": settings.DOCLING_TABLE_MODE,
        "images_scale": settings.DOCLING_IMAGES_SCALE,
        "ocr_models": ocr_model_status(),
        "soffice": shutil.which(settings.SOFFICE_BIN) is not None,
        "allowed_formats": [fmt.value for fmt in allowed_input_formats()],
    }


# --- conversion -------------------------------------------------------------


def _resolve_input_format(kind: FormatKind) -> Any:
    spec = BY_KIND.get(kind)
    if spec is None or spec.docling_format is None:
        raise ConfigurationError(
            f"{kind.value} has docling_format=None and must not reach the converter. "
            "Its handler should produce a DoclingDocument itself, or normalise the "
            "bytes into a format that is docling-native first."
        )
    return spec.docling_format


def _convert_now(source: Path | tuple[str, bytes], kind: FormatKind) -> ConversionOutcome:
    """The actual docling call. Runs inside the watchdog thread."""
    from docling.datamodel.base_models import DocumentStream

    converter = get_converter()
    _resolve_input_format(kind)  # fail loudly before doing any work

    if isinstance(source, Path):
        payload: Any = source
    else:
        name, data = source
        # `name` MUST carry the right extension: docling re-runs its own format
        # guess on whatever we hand it, so a mismatch between our detection and
        # theirs is a whole class of latent bug. Handlers that synthesise bytes
        # (normalised VTT, an email's HTML body) are responsible for the name.
        payload = DocumentStream(name=name, stream=BytesIO(data))

    result = converter.convert(
        payload,
        raises_on_error=False,  # failure as data, not as a traceback
        max_num_pages=settings.DOCLING_MAX_PAGES,
        max_file_size=settings.MAX_UPLOAD_BYTES,
    )

    status = getattr(result.status, "value", str(result.status))
    errors = [
        f"{getattr(item, 'component_type', '?')}:"
        f"{getattr(item, 'module_name', '?')}: {getattr(item, 'error_message', item)}"
        for item in (result.errors or [])
    ]
    document = result.document if status in ("success", "partial_success") else None
    page_count = len(getattr(document, "pages", {}) or {}) if document is not None else 0

    return ConversionOutcome(
        document=document, status=status, errors=errors, page_count=page_count
    )


def convert(
    source: Path | tuple[str, bytes],
    kind: FormatKind,
    *,
    timeout_s: float | None = None,
) -> ConversionOutcome:
    """Convert one document, with a hard timeout, raising only on real failure.

    `source` is either a `Path` -- preferred, since the bytes are already on disk and
    docling can stream them rather than us holding a second copy in RAM -- or a
    `(name, bytes)` pair for synthesised content.

    **On the timeout's limits, plainly:** `document_timeout` in the pipeline options
    is cooperative and only covers paginated (PDF/IMAGE) pipelines. This outer
    `ThreadPoolExecutor` watchdog covers every format, but it unblocks *the worker*
    without killing the thread -- Python offers no safe way to kill one. So a
    genuinely wedged conversion leaks that thread and its memory for the life of the
    process. It is logged at WARNING, and because the executor holds a single slot
    the next job queues behind the wedged one rather than running alongside it:
    throughput degrades to zero, loudly, instead of quietly corrupting anything. The
    real fix is a subprocess, which is out of scope here.
    """
    timeout = timeout_s if timeout_s is not None else settings.DOCLING_HARD_TIMEOUT_S
    label = source.name if isinstance(source, Path) else source[0]

    log_event(logging.INFO, "docling_convert_started", source=label, kind=kind.value)

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="docling-convert")
    future = executor.submit(_convert_now, source, kind)
    try:
        outcome = future.result(timeout=timeout)
    except FuturesTimeout:
        log_event(
            logging.WARNING,
            "docling_convert_timeout_thread_abandoned",
            source=label,
            kind=kind.value,
            timeout_s=timeout,
            note="the conversion thread cannot be killed and will leak until it ends",
        )
        executor.shutdown(wait=False, cancel_futures=True)
        raise ConversionTimeout(
            f"converting {label!r} exceeded {timeout}s "
            f"(DOCLING_HARD_TIMEOUT_S). Raise the limit or check the input."
        ) from None
    else:
        executor.shutdown(wait=False)

    if not outcome.ok:
        detail = "; ".join(outcome.errors) or "docling reported no error detail"
        log_event(
            logging.ERROR,
            "docling_convert_failed",
            source=label,
            kind=kind.value,
            status=outcome.status,
            errors=detail[:500],
        )
        raise ConversionFailed(f"docling could not convert {label!r}: {detail}")

    if outcome.partial:
        log_event(
            logging.WARNING,
            "docling_convert_partial",
            source=label,
            kind=kind.value,
            pages=outcome.page_count,
            errors="; ".join(outcome.errors)[:500],
            note="keeping the pages that converted before the timeout",
        )
    else:
        log_event(
            logging.INFO,
            "docling_convert_finished",
            source=label,
            kind=kind.value,
            pages=outcome.page_count,
        )
    return outcome


def reset_for_tests() -> None:
    """Drop the cached converter and fingerprint. Tests only."""
    global _converter, _fingerprint, _warm
    with _converter_lock:
        _converter = None
        _fingerprint = None
        _warm = False
