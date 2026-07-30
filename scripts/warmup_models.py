"""Pre-download every model, so the first request is not slow and runs can be offline.

    .venv/bin/python -m scripts.warmup_models
    .venv/bin/python -m scripts.warmup_models --docling-artifacts ./models/docling

Two model sets are involved:

* **Docling** -- layout (Heron), TableFormer, and the OCR models. Passing
  `--docling-artifacts DIR` downloads them into DIR; set `DOCLING_ARTIFACTS_PATH=DIR`
  afterwards. That is also the ONLY way `DOCLING_OCR_LANGS` takes effect: docling
  resolves the language to a model set only when it has a local artifacts directory,
  and without one RapidOCR falls back to its Chinese-trained defaults regardless of
  the setting. `parsing.docling_engine.ocr_model_status()` reports which case you are in.
* **Embeddings** -- BAAI/bge-base-en-v1.5 plus its tokenizer. Imported from
  `indexing.embeddings` rather than hardcoded, so the warmed model can never drift
  from the one requested at runtime.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from graph_rag.config.logging import configure_logging


def download_docling(artifacts_path: Path | None) -> None:
    from docling.utils.model_downloader import download_models

    target = str(artifacts_path) if artifacts_path else None
    print(f"  docling models -> {target or 'default HF cache'}")
    download_models(output_dir=artifacts_path, progress=False, with_rapidocr=True)


def download_embeddings() -> None:
    # Import the constant rather than repeating it, so this cannot warm the wrong model.
    from graph_rag.indexing.embeddings import MODEL_NAME, get_model, get_tokenizer

    print(f"  embedding model -> {MODEL_NAME}")
    get_tokenizer()
    model = get_model()  # also runs the four load-time invariant assertions
    dim = model.get_sentence_embedding_dimension()
    print(f"    loaded, {dim} dimensions")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-download models.")
    parser.add_argument(
        "--docling-artifacts",
        type=Path,
        default=None,
        help="download docling models here; then set DOCLING_ARTIFACTS_PATH to it",
    )
    parser.add_argument("--skip-docling", action="store_true")
    parser.add_argument("--skip-embeddings", action="store_true")
    args = parser.parse_args(argv)

    configure_logging()
    print("warming models")
    try:
        if not args.skip_docling:
            download_docling(args.docling_artifacts)
        if not args.skip_embeddings:
            download_embeddings()
    except Exception as exc:  # noqa: BLE001 - a partial warm is worse than a clear failure
        print(f"\nfailed: {exc!r}", file=sys.stderr)
        return 1

    print("done")
    if args.docling_artifacts:
        print(f"\nNow set:  DOCLING_ARTIFACTS_PATH={args.docling_artifacts.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
