"""Runtime settings: a flat module of module-level constants read from the environment.

Why a flat module and not pydantic-settings
-------------------------------------------
This module is imported from three unusual places that all depend on plain
import-time evaluation:

  * `db/migrations/env.py`, which runs under alembic with no app context
  * the root `conftest.py`, immediately after `os.environ.setdefault(...)`
  * `scripts/*`, run as `python -m scripts.foo`

A `BaseSettings` class buys type coercion we get for free from `int(os.getenv(...))`
and costs an extra indirection in exactly those three paths. The POC pinned
pydantic-settings and never used it; we drop the pin instead of adopting it.

What deliberately does NOT live here
------------------------------------
Three values are hard constants, not env-tunable, because making them
configurable turns a build-time impossibility into a silent data corruption:

  * `db.vectors.EMBED_DIM = 768` must match `vector(768)` in migration 0002, which
    is immutable history. An env var here would turn a mismatch into a runtime
    failure on every single insert.
  * `indexing.embeddings.MODEL_NAME` — swapping the model invalidates every vector
    already stored, with nothing to detect it.
  * `indexing.chunking.CHUNK_TOKENS` / `CHUNK_OVERLAP_TOKENS` — coupled to the
    embedding model's 512-token window.

Do not "helpfully" add them later.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number, got {raw!r}") from exc


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [part.strip() for part in raw.split(",") if part.strip()]


# The repository root, derived from THIS FILE's location and never from
# os.getcwd(). The POC resolved "extracted_data/..." against the process CWD, so
# running a script from another directory silently lost every artifact.
_REPO_ROOT = Path(__file__).resolve().parents[3]

# --- Database ---------------------------------------------------------------
# Port 5433, not the usual 5432: on this machine 5432 is already held by the
# Pandora POC's pgvector container, and colliding with it would be destructive.
# `scripts/setup_db.sh` creates our cluster on 5433. Override via .env if your
# Postgres lives elsewhere.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://graphrag:graphrag@localhost:5433/graphrag",
)

# --- Artifact storage -------------------------------------------------------
ARTIFACT_ROOT = os.getenv("ARTIFACT_ROOT", str(_REPO_ROOT / "artifacts"))
MAX_UPLOAD_BYTES = _int("MAX_UPLOAD_BYTES", 64 * 1024 * 1024)
UPLOAD_CHUNK_BYTES = _int("UPLOAD_CHUNK_BYTES", 1024 * 1024)
DETECT_HEAD_BYTES = _int("DETECT_HEAD_BYTES", 64 * 1024)

# --- API --------------------------------------------------------------------
API_PREFIX = os.getenv("API_PREFIX", "/api")
CORS_ORIGINS = _csv("CORS_ORIGINS", "http://localhost:5173")

# --- Docling ----------------------------------------------------------------
# docling's own default is do_ocr=True. Kept, because scanned PDFs are the norm,
# but the engine and language are pinned below rather than left to "auto".
DOCLING_DO_OCR = _bool("DOCLING_DO_OCR", True)
# NEVER "auto": OcrAutoOptions has lang=[] which defers to engine defaults, and
# RapidOcrOptions.lang defaults to ["chinese"] (docling pipeline_options.py:242).
DOCLING_OCR_ENGINE = os.getenv("DOCLING_OCR_ENGINE", "rapidocr")
DOCLING_OCR_LANGS = os.getenv("DOCLING_OCR_LANGS", "english")
DOCLING_FORCE_FULL_PAGE_OCR = _bool("DOCLING_FORCE_FULL_PAGE_OCR", False)
# TableFormer mode: "accurate" | "fast". docling's default is accurate.
DOCLING_TABLE_MODE = os.getenv("DOCLING_TABLE_MODE", "accurate")
# docling's default images_scale is 1.0 == ~72 dpi, which is why the POC's
# extracted PNGs were unusable. 2.0 is ~144 dpi.
DOCLING_IMAGES_SCALE = _float("DOCLING_IMAGES_SCALE", 2.0)
DOCLING_GENERATE_PAGE_IMAGES = _bool("DOCLING_GENERATE_PAGE_IMAGES", False)
DOCLING_CODE_ENRICHMENT = _bool("DOCLING_CODE_ENRICHMENT", False)
DOCLING_FORMULA_ENRICHMENT = _bool("DOCLING_FORMULA_ENRICHMENT", False)
DOCLING_DEVICE = os.getenv("DOCLING_DEVICE", "cpu")
DOCLING_NUM_THREADS = _int("DOCLING_NUM_THREADS", 4)
DOCLING_ARTIFACTS_PATH = os.getenv("DOCLING_ARTIFACTS_PATH", "")
DOCLING_MAX_PAGES = _int("DOCLING_MAX_PAGES", 1000)
DOCLING_WARM_ON_START = _bool("DOCLING_WARM_ON_START", True)
# Cooperative: checked only between page batches in PaginatedPipeline, so it
# covers PDF/IMAGE and yields PARTIAL_SUCCESS. SimplePipeline has no timeout.
DOCLING_DOC_TIMEOUT_S = _float("DOCLING_DOC_TIMEOUT_S", 240.0)
# The outer watchdog, which covers every format. See parsing/docling_engine.py
# for why this mitigates rather than fixes a hung conversion.
DOCLING_HARD_TIMEOUT_S = _float("DOCLING_HARD_TIMEOUT_S", 600.0)

# --- Nesting budget (phase 2: archives, email attachments, legacy office) ----
INGEST_MAX_DEPTH = _int("INGEST_MAX_DEPTH", 3)
INGEST_MAX_TOTAL_BYTES = _int("INGEST_MAX_TOTAL_BYTES", 512 * 1024 * 1024)
INGEST_MAX_TOTAL_FILES = _int("INGEST_MAX_TOTAL_FILES", 500)
ARCHIVE_MAX_MEMBERS = _int("ARCHIVE_MAX_MEMBERS", 200)
ARCHIVE_MAX_COMPRESSION_RATIO = _int("ARCHIVE_MAX_COMPRESSION_RATIO", 200)
SOFFICE_BIN = os.getenv("SOFFICE_BIN", "soffice")
SOFFICE_TIMEOUT_S = _int("SOFFICE_TIMEOUT_S", 120)

# --- Job lifecycle ----------------------------------------------------------
JOB_MAX_ATTEMPTS = _int("JOB_MAX_ATTEMPTS", 3)
JOB_TIMEOUT_SECONDS = _int("JOB_TIMEOUT_SECONDS", 900)
JOB_BACKOFF_BASE_SECONDS = _int("JOB_BACKOFF_BASE_SECONDS", 15)
JOB_BACKOFF_MAX_SECONDS = _int("JOB_BACKOFF_MAX_SECONDS", 600)
WORKER_SWEEP_SECONDS = _int("WORKER_SWEEP_SECONDS", 20)

# --- Retrieval --------------------------------------------------------------
SEARCH_DEFAULT_K = _int("SEARCH_DEFAULT_K", 5)
SEARCH_MAX_K = _int("SEARCH_MAX_K", 50)

# --- Generation (Ollama) ----------------------------------------------------
# OLLAMA_URL and deliberately not OLLAMA_HOST: that name belongs to the Ollama
# *server*, whose accepted forms are bind addresses ("127.0.0.1:11434",
# "0.0.0.0:11434") -- no scheme, and 0.0.0.0 is not a dialable host. Reusing the
# name would make our client inherit the server's bind configuration.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# httpx timeouts are granular, and the distinction matters: `read` is per-read,
# i.e. a stall detector, not a total budget. Hence OLLAMA_TOTAL_TIMEOUT_S, which
# the streaming loop enforces itself with time.monotonic().
OLLAMA_CONNECT_TIMEOUT_S = _float("OLLAMA_CONNECT_TIMEOUT_S", 2.0)
OLLAMA_REQUEST_TIMEOUT_S = _float("OLLAMA_REQUEST_TIMEOUT_S", 180.0)
OLLAMA_STREAM_READ_TIMEOUT_S = _float("OLLAMA_STREAM_READ_TIMEOUT_S", 120.0)
OLLAMA_TOTAL_TIMEOUT_S = _float("OLLAMA_TOTAL_TIMEOUT_S", 300.0)
# /health must never hang a liveness probe. A refused connection is instant.
OLLAMA_HEALTH_TIMEOUT_S = _float("OLLAMA_HEALTH_TIMEOUT_S", 1.5)

# CHAT_MODEL *is* a setting, unlike indexing.embeddings.MODEL_NAME, and the
# contrast is worth stating because it looks like a contradiction of the "model
# names are constants" rule. MODEL_NAME is a data-integrity constant: changing it
# invalidates every 768-dim vector already stored, with nothing able to detect the
# mismatch. The generation model persists NOTHING -- it reads a prompt and returns
# text -- so swapping it changes answer quality, not data validity. And which tag
# is actually pulled is a genuine per-machine fact. The audit trail a constant
# would have given for free is preserved by writing the tag to chat_messages.model
# on every row, exactly as document_chunks.embedding_model does.
#
# Always tag the size/quant explicitly: a bare name resolves to :latest, i.e.
# whatever happens to be cached. qwen2.5:7b-instruct is materially better at
# citation discipline where RAM and patience allow.
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
# Ollama unloads a model after 5 minutes idle by default, so the next question
# pays a full reload (`load_duration` in the response tells you it happened).
# Not "-1"/forever: this process also holds torch, bge and a Docling converter,
# and pinning 3-5 GB plus a KV cache permanently is how a conversion ends up in
# swap. 30m covers a working session and releases the RAM overnight.
CHAT_KEEP_ALIVE = os.getenv("CHAT_KEEP_ALIVE", "30m")
# Sent explicitly on EVERY request. Ollama's own default is 4096 (2048 on older
# builds) regardless of the model's trained window, and an over-long prompt is
# TRUNCATED rather than rejected. See the CLAUDE.md paragraph -- this is the one
# setting whose absence produces a silent, plausible, uncited answer.
CHAT_NUM_CTX = _int("CHAT_NUM_CTX", 8192)
CHAT_MAX_TOKENS = _int("CHAT_MAX_TOKENS", 512)  # options.num_predict
# Low, not zero: this is extraction from supplied sources, not prose writing.
CHAT_TEMPERATURE = _float("CHAT_TEMPERATURE", 0.1)
# Mirrors DOCLING_WARM_ON_START but defaults FALSE, because an absent Ollama is
# the normal state on a fresh checkout and boot must not log an error every time.
CHAT_WARM_ON_START = _bool("CHAT_WARM_ON_START", False)

# --- Chat retrieval ---------------------------------------------------------
# Over-fetch, then filter/diversify down to CHAT_CONTEXT_CHUNKS. On CPU prompt
# *evaluation* dominates (a 3B q4 model reads ~100-200 tok/s), so every chunk
# dropped before the prompt is built is seconds of user-visible latency saved.
# That is why the context default is 5 and not 10.
CHAT_RETRIEVE_CANDIDATES = _int("CHAT_RETRIEVE_CANDIDATES", 30)
CHAT_CONTEXT_CHUNKS = _int("CHAT_CONTEXT_CHUNKS", 5)
# Our own chunker manufactures near-duplicates: CHUNK_OVERLAP_TOKENS = 64 means
# adjacent prose chunks literally share text, and every chunk in a section carries
# the same heading prefix inside `content`. Without a cap, chunks 12-16 of one
# section take every slot for any question that section answers.
CHAT_MAX_CHUNKS_PER_DOCUMENT = _int("CHAT_MAX_CHUNKS_PER_DOCUMENT", 3)
CHAT_MMR_LAMBDA = _float("CHAT_MMR_LAMBDA", 0.7)
# Conservative on purpose: at 0.90 we would start dropping legitimately distinct
# chunks that merely share a heading prefix -- which, within a section, all of ours do.
CHAT_DEDUP_SIMILARITY = _float("CHAT_DEDUP_SIMILARITY", 0.97)
# PROVISIONAL -- calibrate with `python -m scripts.calibrate_floor`.
# bge does NOT put unrelated pairs near 0: with the query instruction prefix,
# unrelated query/passage pairs land around 0.5-0.7 cosine and relevant ones
# around 0.7-0.9. So a plausible-looking 0.3 would never fire and 0.7 would
# abstain on everything. The separating value is a property of the corpus and the
# model and must be measured. chat_messages.top_score is persisted on every turn
# so real usage corrects these numbers.
CHAT_MIN_SCORE = _float("CHAT_MIN_SCORE", 0.45)
CHAT_ABSTAIN_SCORE = _float("CHAT_ABSTAIN_SCORE", 0.55)
CHAT_SCORE_MARGIN = _float("CHAT_SCORE_MARGIN", 0.12)
# A 510-token cut lands mid-argument, and chunk n+1 holds the rest of the answer
# while its own embedding is about something else -- so it never gets retrieved.
# Expansion spends LEFTOVER budget only; it must never evict a distinct source.
CHAT_EXPAND_NEIGHBOURS = _bool("CHAT_EXPAND_NEIGHBOURS", True)
CHAT_EXPAND_TOP_N = _int("CHAT_EXPAND_TOP_N", 2)
CHAT_EXPAND_RADIUS = _int("CHAT_EXPAND_RADIUS", 1)
# "heuristic" | "off". There is deliberately no "llm" mode: an LLM rewrite would
# double the round trips on every turn, including the first, where rewriting is
# pointless. Rewriting here only affects retrieval RECALL -- the prompt carries the
# last turns verbatim, so the model resolves "and the south region?" itself.
CHAT_REWRITE_MODE = os.getenv("CHAT_REWRITE_MODE", "heuristic")
CHAT_FOLLOWUP_MAX_WORDS = _int("CHAT_FOLLOWUP_MAX_WORDS", 8)
# Search the raw question too and fuse the rankings. This is what stops a short but
# self-contained question being diluted by an unrelated previous turn.
CHAT_FUSE_RAW_QUERY = _bool("CHAT_FUSE_RAW_QUERY", True)
CHAT_HISTORY_MESSAGES = _int("CHAT_HISTORY_MESSAGES", 4)
CHAT_HISTORY_MESSAGE_CHARS = _int("CHAT_HISTORY_MESSAGE_CHARS", 1000)
# A recall heuristic, not a vocabulary: a false positive costs a slightly diluted
# embedding, a false negative costs a retrieval that cannot find the right chunks.
CHAT_ANAPHORA_MARKERS = _csv(
    "CHAT_ANAPHORA_MARKERS",
    "it,its,they,them,their,that,this,those,these,he,she,his,her,there,same,one",
)

# --- Logging ----------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def validate_settings() -> None:
    """Fail fast on a misconfiguration, at import time rather than first upload.

    Called at the bottom of this module, so an invalid environment cannot get as
    far as starting the worker thread.
    """
    if not Path(ARTIFACT_ROOT).is_absolute():
        raise RuntimeError(
            f"ARTIFACT_ROOT must be an absolute path, got {ARTIFACT_ROOT!r}. "
            "Relative artifact paths were the POC's silent-404 bug."
        )
    if DOCLING_TABLE_MODE not in {"accurate", "fast"}:
        raise RuntimeError(
            f"DOCLING_TABLE_MODE must be 'accurate' or 'fast', got {DOCLING_TABLE_MODE!r}"
        )
    if DOCLING_OCR_ENGINE not in {"rapidocr", "easyocr", "tesseract", "auto"}:
        raise RuntimeError(
            f"DOCLING_OCR_ENGINE must be one of rapidocr/easyocr/tesseract/auto, "
            f"got {DOCLING_OCR_ENGINE!r}"
        )
    if DOCLING_DEVICE not in {"cpu", "cuda", "mps", "auto"}:
        raise RuntimeError(
            f"DOCLING_DEVICE must be one of cpu/cuda/mps/auto, got {DOCLING_DEVICE!r}"
        )
    if MAX_UPLOAD_BYTES <= 0:
        raise RuntimeError("MAX_UPLOAD_BYTES must be positive")
    if JOB_MAX_ATTEMPTS < 1:
        raise RuntimeError("JOB_MAX_ATTEMPTS must be at least 1")
    if SEARCH_DEFAULT_K > SEARCH_MAX_K:
        raise RuntimeError("SEARCH_DEFAULT_K cannot exceed SEARCH_MAX_K")
    if DOCLING_HARD_TIMEOUT_S <= DOCLING_DOC_TIMEOUT_S:
        raise RuntimeError(
            "DOCLING_HARD_TIMEOUT_S must exceed DOCLING_DOC_TIMEOUT_S, otherwise the "
            "outer watchdog fires before docling's cooperative timeout can salvage "
            "partial pages."
        )

    # --- generation -------------------------------------------------------
    if not OLLAMA_URL.startswith(("http://", "https://")):
        raise RuntimeError(
            f"OLLAMA_URL must include a scheme, got {OLLAMA_URL!r}. Ollama's own "
            "OLLAMA_HOST accepts a bare 'host:port'; an httpx base_url does not."
        )
    if CHAT_REWRITE_MODE not in {"heuristic", "off"}:
        raise RuntimeError(
            f"CHAT_REWRITE_MODE must be 'heuristic' or 'off', got {CHAT_REWRITE_MODE!r}"
        )
    if CHAT_MAX_TOKENS < 1:
        raise RuntimeError("CHAT_MAX_TOKENS must be at least 1")
    if CHAT_NUM_CTX < CHAT_MAX_TOKENS + 1024:
        raise RuntimeError(
            f"CHAT_NUM_CTX={CHAT_NUM_CTX} leaves under 1024 tokens for the prompt once "
            f"CHAT_MAX_TOKENS={CHAT_MAX_TOKENS} is reserved for the answer. Ollama "
            "TRUNCATES an over-long prompt silently rather than refusing it, so this "
            "has to be caught here rather than discovered as an uncited answer."
        )
    if OLLAMA_TOTAL_TIMEOUT_S < OLLAMA_STREAM_READ_TIMEOUT_S:
        raise RuntimeError(
            "OLLAMA_TOTAL_TIMEOUT_S must be at least OLLAMA_STREAM_READ_TIMEOUT_S, "
            "otherwise the total budget fires before the stall detector can."
        )

    # --- chat retrieval ---------------------------------------------------
    if CHAT_CONTEXT_CHUNKS < 1:
        raise RuntimeError("CHAT_CONTEXT_CHUNKS must be at least 1")
    if CHAT_RETRIEVE_CANDIDATES < CHAT_CONTEXT_CHUNKS:
        raise RuntimeError(
            f"CHAT_RETRIEVE_CANDIDATES={CHAT_RETRIEVE_CANDIDATES} must be at least "
            f"CHAT_CONTEXT_CHUNKS={CHAT_CONTEXT_CHUNKS}, otherwise there is nothing "
            "to filter, deduplicate or diversify."
        )
    if CHAT_MAX_CHUNKS_PER_DOCUMENT < 1:
        raise RuntimeError("CHAT_MAX_CHUNKS_PER_DOCUMENT must be at least 1")
    if not 0.0 <= CHAT_MMR_LAMBDA <= 1.0:
        raise RuntimeError(f"CHAT_MMR_LAMBDA must be in [0, 1], got {CHAT_MMR_LAMBDA}")
    if not 0.0 < CHAT_DEDUP_SIMILARITY <= 1.0:
        raise RuntimeError(
            f"CHAT_DEDUP_SIMILARITY must be in (0, 1], got {CHAT_DEDUP_SIMILARITY}"
        )
    if not 0.0 <= CHAT_MIN_SCORE <= CHAT_ABSTAIN_SCORE <= 1.0:
        raise RuntimeError(
            f"expected 0 <= CHAT_MIN_SCORE ({CHAT_MIN_SCORE}) <= CHAT_ABSTAIN_SCORE "
            f"({CHAT_ABSTAIN_SCORE}) <= 1: a hit good enough to put in the context "
            "must be good enough to answer from."
        )
    if not 0.0 <= CHAT_SCORE_MARGIN <= 1.0:
        raise RuntimeError(f"CHAT_SCORE_MARGIN must be in [0, 1], got {CHAT_SCORE_MARGIN}")
    if CHAT_EXPAND_RADIUS < 0 or CHAT_EXPAND_TOP_N < 0:
        raise RuntimeError("CHAT_EXPAND_RADIUS and CHAT_EXPAND_TOP_N cannot be negative")
    if CHAT_HISTORY_MESSAGES < 0 or CHAT_HISTORY_MESSAGE_CHARS < 1:
        raise RuntimeError(
            "CHAT_HISTORY_MESSAGES cannot be negative and CHAT_HISTORY_MESSAGE_CHARS "
            "must be at least 1"
        )
    # CHAT_MODEL is deliberately NOT validated here. Knowing whether a tag has been
    # pulled requires I/O, and this function runs at import time under alembic, in
    # conftest.py and in every `python -m scripts.*`. That check belongs to
    # chat.ollama_client.health(), which /health exposes.


validate_settings()
