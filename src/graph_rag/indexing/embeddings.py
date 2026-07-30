"""The embedding model, its tokenizer, and the token arithmetic that ties them together.

Everything below was verified against the installed sentence-transformers 5.6.0 /
transformers 5.8.1, not recalled:

    get_sentence_embedding_dimension() -> 768
    max_seq_length                     -> 512
    type(model.tokenizer)              -> BertTokenizer  (vocab 30522)
    encode(..., normalize_embeddings=True) -> unit-length vectors

Two token counts, and the difference matters
--------------------------------------------
`tokenizer.tokenize(text)` excludes `[CLS]`/`[SEP]`; `tokenizer.encode(text)` includes
them. LangChain's `RecursiveCharacterTextSplitter.from_huggingface_tokenizer` uses
`len(tokenizer.tokenize(text))` -- read from its source, not assumed. So a splitter
built with `chunk_size=512` produces chunks of up to 512 *content* tokens, which is
**514 model inputs**, and bge silently truncates the overflow.

Hence two functions with different jobs:

  * `count_content_tokens()` -- what the splitter budgets against
  * `count_tokens()`         -- model-input count, including specials; this is what is
                               stored in `document_chunks.token_count`, so the stored
                               number is the one that determines truncation

and `CONTENT_TOKEN_BUDGET = MAX_SEQ_TOKENS - SPECIAL_TOKEN_COUNT`, which is the number
chunking actually uses. We pass `length_function=count_content_tokens` explicitly
rather than going through `from_huggingface_tokenizer`, for two reasons: the budget and
the measurement must be the same function, and it removes a dependency on a LangChain
internal that could change.

Why these are constants and not settings
----------------------------------------
`MODEL_NAME` and the dimension are fixed. An env var that changes either silently
invalidates every vector already in the database, with nothing able to detect it. A
mismatch should be impossible by construction, not a runtime error on every insert --
so the model's real dimension is asserted against `db.vectors.EMBED_DIM` the first
time the model loads.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from typing import Any, Final

from graph_rag.config.logging import log_event
from graph_rag.db.vectors import EMBED_DIM

MODEL_NAME: Final[str] = "BAAI/bge-base-en-v1.5"

MAX_SEQ_TOKENS: Final[int] = 512
"""bge-base-en-v1.5's hard input window, in model-input tokens (specials included)."""

SPECIAL_TOKEN_COUNT: Final[int] = 2
"""[CLS] and [SEP]. BERT-family; asserted at load time rather than trusted."""

CONTENT_TOKEN_BUDGET: Final[int] = MAX_SEQ_TOKENS - SPECIAL_TOKEN_COUNT
"""510. The number chunking budgets against, so a full chunk is exactly 512 inputs."""

QUERY_INSTRUCTION: Final[str] = (
    "Represent this sentence for searching relevant passages: "
)
"""Prepended to QUERIES ONLY, verbatim from the model card.

The same string is used for bge-small/base/large-en-v1.5. Passages get no prefix.
This asymmetry is not decoration -- it is how the model was trained, and skipping it
measurably degrades recall. `search_chunks` therefore documents that its vector must
come from `embed_query`.
"""

_model: Any = None
_model_lock = threading.Lock()
_tokenizer: Any = None
_tokenizer_lock = threading.Lock()


def get_tokenizer() -> Any:
    """The tokenizer for `MODEL_NAME`, without the ~440 MB of encoder weights.

    `AutoTokenizer` alone is what keeps the tier-1 chunking tests at a couple of
    hundred milliseconds instead of a full model load. The assertions in `get_model()`
    are what make that shortcut safe: if the tokenizer used for chunking were ever a
    different one from the encoder's, every `token_count` in the database would be a
    lie, so the two are compared the first time anything embeds.
    """
    global _tokenizer
    if _tokenizer is None:
        with _tokenizer_lock:
            if _tokenizer is None:
                from transformers import AutoTokenizer

                log_event(logging.INFO, "loading_tokenizer", model=MODEL_NAME)
                _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _tokenizer


def count_content_tokens(text: str) -> int:
    """Tokens excluding `[CLS]`/`[SEP]`. The splitter's length function.

    Matches `len(tokenizer.tokenize(text))`, which is what LangChain's
    `from_huggingface_tokenizer` uses -- so chunk sizes stay comparable with the
    library's own behaviour while the budget accounts for the specials explicitly.
    """
    return len(get_tokenizer().tokenize(text))


def count_tokens(text: str) -> int:
    """Model-input tokens, INCLUDING `[CLS]`/`[SEP]`.

    This is the number stored in `document_chunks.token_count`, because it is the
    number that decides whether bge truncates. A value above `MAX_SEQ_TOKENS` means
    the model saw a truncated chunk -- which is exactly the query that finds
    over-long table chunks.
    """
    return len(get_tokenizer().encode(text))


def get_model() -> Any:
    """The process-wide embedding model, loaded once.

    Lazy double-checked-lock singleton, matching the converter in
    `parsing/docling_engine.py`. Raises `RuntimeError` on any invariant violation
    rather than producing silently wrong vectors.
    """
    global _model
    if _model is None:  # fast path, no lock
        with _model_lock:
            if _model is None:  # re-check under the lock
                _model = _load_and_verify()
    return _model


def _load_and_verify() -> Any:
    import torch
    from sentence_transformers import SentenceTransformer

    # Bound the thread pool: the worker is single-threaded by design, and letting
    # torch grab every core makes the API unresponsive while a job embeds.
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    log_event(logging.INFO, "loading_embedding_model", model=MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # --- 1. dimension must match the pgvector column -------------------------
    # `get_embedding_dimension` exists on this version too; prefer it if present,
    # since this API has been renamed before.
    getter = getattr(model, "get_embedding_dimension", None) or (
        model.get_sentence_embedding_dimension
    )
    dimension = int(getter())
    if dimension != EMBED_DIM:
        raise RuntimeError(
            f"{MODEL_NAME} produces {dimension}-dim vectors but "
            f"document_chunk_vectors.embedding is vector({EMBED_DIM}). Change "
            "db.vectors.EMBED_DIM and add a migration -- do not edit migration 0002."
        )

    # --- 2. the chunking tokenizer must BE the encoder's tokenizer ------------
    # Otherwise every token_count and every budget in the database is measured with
    # the wrong ruler.
    tokenizer = get_tokenizer()
    encoder_tokenizer = getattr(model, "tokenizer", None)
    if encoder_tokenizer is not None:
        ours = (tokenizer.vocab_size, str(tokenizer.name_or_path))
        theirs = (encoder_tokenizer.vocab_size, str(encoder_tokenizer.name_or_path))
        if ours != theirs:
            raise RuntimeError(
                f"chunking is sized with {ours} but the encoder uses {theirs}; "
                "token_count would be measured against the wrong tokenizer"
            )

    # --- 3. the window must be at least what chunking assumes ----------------
    max_seq = int(getattr(model, "max_seq_length", MAX_SEQ_TOKENS))
    if max_seq < MAX_SEQ_TOKENS:
        raise RuntimeError(
            f"{MODEL_NAME} max_seq_length={max_seq} is below MAX_SEQ_TOKENS="
            f"{MAX_SEQ_TOKENS}; chunks would be silently truncated"
        )

    # --- 4. the special-token count must be the assumed 2 --------------------
    # SPECIAL_TOKEN_COUNT feeds CONTENT_TOKEN_BUDGET, so verify rather than trust.
    probe = "x"
    specials = len(tokenizer.encode(probe)) - len(tokenizer.tokenize(probe))
    if specials != SPECIAL_TOKEN_COUNT:
        raise RuntimeError(
            f"{MODEL_NAME} adds {specials} special tokens but SPECIAL_TOKEN_COUNT is "
            f"{SPECIAL_TOKEN_COUNT}; CONTENT_TOKEN_BUDGET would be wrong"
        )

    log_event(
        logging.INFO,
        "embedding_model_loaded",
        model=MODEL_NAME,
        dim=dimension,
        max_seq=max_seq,
        content_budget=CONTENT_TOKEN_BUDGET,
    )
    return model


def embed_passages(texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
    """Embed chunks for indexing. No query prefix.

    `normalize_embeddings=True` so `1 - cosine_distance` is a clean similarity, and so
    a future switch of pgvector operator or index class cannot change the ranking.
    """
    if not texts:
        return []
    vectors = get_model().encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [[float(value) for value in vector] for vector in vectors]


def embed_query(query: str) -> list[float]:
    """Embed a search query, WITH the bge instruction prefix.

    Use this and never `embed_passages` on the retrieval side. The prefix is what the
    model was trained to expect from a query, and omitting it costs recall silently.
    """
    vector = get_model().encode(
        QUERY_INSTRUCTION + query,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [float(value) for value in vector]


def model_fingerprint() -> str:
    """Identifies the model that produced a vector, stored alongside every chunk."""
    return f"{MODEL_NAME}@{EMBED_DIM}"


def is_loaded() -> bool:
    return _model is not None


def reset_for_tests() -> None:
    global _model, _tokenizer
    with _model_lock:
        _model = None
    with _tokenizer_lock:
        _tokenizer = None
