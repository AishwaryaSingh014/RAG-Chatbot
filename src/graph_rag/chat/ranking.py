"""Pure ranking over retrieved candidates. No I/O, no database, no model.

Five things happen here, in this order, and every one of them is a *latency* feature
before it is a quality feature. On CPU the prompt-evaluation phase dominates: a 3B q4
model reads a prompt at roughly 100-200 tok/s and generates at 10-20, so a
4000-token prompt is 20-40 seconds of reading before the first token appears. Each
chunk dropped here is ~600 estimated tokens, i.e. several seconds of latency the user
never waits for. That is also why the context default is 5 chunks and not 10.

    reciprocal_rank_fusion   merge two result sets, keep the best distance
    should_abstain           retrieval clearly failed -> never call the model
    apply_relevance_floor    drop individually weak candidates
    deduplicate              text hash, then cosine
    select_context           MMR + per-document cap, in one loop

Why deduplication and diversity are necessary rather than decorative: our own chunker
manufactures near-duplicates. `CHUNK_OVERLAP_TOKENS = 64` means adjacent prose chunks
literally share 64 tokens of text, and every chunk within a section carries the same
heading prefix inside `content` -- so chunks 12 to 16 of one section have nearly
identical embeddings and will occupy every context slot for any question that section
answers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

from graph_rag.chat.types import Candidate
from graph_rag.config import settings

_RRF_K: Final[int] = 60
"""The standard reciprocal-rank-fusion constant. Damps the difference between rank 1
and rank 2 so a chunk found by *both* queries can outrank one found only by the
better query -- which is the entire point of fusing."""


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity as a plain dot product.

    Valid without dividing by the norms because both `embed_passages` and
    `embed_query` pass `normalize_embeddings=True`, so every vector this sees has
    unit length. Asserting that here would cost a sqrt per pair for a property the
    embedding module already guarantees.
    """
    return sum(x * y for x, y in zip(a, b, strict=True))


def _normalised_text_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).casefold().encode()).hexdigest()


def reciprocal_rank_fusion(
    result_sets: Sequence[Sequence[Candidate]], *, k: int = _RRF_K
) -> list[Candidate]:
    """Merge ranked result sets by reciprocal rank, keeping each chunk's BEST distance.

    The subtlety that has a test of its own: RRF produces an *ordering* and discards
    the original scores, but `should_abstain`, `apply_relevance_floor` and
    `select_context` all read `score`. Returning candidates with a fused
    pseudo-score would silently disable the relevance floor -- fused scores live near
    1/60, far below any threshold, so everything would abstain.

    So the fused ORDER is used for ranking, and each surviving candidate keeps the
    lowest distance (highest score) it achieved in any result set. That is the honest
    number: it is a real cosine distance that this chunk really scored against a
    query we really embedded.
    """
    best: dict[int, Candidate] = {}
    fused: dict[int, float] = {}

    for results in result_sets:
        for rank, candidate in enumerate(results, start=1):
            fused[candidate.chunk_id] = fused.get(candidate.chunk_id, 0.0) + 1.0 / (k + rank)
            incumbent = best.get(candidate.chunk_id)
            if incumbent is None or candidate.distance < incumbent.distance:
                best[candidate.chunk_id] = candidate

    return sorted(
        best.values(),
        # Descending fused rank; ties fall back to the candidate's own ordering so
        # the result is deterministic.
        key=lambda c: (-fused[c.chunk_id], c.sort_key),
    )


def should_abstain(
    candidates: Sequence[Candidate],
    *,
    abstain_score: float | None = None,
) -> tuple[bool, str | None]:
    """Decide whether to answer at all, BEFORE any generation.

    Worth a great deal on CPU: it turns a 40-second confidently-wrong answer into a
    100-millisecond honest one, and because it is pure it makes abstention
    deterministic and fully testable with no Ollama installed.

    Note what this can and cannot catch. It catches "retrieval clearly failed". It
    cannot catch "retrieval found the right document and the right document does not
    say" -- that case belongs to the system prompt, and both paths return the same
    `prompt.ABSTAIN_TEXT` constant so the two cannot drift.

    The threshold is PROVISIONAL and must be measured, not reasoned about: bge does
    not put unrelated pairs near zero. With the query instruction prefix, unrelated
    query/passage pairs sit around 0.5-0.7 cosine and relevant ones around 0.7-0.9,
    so an intuitive 0.3 would never fire and 0.7 would abstain on everything.
    `scripts/calibrate_floor.py` derives it from a real corpus, and
    `chat_messages.top_score` is persisted so production usage keeps correcting it.
    """
    threshold = settings.CHAT_ABSTAIN_SCORE if abstain_score is None else abstain_score

    if not candidates:
        return True, "no_indexed_chunks_matched"

    top = max(candidate.score for candidate in candidates)
    if top < threshold:
        return True, "below_relevance_floor"
    return False, None


def apply_relevance_floor(
    candidates: Sequence[Candidate],
    *,
    min_score: float | None = None,
    margin: float | None = None,
) -> list[Candidate]:
    """Drop individually weak candidates: an absolute floor, then a relative one.

    Two rules with different jobs, which is why both exist:

    * `min_score` is absolute and corpus-dependent -- the number that needs
      calibrating.
    * `margin` is relative: keep only `score >= top_score - margin`. This is far more
      robust to a corpus or model change, but it CANNOT decide abstention, because
      "the best of a uniformly bad set" always passes it. Hence `should_abstain`
      handles that separately.

    The top candidate always survives, whatever the thresholds say. Returning an empty
    context for a question that did not abstain would produce an answer grounded in
    nothing at all, which is strictly worse than one grounded in a weak source.
    """
    floor = settings.CHAT_MIN_SCORE if min_score is None else min_score
    band = settings.CHAT_SCORE_MARGIN if margin is None else margin

    if not candidates:
        return []

    ordered = sorted(candidates, key=lambda c: c.sort_key)
    top_score = ordered[0].score
    relative_floor = top_score - band

    kept = [c for c in ordered if c.score >= floor and c.score >= relative_floor]
    return kept or [ordered[0]]


def deduplicate(
    candidates: Sequence[Candidate],
    vectors: Mapping[int, Sequence[float]] | None = None,
    *,
    similarity: float | None = None,
) -> tuple[list[Candidate], list[int]]:
    """Remove near-identical candidates. Returns `(kept, dropped_chunk_ids)`.

    Two passes, cheapest first:

    1. **Normalised-text hash.** Catches genuinely identical text: the same policy
       paragraph in two reports, a repeated header, a table that appears in a PDF and
       again in its XLSX companion. `documents.sha256` deduplicates identical *files*,
       not identical *sections*, so this is a real gap rather than a redundant check.
    2. **Cosine >= threshold**, reusing the vectors already fetched for MMR, so it
       costs nothing extra.

    The threshold is deliberately high (0.97). At 0.90 we would start dropping
    legitimately distinct chunks that merely share a heading prefix -- which, within a
    section, every one of ours does.

    Dedup stays even though MMR also penalises similarity, because MMR's penalty is
    *soft*: at lambda 0.7 an exact duplicate can still win a slot when the
    alternatives are much weaker. This is the hard drop.

    The higher-scoring member of a pair survives; ties break on the lower chunk_id,
    so the result is deterministic and the same question yields the same citations.
    """
    threshold = settings.CHAT_DEDUP_SIMILARITY if similarity is None else similarity
    vectors = vectors or {}

    kept: list[Candidate] = []
    dropped: list[int] = []
    seen_hashes: dict[str, int] = {}

    for candidate in sorted(candidates, key=lambda c: c.sort_key):
        text_hash = _normalised_text_hash(candidate.content)
        if text_hash in seen_hashes:
            dropped.append(candidate.chunk_id)
            continue

        vector = vectors.get(candidate.chunk_id)
        if vector is not None and any(
            (other := vectors.get(k.chunk_id)) is not None
            and cosine(vector, other) >= threshold
            for k in kept
        ):
            dropped.append(candidate.chunk_id)
            continue

        seen_hashes[text_hash] = candidate.chunk_id
        kept.append(candidate)

    return kept, dropped


def select_context(
    candidates: Sequence[Candidate],
    vectors: Mapping[int, Sequence[float]] | None = None,
    *,
    k: int | None = None,
    lambda_: float | None = None,
    per_document_cap: int | None = None,
) -> list[Candidate]:
    """Pick `k` candidates by maximal marginal relevance under a per-document cap.

    MMR is cheap here for a specific reason. It needs `sim(query, doc)` and
    `sim(doc, doc)`. The first comes free from `1 - distance`, so the query vector is
    never needed again; the second needs the candidates' own vectors, which is exactly
    one `fetch_chunk_vectors` call the retrieval layer already makes. Thirty
    candidates is ~200 dot products of 768 floats in pure Python -- sub-millisecond,
    and not worth importing numpy for.

    Two rules that each earn a named test:

    * **The cap is enforced INSIDE the loop.** Selecting k by MMR and then discarding
      cap violations returns fewer than k chunks.
    * **The cap RELAXES rather than starving.** If the pool cannot fill k while
      honouring the cap -- a single-document corpus, which is the normal state of a
      fresh install -- the cap is lifted for the remaining slots. Without this, a
      one-document corpus silently gets 3 chunks instead of 5.

    MMR's first pick is the relevance argmax regardless of lambda, so the top hit is
    never displaced. Lambda 0.7 emphasises relevance; it is a judgement call rather
    than a measured optimum, and the observable to tune it against is the
    `distinct_documents` field of the `chat_retrieved` log event.

    A cross-encoder reranker would beat this on precision and is the obvious upgrade
    slot -- but it is a second ~400 MB model and a second CPU forward pass per
    candidate, added to a pipeline where prompt evaluation already costs tens of
    seconds, and it would drag torch into this package.
    """
    limit = settings.CHAT_CONTEXT_CHUNKS if k is None else k
    lam = settings.CHAT_MMR_LAMBDA if lambda_ is None else lambda_
    cap = (
        settings.CHAT_MAX_CHUNKS_PER_DOCUMENT
        if per_document_cap is None
        else per_document_cap
    )
    vectors = vectors or {}

    pool = sorted(candidates, key=lambda c: c.sort_key)
    if limit <= 0 or not pool:
        return []

    selected: list[Candidate] = []
    chosen_ids: set[int] = set()
    per_document: dict[int, int] = {}
    # Two passes: the first honours the cap, the second fills any remaining slots
    # without it. `relaxed` is what stops a one-document corpus being starved.
    for relaxed in (False, True):
        while len(selected) < limit:
            best: Candidate | None = None
            best_value = float("-inf")

            for candidate in pool:
                if candidate.chunk_id in chosen_ids:
                    continue
                if not relaxed and per_document.get(candidate.document_id, 0) >= cap:
                    continue

                value = _mmr_value(candidate, selected, vectors, lam)
                if value > best_value:
                    best_value, best = value, candidate

            if best is None:
                break
            selected.append(best)
            chosen_ids.add(best.chunk_id)
            per_document[best.document_id] = per_document.get(best.document_id, 0) + 1

        if len(selected) >= limit:
            break

    return selected


def _mmr_value(
    candidate: Candidate,
    selected: Sequence[Candidate],
    vectors: Mapping[int, Sequence[float]],
    lambda_: float,
) -> float:
    """`lambda * relevance - (1 - lambda) * max_similarity_to_already_selected`.

    With nothing selected yet this is just `lambda * score`, so the first pick is the
    relevance argmax for any lambda -- the top hit is never displaced by diversity.

    When a vector is missing (a chunk whose row exists but whose vector does not, or a
    test passing no vectors at all), the redundancy term is 0 and the candidate is
    ranked on relevance alone. Failing open like that is right: the alternative is
    dropping a genuinely relevant chunk because of a bookkeeping gap.
    """
    relevance = lambda_ * candidate.score
    vector = vectors.get(candidate.chunk_id)
    if vector is None or not selected:
        return relevance

    redundancy = max(
        (
            cosine(vector, other)
            for chosen in selected
            if (other := vectors.get(chosen.chunk_id)) is not None
        ),
        default=0.0,
    )
    return relevance - (1.0 - lambda_) * redundancy


def distinct_documents(candidates: Iterable[Candidate]) -> int:
    """How many separate documents the context draws on.

    The observable for whether the diversity machinery is doing anything. Logged on
    every turn as part of `chat_retrieved`.
    """
    return len({candidate.document_id for candidate in candidates})
