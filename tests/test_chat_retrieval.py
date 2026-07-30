"""Tier 2: retrieval against a real Postgres, with hand-written vectors and no model.

`embed_query` is monkeypatched, so nothing here loads 440 MB of encoder weights. The
vectors are constructed so that cosine distance is exactly predictable: with a query
along axis 0, a chunk vector of `[cos t, sin t, 0, ...]` has cosine similarity `cos t`,
hence `score == cos t`. That makes "this chunk scores 0.8" a fact rather than a hope,
which is what lets the relevance floor be tested at all.

Skips rather than fails without a database -- see the `requires_database` marker in
conftest. A skip says "not verified here"; an error says "broken".
"""

from __future__ import annotations

import math

import pytest

from conftest import requires_database
from graph_rag.chat import retrieval
from graph_rag.chat.types import RetrievalQuery
from graph_rag.db.enums import ChunkContentType, PageSource
from graph_rag.db.models import Document, DocumentChunk
from graph_rag.db.vectors import EMBED_DIM, store_chunk_vectors
from graph_rag.indexing.embeddings import MODEL_NAME

pytestmark = [pytest.mark.db, requires_database]


def unit_vector(axis: int = 0) -> list[float]:
    vector = [0.0] * EMBED_DIM
    vector[axis] = 1.0
    return vector


def vector_scoring(score: float) -> list[float]:
    """A unit vector whose cosine similarity to `unit_vector(0)` is exactly `score`."""
    vector = [0.0] * EMBED_DIM
    vector[0] = score
    vector[1] = math.sqrt(max(0.0, 1.0 - score * score))
    return vector


def make_document(db, *, sha_suffix: str, filename: str = "report.pdf") -> Document:
    sha = (sha_suffix * 64)[:64]
    document = Document(
        sha256=sha,
        original_filename=filename,
        byte_size=1024,
        doc_format="pdf",
        original_path=f"originals/{sha[:2]}/{sha}/original.pdf",
        artifact_dir=f"parsed/{sha[:2]}/{sha}",
        content_md_path=f"parsed/{sha[:2]}/{sha}/content.md",
        docling_json_path=f"parsed/{sha[:2]}/{sha}/docling.json",
        embedding_model=MODEL_NAME,
        embedding_dim=EMBED_DIM,
    )
    db.add(document)
    db.flush()
    return document


def add_chunk(
    db,
    document: Document,
    *,
    index: int,
    content: str,
    score: float,
    heading: str | None = "Results",
    page_no: int | None = 3,
    page_source: PageSource = PageSource.PROVENANCE,
) -> DocumentChunk:
    """A chunk plus a vector at a known distance from `unit_vector(0)`."""
    chunk = DocumentChunk(
        document_id=document.id,
        chunk_index=index,
        content=content,
        content_type=ChunkContentType.PROSE,
        heading_path=heading,
        page_no=page_no,
        page_source=page_source,
        token_count=max(1, len(content.split())),
        char_count=max(1, len(content)),
        embedding_model=MODEL_NAME,
    )
    db.add(chunk)
    db.flush()
    store_chunk_vectors(db, [(chunk.id, vector_scoring(score))])
    db.flush()
    return chunk


@pytest.fixture()
def stub_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """`embed_query` returns the axis-0 unit vector, loading no model."""
    monkeypatch.setattr(
        "graph_rag.chat.retrieval.embeddings.embed_query",
        lambda text: unit_vector(0),
    )


# --- search and hydration ---------------------------------------------------


def test_retrieval_returns_chunks_in_rank_order_and_not_dictionary_order(
    db, stub_embed: None
) -> None:
    """`load_chunks_by_ids` returns a mapping, and traversing it would scramble the
    ranking the index scan just produced. `api/routers/search.py` makes the same point
    about the same function.
    """
    document = make_document(db, sha_suffix="a")
    add_chunk(db, document, index=0, content="weakest match", score=0.40)
    add_chunk(db, document, index=1, content="strongest match", score=0.95)
    add_chunk(db, document, index=2, content="middling match", score=0.70)

    candidates = retrieval.search(db, RetrievalQuery(primary="anything"), candidates=10)

    assert [c.content for c in candidates] == [
        "strongest match",
        "middling match",
        "weakest match",
    ]
    assert candidates[0].score > candidates[1].score > candidates[2].score


def test_a_candidate_carries_its_documents_filename_and_its_own_page_provenance(
    db, stub_embed: None
) -> None:
    """Everything a citation needs, resolved while the Session is still open -- which is
    the reason retrieval converts to plain data here rather than passing ORM rows on.
    """
    document = make_document(db, sha_suffix="b", filename="quarterly.pdf")
    add_chunk(
        db,
        document,
        index=0,
        content="Revenue grew.",
        score=0.9,
        heading="Results > North",
        page_no=7,
    )

    candidate = retrieval.search(db, RetrievalQuery(primary="q"), candidates=5)[0]

    assert candidate.original_filename == "quarterly.pdf"
    assert candidate.heading_path == "Results > North"
    assert candidate.page_no == 7
    assert candidate.page_source is PageSource.PROVENANCE
    assert candidate.doc_format == "pdf"


def test_a_candidate_is_plain_data_that_survives_its_session_being_closed(
    db, stub_embed: None
) -> None:
    """The SSE generator runs AFTER the route handler returns, so anything holding an
    ORM row would raise DetachedInstanceError on every streamed turn. This is the test
    that pins that conversion down.
    """
    document = make_document(db, sha_suffix="c")
    add_chunk(db, document, index=0, content="text", score=0.9)
    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=5)

    db.close()

    # No database access of any kind; all attributes are already materialised.
    assert candidates[0].original_filename == "report.pdf"
    assert candidates[0].content == "text"


def test_restricting_to_one_document_returns_only_that_documents_chunks(
    db, stub_embed: None
) -> None:
    wanted = make_document(db, sha_suffix="d", filename="wanted.pdf")
    other = make_document(db, sha_suffix="e", filename="other.pdf")
    add_chunk(db, wanted, index=0, content="from the wanted document", score=0.70)
    add_chunk(db, other, index=0, content="from the other document", score=0.95)

    candidates = retrieval.search(
        db, RetrievalQuery(primary="q"), candidates=10, document_id=wanted.id
    )

    assert [c.original_filename for c in candidates] == ["wanted.pdf"]


def test_an_empty_corpus_returns_no_candidates_rather_than_raising(
    db, stub_embed: None
) -> None:
    assert retrieval.search(db, RetrievalQuery(primary="q"), candidates=5) == []


def test_two_queries_are_fused_into_one_ranking(db, stub_embed: None) -> None:
    """When the follow-up gate condenses a question, both the condensed and the raw form
    are searched. Fusion must return one deduplicated list, not two concatenated ones.
    """
    document = make_document(db, sha_suffix="f")
    add_chunk(db, document, index=0, content="one", score=0.90)
    add_chunk(db, document, index=1, content="two", score=0.80)

    fused = retrieval.search(
        db,
        RetrievalQuery(primary="condensed form", also_search="raw form", condensed=True),
        candidates=10,
    )

    assert len(fused) == 2, "the same chunks found twice must not appear twice"
    assert {c.content for c in fused} == {"one", "two"}


# --- vectors for MMR --------------------------------------------------------


def test_candidate_vectors_are_fetched_in_one_query_for_mmr(db, stub_embed: None) -> None:
    document = make_document(db, sha_suffix="g")
    add_chunk(db, document, index=0, content="one", score=0.90)
    add_chunk(db, document, index=1, content="two", score=0.80)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    vectors = retrieval.vectors_for(db, candidates)

    assert set(vectors) == {c.chunk_id for c in candidates}
    assert all(len(vector) == EMBED_DIM for vector in vectors.values())


def test_asking_for_vectors_of_nothing_costs_no_query(db) -> None:
    assert retrieval.vectors_for(db, []) == {}


# --- neighbour expansion ----------------------------------------------------


def test_neighbour_expansion_adds_the_surrounding_chunks_of_the_same_document(
    db, stub_embed: None
) -> None:
    """A 510-token cut lands mid-argument: chunk n+1 holds the rest of the answer while
    its own embedding is about something else, so it is never retrieved on its merits.
    """
    document = make_document(db, sha_suffix="h")
    add_chunk(db, document, index=0, content="before the hit", score=0.30)
    hit = add_chunk(db, document, index=1, content="the hit", score=0.95)
    add_chunk(db, document, index=2, content="after the hit", score=0.30)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    top = next(c for c in candidates if c.chunk_id == hit.id)

    expansions = retrieval.expand_neighbours(db, [top], top_n=1, radius=1)

    assert set(expansions) == {hit.id}
    assert {n.content for n in expansions[hit.id]} == {"before the hit", "after the hit"}


def test_neighbour_expansion_never_crosses_into_another_document(
    db, stub_embed: None
) -> None:
    """The lookup key is (document_id, chunk_index), so this structurally cannot happen
    -- which is a claim about code that can be edited, hence the test.
    """
    first = make_document(db, sha_suffix="i", filename="first.pdf")
    second = make_document(db, sha_suffix="j", filename="second.pdf")
    hit = add_chunk(db, first, index=0, content="only chunk of the first", score=0.95)
    add_chunk(db, second, index=1, content="a chunk of the second", score=0.30)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    top = next(c for c in candidates if c.chunk_id == hit.id)

    expansions = retrieval.expand_neighbours(db, [top], top_n=1, radius=1)
    assert expansions == {}


def test_a_neighbour_that_was_already_selected_is_not_added_twice(
    db, stub_embed: None
) -> None:
    """Otherwise the same text appears under two different markers, and the model sees
    one source presented as two -- inflating apparent corroboration.
    """
    document = make_document(db, sha_suffix="k")
    first = add_chunk(db, document, index=0, content="chunk zero", score=0.95)
    second = add_chunk(db, document, index=1, content="chunk one", score=0.90)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    both = [c for c in candidates if c.chunk_id in {first.id, second.id}]

    expansions = retrieval.expand_neighbours(db, both, top_n=2, radius=1)

    expanded_ids = {n.chunk_id for group in expansions.values() for n in group}
    assert first.id not in expanded_ids
    assert second.id not in expanded_ids


def test_only_the_highest_ranked_selections_are_expanded(db, stub_embed: None) -> None:
    """A neighbour costs about as many tokens as a whole distinct source, so expansion
    is rationed rather than applied to everything.
    """
    document = make_document(db, sha_suffix="l")
    for index in range(6):
        add_chunk(db, document, index=index, content=f"chunk {index}", score=0.9 - index * 0.05)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    expansions = retrieval.expand_neighbours(db, candidates, top_n=1, radius=1)

    assert len(expansions) == 1
    assert next(iter(expansions)) == candidates[0].chunk_id


def test_expansion_at_the_start_of_a_document_does_not_look_for_index_minus_one(
    db, stub_embed: None
) -> None:
    document = make_document(db, sha_suffix="m")
    hit = add_chunk(db, document, index=0, content="the first chunk", score=0.95)
    add_chunk(db, document, index=1, content="the second chunk", score=0.30)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    top = next(c for c in candidates if c.chunk_id == hit.id)

    expansions = retrieval.expand_neighbours(db, [top], top_n=1, radius=1)
    assert [n.content for n in expansions[hit.id]] == ["the second chunk"]


def test_expansion_is_skipped_entirely_when_it_is_turned_off(
    db, stub_embed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("graph_rag.config.settings.CHAT_EXPAND_NEIGHBOURS", False)

    document = make_document(db, sha_suffix="n")
    hit = add_chunk(db, document, index=0, content="the hit", score=0.95)
    add_chunk(db, document, index=1, content="the neighbour", score=0.30)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    top = next(c for c in candidates if c.chunk_id == hit.id)

    assert retrieval.expand_neighbours(db, [top]) == {}


def test_a_zero_radius_expands_nothing(db, stub_embed: None) -> None:
    document = make_document(db, sha_suffix="o")
    hit = add_chunk(db, document, index=1, content="the hit", score=0.95)
    add_chunk(db, document, index=2, content="the neighbour", score=0.30)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    top = next(c for c in candidates if c.chunk_id == hit.id)

    assert retrieval.expand_neighbours(db, [top], top_n=2, radius=0) == {}


# --- ranking end to end -----------------------------------------------------


def test_ranking_filters_deduplicates_and_diversifies_in_one_call(
    db, stub_embed: None
) -> None:
    first = make_document(db, sha_suffix="p", filename="first.pdf")
    second = make_document(db, sha_suffix="q", filename="second.pdf")

    add_chunk(db, first, index=0, content="the strong unique claim", score=0.90)
    add_chunk(db, first, index=1, content="the strong unique claim", score=0.88)  # duplicate
    add_chunk(db, second, index=0, content="a different document's claim", score=0.80)
    add_chunk(db, first, index=2, content="far too weak to include", score=0.10)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=20)
    vectors = retrieval.vectors_for(db, candidates)
    selected, dropped = retrieval.rank(candidates, vectors, k=5)

    contents = [c.content for c in selected]
    assert "the strong unique claim" in contents
    assert contents.count("the strong unique claim") == 1, "the duplicate must be dropped"
    assert "far too weak to include" not in contents
    assert len(dropped) == 1


def test_the_relevance_floor_and_abstention_agree_about_a_hopeless_corpus(
    db, stub_embed: None
) -> None:
    """Everything scores below the abstention threshold, so the model must never be
    reached -- and the floor must still return the top candidate rather than nothing,
    so the two mechanisms cannot contradict each other.
    """
    from graph_rag.chat.ranking import should_abstain

    document = make_document(db, sha_suffix="r")
    add_chunk(db, document, index=0, content="unrelated", score=0.20)

    candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=10)
    abstain, reason = should_abstain(candidates, abstain_score=0.55)

    assert abstain is True
    assert reason == "below_relevance_floor"
    assert len(retrieval.rank(candidates, {}, k=5)[0]) == 1


# --- transaction discipline -------------------------------------------------


def test_retrieval_never_commits(db, stub_embed: None) -> None:
    """Invariant 2. Retrieval is a reader; the route handler owns the transaction. A
    commit here would make a half-written chat turn durable.
    """
    document = make_document(db, sha_suffix="s")
    add_chunk(db, document, index=0, content="text", score=0.9)

    committed: list[bool] = []
    original = db.commit
    db.commit = lambda *a, **k: committed.append(True)  # type: ignore[method-assign]
    try:
        candidates = retrieval.search(db, RetrievalQuery(primary="q"), candidates=5)
        vectors = retrieval.vectors_for(db, candidates)
        retrieval.rank(candidates, vectors, k=5)
        retrieval.expand_neighbours(db, candidates)
    finally:
        db.commit = original  # type: ignore[method-assign]

    assert committed == []


# --- service.prepare: everything except generation ---------------------------


def test_prepare_builds_a_prompt_from_the_retrieved_chunks(db, stub_embed: None) -> None:
    """The tier-2 half of the pipeline: retrieval, ranking, budgeting and message
    assembly against a real database with no LLM anywhere. That split is why
    `prepare()` is a separate function from `answer()`.
    """
    from graph_rag.chat import service

    document = make_document(db, sha_suffix="t", filename="quarterly.pdf")
    add_chunk(db, document, index=0, content="Revenue in the north grew 12%.", score=0.90)
    add_chunk(db, document, index=1, content="Costs in the north fell 3%.", score=0.80)

    prepared = service.prepare(db, "what happened to revenue?")

    assert prepared.abstained is False
    assert prepared.messages[0].role == "system"
    assert prepared.messages[-1].role == "user"
    assert "Revenue in the north grew 12%." in prepared.messages[-1].content
    assert "quarterly.pdf" in prepared.messages[-1].content
    assert [source.marker for source in prepared.sources] == [1, 2]
    assert prepared.estimated_prompt_tokens > 0
    assert prepared.top_score == pytest.approx(0.90, abs=1e-6)


def test_prepare_abstains_without_building_a_prompt_when_nothing_matches(
    db, stub_embed: None
) -> None:
    """No messages at all, so there is nothing for a caller to accidentally send."""
    from graph_rag.chat import service

    document = make_document(db, sha_suffix="u")
    add_chunk(db, document, index=0, content="entirely unrelated content", score=0.15)

    prepared = service.prepare(db, "what is the capital of Peru?")

    assert prepared.abstained is True
    assert prepared.abstain_reason == "below_relevance_floor"
    assert prepared.messages == []
    assert prepared.sources == []
    assert prepared.top_score == pytest.approx(0.15, abs=1e-6)


def test_prepare_on_an_empty_corpus_abstains_with_the_no_chunks_reason(
    db, stub_embed: None
) -> None:
    from graph_rag.chat import service

    prepared = service.prepare(db, "anything at all")

    assert prepared.abstained is True
    assert prepared.abstain_reason == "no_indexed_chunks_matched"
    assert prepared.top_score is None


def test_prepare_restricted_to_one_document_only_cites_that_document(
    db, stub_embed: None
) -> None:
    from graph_rag.chat import service

    wanted = make_document(db, sha_suffix="v", filename="wanted.pdf")
    other = make_document(db, sha_suffix="w", filename="other.pdf")
    add_chunk(db, wanted, index=0, content="the wanted content", score=0.70)
    add_chunk(db, other, index=0, content="the other content", score=0.95)

    prepared = service.prepare(db, "a question", document_id=wanted.id)

    assert [s.candidate.original_filename for s in prepared.sources] == ["wanted.pdf"]
    assert "the other content" not in prepared.messages[-1].content


def test_prepare_condenses_a_followup_and_records_what_it_embedded(
    db, stub_embed: None
) -> None:
    """`retrieval_query` is persisted on the message so a bad retrieval is explainable
    after the fact rather than mysterious.
    """
    from graph_rag.chat import service
    from graph_rag.chat.types import Turn

    document = make_document(db, sha_suffix="x")
    add_chunk(db, document, index=0, content="Revenue by region.", score=0.85)

    history = [
        Turn(ChatRole.USER, "what were the revenue figures for the north region?"),
        Turn(ChatRole.ASSISTANT, "Revenue in the north grew 12% [1]."),
    ]
    prepared = service.prepare(db, "and the south?", history)

    assert prepared.query.condensed is True
    assert "north region" in prepared.query.primary
    assert prepared.query.also_search == "and the south?"


def test_prepare_includes_the_conversation_history_in_the_prompt(
    db, stub_embed: None
) -> None:
    from graph_rag.chat import service
    from graph_rag.chat.types import Turn

    document = make_document(db, sha_suffix="y")
    add_chunk(db, document, index=0, content="Revenue grew.", score=0.85)

    history = [
        Turn(ChatRole.USER, "an earlier question about revenue"),
        Turn(ChatRole.ASSISTANT, "an earlier answer [1]"),
    ]
    prepared = service.prepare(db, "and now what about the following year", history)

    roles = [message.role for message in prepared.messages]
    assert roles == ["system", "user", "assistant", "user"]
    assert "an earlier question about revenue" in prepared.messages[1].content
    assert "[1]" not in prepared.messages[2].content, "stale markers must be stripped"


def test_prepare_never_commits(db, stub_embed: None) -> None:
    from graph_rag.chat import service

    document = make_document(db, sha_suffix="z")
    add_chunk(db, document, index=0, content="text", score=0.9)

    committed: list[bool] = []
    original = db.commit
    db.commit = lambda *a, **k: committed.append(True)  # type: ignore[method-assign]
    try:
        service.prepare(db, "a question")
    finally:
        db.commit = original  # type: ignore[method-assign]

    assert committed == []


def test_prepare_merges_a_neighbouring_chunk_into_its_sources_block(
    db, stub_embed: None
) -> None:
    """The reason neighbour expansion exists: a 510-token cut leaves the rest of the
    answer in chunk n+1, whose own embedding is about something else.
    """
    from graph_rag.chat import service

    document = make_document(db, sha_suffix="0")
    add_chunk(db, document, index=0, content="THE STRONG HIT about revenue", score=0.95)
    add_chunk(db, document, index=1, content="THE CONTINUATION of that argument", score=0.20)

    prepared = service.prepare(db, "revenue?", context_chunks=1)

    rendered = prepared.messages[-1].content
    assert "THE STRONG HIT about revenue" in rendered
    assert "THE CONTINUATION of that argument" in rendered
    assert rendered.count("<<<SOURCE") == 1, "a neighbour shares its parent's marker"
    assert prepared.sources[0].expanded_chunk_ids
