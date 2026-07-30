"""The turn: retrieve, decide whether to answer, generate, map citations.

Three entry points, and the split between the first and the other two is the important
one:

    prepare(db, question, history, ...) -> Prepared
        Everything EXCEPT generation. Takes a Session, never commits. This is what lets
        tier-2 tests cover retrieval, ranking, budgeting and message assembly against a
        real database with no LLM anywhere -- and it is what makes abstention testable
        by asserting the generator was never called.

    answer(prepared, generate) -> Answer
        One blocking generation. Takes NO Session, because by the time it runs the
        request's session may be gone.

    stream_answer(prepared, generate_stream) -> AnswerStream
        The same, incrementally. Also takes no Session.

`generate` is a parameter rather than an import, which is what lets the API inject a stub
via `app.dependency_overrides` instead of monkeypatching a module global.

Nothing here commits. The route handler owns the transaction -- see CLAUDE.md invariant 2.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence

from sqlalchemy.orm import Session

from graph_rag.chat import citations as citations_module
from graph_rag.chat import prompt as prompt_module
from graph_rag.chat import query_rewrite, ranking, retrieval
from graph_rag.chat.types import (
    Answer,
    Candidate,
    CompletionStats,
    Generate,
    GenerateStream,
    LlmMessage,
    Neighbour,
    Prepared,
    Source,
    Turn,
)
from graph_rag.config import settings
from graph_rag.config.logging import log_event
from graph_rag.db.enums import ChatRole
from graph_rag.db.models import ChatMessage


def turns_from_messages(messages: Sequence[ChatMessage]) -> list[Turn]:
    """ORM rows to plain data, while the Session is still open.

    Same reason as `retrieval.to_candidate`: the streaming generator runs after the
    handler returns, and an ORM row read there raises `DetachedInstanceError`.
    """
    return [Turn(role=message.role, content=message.content) for message in messages]


def prepare(
    db: Session,
    question: str,
    history: Sequence[Turn] = (),
    *,
    document_id: int | None = None,
    context_chunks: int | None = None,
) -> Prepared:
    """Retrieve, rank and build the prompt. No generation, no commit.

    Abstains before building anything when retrieval clearly failed, which on CPU turns
    a 40-second confidently-wrong answer into a 100-millisecond honest one.
    """
    query = query_rewrite.build_retrieval_query(question, history)

    candidates = retrieval.search(
        db, query, candidates=settings.CHAT_RETRIEVE_CANDIDATES, document_id=document_id
    )
    top_score = max((candidate.score for candidate in candidates), default=None)

    abstain, abstain_reason = ranking.should_abstain(candidates)
    if abstain:
        log_event(
            logging.INFO,
            "chat_abstained",
            reason=abstain_reason,
            candidates=len(candidates),
            top_score=None if top_score is None else round(top_score, 4),
            threshold=settings.CHAT_ABSTAIN_SCORE,
            document_id=document_id,
        )
        return Prepared(
            question=question,
            query=query,
            messages=[],
            sources=[],
            history=list(history),
            top_score=top_score,
            abstained=True,
            abstain_reason=abstain_reason,
            candidates_considered=len(candidates),
        )

    vectors = retrieval.vectors_for(db, candidates)
    selected, dropped = retrieval.rank(candidates, vectors, k=context_chunks)
    retrieval.log_retrieval(query, candidates, selected, dropped, document_id=document_id)
    if dropped:
        log_event(logging.DEBUG, "chat_deduplicated", chunk_ids=list(dropped))

    budget = prompt_module.prompt_budget_tokens()
    history_cost = sum(
        prompt_module.estimate_llm_tokens(turn.content)
        for turn in prompt_module.cap_history(history)
    )
    fixed_cost = (
        prompt_module.estimate_llm_tokens(prompt_module.SYSTEM_PROMPT)
        + prompt_module.estimate_llm_tokens(question)
        # The scaffolding of the user message itself: headings and the restated rule.
        + prompt_module.estimate_llm_tokens(prompt_module.render_user_message(question, []))
    )
    sources, dropped_for_budget = prompt_module.fit_sources(
        selected, available_tokens=max(0, budget - fixed_cost - history_cost)
    )

    expansions = _expansions_within_budget(
        db,
        sources,
        available_tokens=budget - fixed_cost - history_cost - _cost_of(sources),
    )

    messages = prompt_module.build_messages(
        question, sources, history, expansions=expansions, budget=budget
    )
    estimated = prompt_module.count_marker_tokens(messages)

    log_event(
        logging.INFO,
        "chat_prompt_built",
        sources=len(sources),
        dropped_for_budget=dropped_for_budget,
        expanded=len(expansions),
        estimated_prompt_tokens=estimated,
        num_ctx=settings.CHAT_NUM_CTX,
    )

    return Prepared(
        question=question,
        query=query,
        messages=messages,
        sources=_with_expansions(sources, expansions),
        history=list(history),
        top_score=top_score,
        abstained=False,
        estimated_prompt_tokens=estimated,
        sources_dropped_for_budget=dropped_for_budget,
        candidates_considered=len(candidates),
        deduplicated_chunk_ids=tuple(dropped),
    )


def _cost_of(sources: Sequence[Source]) -> int:
    return sum(
        prompt_module.estimate_llm_tokens(
            prompt_module.render_source_block(source.marker, source.candidate)
        )
        for source in sources
    )


def _expansions_within_budget(
    db: Session, sources: Sequence[Source], *, available_tokens: int
) -> dict[int, list[Neighbour]]:
    """Neighbour expansion, spending only what the sources left over.

    A neighbour costs about as many tokens as a whole distinct source, so it must never
    win that trade -- hence expansion runs last and only with leftover budget. A
    truncated source is never expanded: it did not fit as it was.
    """
    if available_tokens <= 0 or any(source.truncated for source in sources):
        return {}

    candidates = [source.candidate for source in sources]
    proposed = retrieval.expand_neighbours(db, candidates)
    if not proposed:
        return {}

    affordable: dict[int, list[Neighbour]] = {}
    remaining = available_tokens
    for candidate in candidates:
        for neighbour in proposed.get(candidate.chunk_id, []):
            cost = prompt_module.estimate_llm_tokens(neighbour.content)
            if cost > remaining:
                return affordable
            remaining -= cost
            affordable.setdefault(candidate.chunk_id, []).append(neighbour)
    return affordable


def _with_expansions(
    sources: Sequence[Source], expansions: dict[int, list[Neighbour]]
) -> list[Source]:
    """Record on each Source which neighbours were actually merged into its block."""
    from dataclasses import replace

    return [
        replace(
            source,
            expanded_chunk_ids=tuple(
                neighbour.chunk_id
                for neighbour in expansions.get(source.candidate.chunk_id, [])
            ),
        )
        for source in sources
    ]


def _abstention(prepared: Prepared, duration_ms: int) -> Answer:
    return Answer(
        text=prompt_module.ABSTAIN_TEXT,
        sources=[],
        citations=[],
        invalid_citations=[],
        abstained=True,
        abstain_reason=prepared.abstain_reason,
        duration_ms=duration_ms,
    )


_INCOMPLETE_REASONS = frozenset({"length", "client_timeout", "client_disconnected"})
"""Generation stopped before the model was finished: the token cap, our own wall-clock
budget, or the reader going away. All three mean the text is not the whole answer."""


def _finish(prepared: Prepared, text: str, stats: CompletionStats | None, duration_ms: int) -> Answer:
    """Map citations, audit the token estimate, and assemble the Answer."""
    found, invalid = citations_module.map_citations(text, prepared.sources)
    truncated = bool(stats is not None and stats.done_reason in _INCOMPLETE_REASONS)

    if invalid:
        log_event(
            logging.WARNING,
            "chat_invalid_citation",
            markers=invalid,
            offered=len(prepared.sources),
            model=None if stats is None else stats.model,
        )
    if not found and prepared.sources and not truncated:
        # Only warn about a COMPLETE answer that cited nothing. An answer cut off by the
        # token cap or a disconnect has no citations because the model never reached
        # them, and warning about that would train the reader to ignore the log line
        # that actually means "this model is ignoring rule 2".
        log_event(
            logging.WARNING,
            "chat_answer_uncited",
            sources=len(prepared.sources),
            model=None if stats is None else stats.model,
        )

    _audit_prompt_estimate(prepared, stats)

    return Answer(
        text=text,
        sources=prepared.sources,
        citations=found,
        invalid_citations=invalid,
        abstained=False,
        stats=stats,
        duration_ms=duration_ms,
        truncated=truncated,
    )


def _audit_prompt_estimate(prepared: Prepared, stats: CompletionStats | None) -> None:
    """Compare our estimate against `prompt_eval_count` -- the model's real count.

    The estimate is a proxy by necessity: the only tokenizer in this project is bge's,
    which no Ollama model uses. This is the check that turns that proxy from an
    assumption into a measured quantity, on every single turn.
    """
    if stats is None or stats.prompt_tokens is None:
        return

    if stats.prompt_tokens > prepared.estimated_prompt_tokens:
        log_event(
            logging.WARNING,
            "chat_prompt_estimate_low",
            estimated=prepared.estimated_prompt_tokens,
            reported=stats.prompt_tokens,
            num_ctx=settings.CHAT_NUM_CTX,
        )

    if stats.prompt_tokens >= settings.CHAT_NUM_CTX - settings.CHAT_MAX_TOKENS:
        log_event(
            logging.WARNING,
            "chat_context_window_pressure",
            reported=stats.prompt_tokens,
            num_ctx=settings.CHAT_NUM_CTX,
            reserved_for_answer=settings.CHAT_MAX_TOKENS,
            consequence="an over-long prompt is truncated by Ollama, not refused",
        )


def answer(prepared: Prepared, generate: Generate) -> Answer:
    """One blocking generation. Takes no Session.

    On the abstention path `generate` is **never called** -- which is the strongest form
    of that guarantee, and what a test asserts.
    """
    started = time.perf_counter()

    if prepared.abstained:
        return _abstention(prepared, int((time.perf_counter() - started) * 1000))

    completion = generate(prepared.messages)
    duration_ms = int((time.perf_counter() - started) * 1000)

    log_event(
        logging.INFO,
        "chat_generated",
        model=completion.stats.model,
        prompt_tokens=completion.stats.prompt_tokens,
        completion_tokens=completion.stats.completion_tokens,
        done_reason=completion.stats.done_reason,
        duration_ms=duration_ms,
    )
    return _finish(prepared, completion.content, completion.stats, duration_ms)


class AnswerStream:
    """An iterator of text deltas that assembles an `Answer` once exhausted.

    Iterating yields the deltas; `result` is populated when iteration completes, so the
    caller can persist the finished turn afterwards. That two-phase shape is what the SSE
    endpoint needs: the deltas go out as they arrive, and the row is written at the end.

    `close()` finalises early on a client disconnect, keeping the partial text rather
    than discarding what the user already saw.
    """

    __slots__ = ("_generate", "_prepared", "_pieces", "_stats", "_started", "result")

    def __init__(self, prepared: Prepared, generate_stream: GenerateStream) -> None:
        self._prepared = prepared
        self._generate = generate_stream
        self._pieces: list[str] = []
        self._stats: CompletionStats | None = None
        self._started = time.perf_counter()
        self.result: Answer | None = None

    @property
    def text(self) -> str:
        return "".join(self._pieces)

    def _elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._started) * 1000)

    def __iter__(self) -> Iterator[str]:
        if self._prepared.abstained:
            self.result = _abstention(self._prepared, self._elapsed_ms())
            yield self.result.text
            return

        for chunk in self._generate(self._prepared.messages):
            if chunk.text:
                self._pieces.append(chunk.text)
                yield chunk.text
            if chunk.done:
                self._stats = chunk.stats
                break

        if self._stats is not None:
            log_event(
                logging.INFO,
                "chat_generated",
                model=self._stats.model,
                prompt_tokens=self._stats.prompt_tokens,
                completion_tokens=self._stats.completion_tokens,
                done_reason=self._stats.done_reason,
                duration_ms=self._elapsed_ms(),
                streamed=True,
            )
        self.result = _finish(self._prepared, self.text, self._stats, self._elapsed_ms())

    def close(self, *, reason: str = "client_disconnected") -> Answer:
        """Finalise a stream that stopped early, keeping the partial answer.

        Called when the client goes away mid-generation. Discarding the text would mean
        the user saw an answer that was never recorded, and the session would read as
        though the question had gone unanswered.
        """
        if self.result is None:
            stats = self._stats or CompletionStats(
                model=settings.CHAT_MODEL, done_reason=reason
            )
            self.result = _finish(self._prepared, self.text, stats, self._elapsed_ms())
        return self.result


def stream_answer(prepared: Prepared, generate_stream: GenerateStream) -> AnswerStream:
    return AnswerStream(prepared, generate_stream)


def messages_preview(messages: Sequence[LlmMessage]) -> str:
    """The whole prompt as one string, for `scripts/chat_local.py --show-prompt`.

    Being able to read the exact prompt without a server or an LLM is how a bad answer
    gets diagnosed as a retrieval problem or a prompting problem rather than guessed at.
    """
    return "\n\n".join(
        f"=== {message.role.upper()} "
        f"({prompt_module.estimate_llm_tokens(message.content)} est. tokens) ===\n"
        f"{message.content}"
        for message in messages
    )


def candidates_preview(candidates: Sequence[Candidate]) -> str:
    """One line per candidate, for the same script."""
    return "\n".join(
        f"  {c.score:.3f}  {c.original_filename:24s} "
        f"{prompt_module.format_page(c.page_no, c.page_source):18s} "
        f"{(c.heading_path or '(no heading)')[:40]}"
        for c in candidates
    )
