"""Shared shapes for the chat package: dataclasses, Protocols, exceptions.

Imports nothing of ours except `db.enums`, and nothing of anyone else's except the
standard library. That is deliberate and load-bearing: `ranking.py`, `prompt.py` and
`citations.py` all depend on this module, and they are tier-1 testable precisely
because nothing here drags in httpx, a `Session` or fastapi.

Everything is a frozen dataclass rather than an ORM instance. A `DocumentChunk`
carries a live `Session` with it -- touching `.document` after the request session
closes raises `DetachedInstanceError`, and the SSE generator runs *after* the route
handler returns. Converting to plain data at the retrieval boundary is what makes
streaming safe.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from graph_rag.db.enums import ChatRole, PageSource

# --- retrieval --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One chunk that came back from the vector search, as plain data.

    `distance` is pgvector's raw `<=>` cosine distance (0.0 identical, 2.0 opposite);
    `score` is `1 - distance`, which is meaningful because the vectors are
    L2-normalised. Both are kept rather than one derived on demand, because the
    ranking functions read `score` and the log lines report `distance`, and deriving
    in two places is how they drift.
    """

    chunk_id: int
    document_id: int
    chunk_index: int
    content: str
    content_type: str
    heading_path: str | None
    page_no: int | None
    page_source: PageSource
    token_count: int
    original_filename: str
    doc_format: str
    distance: float
    score: float

    @property
    def sort_key(self) -> tuple[float, int]:
        """Descending score, ascending chunk_id.

        The tie-break is not cosmetic: two chunks with identical scores must select
        in a fixed order or the same question returns different citations on
        different runs, which makes every answer unreproducible.
        """
        return (-self.score, self.chunk_id)


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    """What actually got embedded, and why it differs from what was typed."""

    primary: str
    """The text embedded for the main search. Condensed when the gate fired."""
    also_search: str | None = None
    """The raw question, searched alongside `primary` and fused. None when there is
    nothing to fuse (no history, or the gate did not fire)."""
    condensed: bool = False
    gate_reason: str | None = None
    """Why the follow-up gate fired, logged so the heuristic is auditable rather
    than mysterious when it gets a question wrong."""


@dataclass(frozen=True, slots=True)
class Neighbour:
    """An adjacent chunk merged into a source block to restore cut-off context.

    Carries its own `chunk_id` so `Source.expanded_chunk_ids` can record exactly which
    text the model saw. Without that the response would claim the answer came from one
    chunk while the prompt actually contained three.
    """

    chunk_id: int
    chunk_index: int
    content: str


@dataclass(frozen=True, slots=True)
class Source:
    """A candidate that made it into the prompt, with the number it was shown as."""

    marker: int
    """1-based. `[1]` is the highest-scoring source."""
    candidate: Candidate
    expanded_chunk_ids: tuple[int, ...] = ()
    """Neighbouring chunks merged into this block. They share the marker, because
    they are the same source region -- but they are recorded so the response stays
    honest about which text the model actually saw versus which chunk was retrieved."""
    truncated: bool = False
    """The block did not fit and was cut. Only ever true for the top source, as a
    last resort -- see `prompt.fit_sources`."""

    def as_snapshot(self, *, cited: bool) -> dict[str, Any]:
        """The JSONB row stored on `chat_messages.sources`.

        Denormalised on purpose: `chunk_id` is not a foreign key because reindexing
        a document deletes and recreates its chunk rows, so the filename, heading and
        page are copied here to keep a past answer readable afterwards.
        """
        return {
            "marker": self.marker,
            "cited": cited,
            "chunk_id": self.candidate.chunk_id,
            "document_id": self.candidate.document_id,
            "original_filename": self.candidate.original_filename,
            "heading_path": self.candidate.heading_path,
            "page_no": self.candidate.page_no,
            "page_source": self.candidate.page_source.value,
            "score": round(self.candidate.score, 6),
            "expanded_chunk_ids": list(self.expanded_chunk_ids),
            "truncated": self.truncated,
        }


@dataclass(frozen=True, slots=True)
class Citation:
    """A source the model actually referred to."""

    marker: int
    chunk_id: int
    document_id: int
    original_filename: str
    heading_path: str | None
    page_no: int | None
    page_source: PageSource
    score: float


# --- conversation -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Turn:
    """One past message, as plain data. Detached from any Session."""

    role: ChatRole
    content: str


# --- generation -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LlmMessage:
    """One entry in Ollama's `messages` array."""

    role: str
    """"system" | "user" | "assistant". A plain str, not ChatRole, because ChatRole
    deliberately has no SYSTEM member -- the wire protocol needs one and the database
    must not have one."""
    content: str

    def as_wire(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True, slots=True)
class CompletionStats:
    """What Ollama reports about a finished generation.

    `prompt_tokens` is the important one: it is `prompt_eval_count`, the true token
    count of the prompt as the model's own tokenizer saw it, and therefore the audit
    for `prompt.estimate_llm_tokens` -- whose only available tokenizer is bge's,
    which no Ollama model uses.
    """

    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    done_reason: str | None = None
    """"stop" | "length" | our own "client_timeout" / "client_disconnected"."""
    total_duration_ms: int | None = None
    load_duration_ms: int | None = None
    """Non-trivial means a model load was paid for, i.e. keep_alive had expired."""


@dataclass(frozen=True, slots=True)
class Completion:
    content: str
    stats: CompletionStats


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """One frame of a streamed generation."""

    text: str = ""
    done: bool = False
    stats: CompletionStats | None = None
    """Present if and only if `done`."""


class Generate(Protocol):
    """The generation seam. `ollama_client.complete` satisfies it; so does a stub.

    Injected rather than imported at the call site, which is what lets the API tests
    run with no Ollama and lets a test assert the model was *never called* on the
    abstention path.
    """

    def __call__(self, messages: Sequence[LlmMessage], **options: Any) -> Completion: ...


class GenerateStream(Protocol):
    def __call__(
        self, messages: Sequence[LlmMessage], **options: Any
    ) -> Iterator[StreamChunk]: ...


# --- errors -----------------------------------------------------------------


class LlmError(Exception):
    """Base for generation failures. `api/errors.py` maps each to a status code."""

    hint: str | None = None
    """An actionable next step for a human, when one exists."""


class LlmUnavailable(LlmError):
    """No server answered. Not installed, or not running.

    This is the DEFAULT state on a fresh checkout, so the message a user sees here
    matters more than any other error string in the project. -> 503.
    """


class LlmModelMissing(LlmError):
    """The server is up but the model tag has not been pulled. -> 503."""

    def __init__(self, message: str, *, model: str, available: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.model = model
        self.available = list(available)
        self.hint = f"ollama pull {model}"


class LlmTimeout(LlmError):
    """Generation exceeded its budget. -> 504, because we are a gateway to a model
    server and hiding that the failure was *time* makes it undiagnosable."""


class LlmFailed(LlmError):
    """Any other upstream error or malformed response. -> 502."""


# --- assembled results ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Prepared:
    """Everything except the generation call.

    This split is what lets tier 2 cover the interesting half of the pipeline --
    retrieval, ranking, budgeting and message assembly -- against a real database
    with no LLM anywhere.
    """

    question: str
    query: RetrievalQuery
    messages: list[LlmMessage]
    sources: list[Source]
    history: list[Turn]
    top_score: float | None
    abstained: bool
    abstain_reason: str | None = None
    estimated_prompt_tokens: int = 0
    sources_dropped_for_budget: int = 0
    candidates_considered: int = 0
    deduplicated_chunk_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class Answer:
    """A finished turn, ready to persist and to serialise."""

    text: str
    sources: list[Source]
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    """Markers the model emitted that were never offered. Reported, never rewritten
    out of `text` -- mutating model output is its own bug class."""
    abstained: bool = False
    abstain_reason: str | None = None
    stats: CompletionStats | None = None
    duration_ms: int = 0
    truncated: bool = False
    """Generation stopped early: the token cap, a client timeout, or a disconnect."""
