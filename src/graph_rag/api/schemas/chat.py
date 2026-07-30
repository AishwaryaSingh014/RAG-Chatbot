"""Request/response models for POST /api/chat and the session routes."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from graph_rag.config import settings
from graph_rag.db.enums import ChatRole, PageSource


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: int | None = None
    """Omit to start a new session; the new id comes back in the response."""
    document_id: int | None = None
    """Restrict retrieval to one document. Note the HNSW caveat documented on
    `db.vectors.search_chunks`: pgvector filters after the index scan."""
    context_chunks: int | None = Field(default=None, ge=1, le=settings.SEARCH_MAX_K)
    """Overrides CHAT_CONTEXT_CHUNKS for one turn. A large value is trimmed by the token
    budget rather than honoured blindly, and the trim is reported in
    `sources_dropped_for_budget`."""


class SourceOut(BaseModel):
    """A source that went into the prompt, whether or not the model cited it."""

    marker: int
    """The [n] the model was shown. 1 is the highest-scoring source."""
    cited: bool
    """Did the model actually refer to it. False means "offered but unused"."""
    chunk_id: int
    document_id: int
    original_filename: str
    heading_path: str | None
    page_no: int | None
    page_source: PageSource
    """Render the page only for `provenance`. `inferred` is a carried guess and
    `unknown` means no page information exists -- that distinction is the whole reason
    the column exists."""
    score: float
    """1 - cosine distance. Meaningful because the vectors are L2-normalised."""
    expanded_chunk_ids: list[int] = Field(default_factory=list)
    """Neighbouring chunks merged into this block. They share the marker because they
    are the same source region; listed so the response is honest about which text the
    model saw versus which chunk was retrieved."""
    truncated: bool = False


class CitationOut(BaseModel):
    marker: int
    chunk_id: int
    document_id: int
    original_filename: str
    heading_path: str | None
    page_no: int | None
    page_source: PageSource
    score: float


class UsageOut(BaseModel):
    model: str | None = None
    prompt_tokens: int | None = None
    """`prompt_eval_count` as reported by Ollama -- the audit for the estimate below."""
    completion_tokens: int | None = None
    estimated_prompt_tokens: int | None = None
    num_ctx: int | None = None
    duration_ms: int | None = None


class ChatResponse(BaseModel):
    session_id: int
    message_id: int
    question: str
    answer: str
    """Exactly as the model produced it. Citation markers are never rewritten."""

    citations: list[CitationOut] = Field(default_factory=list)
    """The sources the model referred to, in order of first appearance."""
    sources: list[SourceOut] = Field(default_factory=list)
    """Everything that went into the prompt, in rank order. Present even when the model
    cited nothing, so a UI can still show what was looked at."""
    invalid_citations: list[int] = Field(default_factory=list)
    """Markers the model emitted that were never offered. Render `[n]` as a link only
    when `n` appears in `citations`."""

    abstained: bool = False
    """True when retrieval scored below CHAT_ABSTAIN_SCORE and the model was never
    called at all."""
    abstain_reason: str | None = None
    truncated: bool = False
    """Generation stopped early: the token cap, the wall-clock budget, or a disconnect."""

    retrieval_query: str
    """What was actually embedded. Differs from `question` when the follow-up heuristic
    condensed it, which is what makes a surprising retrieval explainable."""
    top_score: float | None = None
    sources_dropped_for_budget: int = 0
    usage: UsageOut = Field(default_factory=UsageOut)


class ChatMessageOut(BaseModel):
    id: int
    turn_index: int
    role: ChatRole
    content: str
    sources: list[SourceOut] = Field(default_factory=list)
    abstained: bool = False
    model: str | None = None
    retrieval_query: str | None = None
    top_score: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    duration_ms: int | None = None
    created_at: datetime


class ChatSessionOut(BaseModel):
    id: int
    title: str | None
    document_id: int | None
    message_count: int = 0
    last_message_at: datetime | None
    created_at: datetime


class ChatSessionDetail(ChatSessionOut):
    messages: list[ChatMessageOut] = Field(default_factory=list)


class ChatSessionPage(BaseModel):
    total: int
    limit: int
    offset: int
    sessions: list[ChatSessionOut] = Field(default_factory=list)
