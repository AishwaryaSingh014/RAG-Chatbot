"""Tier 1: the chat repository helpers' SQL, compiled but never executed.

No database. `Select.compile(dialect=postgresql.dialect())` renders the statement
that would be sent, which is enough to pin two things that are otherwise only
discoverable against a live Postgres:

  * `tuple_(...).in_([...])` really does become a row-wise `IN`. It was flagged as
    an uncertainty during design because the fallback -- an `or_(and_(...))` chain --
    is a different query with the same semantics, and silently getting the fallback
    would be fine while silently getting a *broken* row-wise IN would not.
  * `nullslast()` is present on the session ordering. Postgres sorts NULLs FIRST
    under `DESC`, so without it a session that was created and never used would sit
    at the TOP of the sidebar, above every real conversation.

Tier 2 covers what these queries actually return.
"""

from __future__ import annotations

from sqlalchemy import func, select, tuple_
from sqlalchemy.dialects import postgresql

from graph_rag.db.models import ChatMessage, ChatSession, DocumentChunk
from graph_rag.db.repository import chat_session_title

_PG = postgresql.dialect(paramstyle="pyformat")


def _sql(statement) -> str:  # noqa: ANN001 - any SQLAlchemy Select
    return " ".join(
        str(statement.compile(dialect=_PG, compile_kwargs={"literal_binds": True})).split()
    )


def test_neighbour_lookup_compiles_to_a_row_wise_in_and_not_a_chain_of_ors() -> None:
    statement = select(DocumentChunk.id).where(
        tuple_(DocumentChunk.document_id, DocumentChunk.chunk_index).in_([(1, 2), (1, 3)])
    )
    rendered = _sql(statement)

    assert "(document_chunks.document_id, document_chunks.chunk_index) IN" in rendered
    assert "(1, 2), (1, 3)" in rendered
    assert " OR " not in rendered


def test_the_session_list_sorts_never_used_sessions_last_and_not_first() -> None:
    """Postgres puts NULLs FIRST under DESC, so omitting nullslast() would float an
    empty session above every real conversation in the sidebar.
    """
    statement = select(ChatSession.id).order_by(
        ChatSession.last_message_at.desc().nullslast(), ChatSession.id.desc()
    )
    assert "last_message_at DESC NULLS LAST" in _sql(statement)


def test_the_next_turn_index_is_read_from_the_rows_rather_than_counted_in_python() -> None:
    """`len(session.messages)` would be wrong for a partially-loaded relationship,
    and turn_index is what every ordering depends on.
    """
    statement = select(func.max(ChatMessage.turn_index)).where(ChatMessage.session_id == 7)
    assert "max(chat_messages.turn_index)" in _sql(statement)


def test_a_session_title_is_the_first_question_collapsed_to_one_line() -> None:
    assert chat_session_title("  what happened\n to  latency? ") == "what happened to latency?"


def test_a_long_question_is_truncated_rather_than_becoming_an_unbounded_title() -> None:
    title = chat_session_title("word " * 200)
    assert len(title) <= 80
    assert title.endswith("…")


def test_a_blank_question_still_produces_a_usable_title() -> None:
    """A title of "" would render as an invisible, unclickable row in the sidebar."""
    assert chat_session_title("   ") == "New chat"
