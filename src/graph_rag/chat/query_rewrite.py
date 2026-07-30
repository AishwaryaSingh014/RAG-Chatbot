"""Turning a follow-up question into something worth embedding. No LLM involved.

The problem: "and the south region?" embeds to almost nothing useful. The words that
say what the question is *about* are in the previous turn, so a dense search on the
question alone retrieves noise.

The usual fix is an LLM rewrite pass -- "given this history, rewrite the question as a
standalone one". That is deliberately NOT what happens here, and the argument is worth
stating because the cheap alternative looks like a shortcut and is not:

**Rewriting here only affects retrieval RECALL.** The generation prompt carries the last
few turns verbatim, so the model resolves "and the south region?" itself when it writes
the answer. All this step has to do is get the missing topic words into the bag of
semantics that bge embeds. Concatenating the previous user turn does exactly that, at
zero LLM cost, and it cannot *lose* information -- it can only dilute.

And dilution is what the fusion step removes. When the gate fires we search BOTH the raw
question and the condensed one and fuse the rankings, so a short but self-contained
question ("what is the refund window?" -- five words, gate fires) cannot be dragged
off-topic by an unrelated previous turn.

The cost of the alternative: an LLM rewrite on a CPU model adds 2-8 seconds to EVERY
turn, including the first, where rewriting is pointless. What the heuristic genuinely
cannot handle is *correction* -- "no, I meant the 2023 figures" condenses into a query
mentioning both years. That is the honest limit, and the fix if it ever matters is a
rewrite mode, not a bigger heuristic.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from graph_rag.chat.types import RetrievalQuery, Turn
from graph_rag.config import settings
from graph_rag.db.enums import ChatRole
from graph_rag.indexing.embeddings import CONTENT_TOKEN_BUDGET, count_content_tokens

_DISCOURSE_OPENERS: Final[tuple[str, ...]] = (
    "and",
    "but",
    "also",
    "then",
    "so",
    "ok",
    "okay",
    "what about",
    "how about",
    "why",
    "and what",
    "what else",
)
"""Openers that signal the question continues a previous one rather than starting fresh.
"why" is included on purpose: "why?" on its own is meaningless without the prior turn."""

_WORD = re.compile(r"[a-z']+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def looks_like_a_followup(
    question: str, history: Sequence[Turn]
) -> tuple[bool, str | None]:
    """Does this question need the previous turn to make sense? Returns `(needs, reason)`.

    Deliberately biased toward firing. The asymmetry is the whole design: a FALSE
    POSITIVE costs a slightly diluted embedding, which fusion then repairs; a FALSE
    NEGATIVE costs a retrieval that cannot possibly find the right chunks, and the user
    sees an abstention or a wrong answer with no clue why.

    `reason` is returned rather than just a boolean so the gate is auditable -- it goes
    into the `chat_query_condensed` log line, which is how a mis-fire gets diagnosed
    instead of guessed at.
    """
    if not any(turn.role is ChatRole.USER for turn in history):
        return False, None

    stripped = question.strip()
    if not stripped:
        return False, None

    words = _words(stripped)
    lowered = stripped.casefold()

    if len(words) <= settings.CHAT_FOLLOWUP_MAX_WORDS:
        return True, "short_question"

    for opener in _DISCOURSE_OPENERS:
        if lowered.startswith(opener + " ") or lowered == opener:
            return True, f"discourse_opener:{opener}"

    markers = {marker.casefold() for marker in settings.CHAT_ANAPHORA_MARKERS}
    hit = next((word for word in words if word in markers), None)
    if hit is not None:
        return True, f"anaphor:{hit}"

    return False, None


def condense(question: str, history: Sequence[Turn]) -> str:
    """`previous user turn + current question`, truncated to the embedding window.

    The previous USER turn, not the previous assistant answer. An answer is long,
    already contains the retrieved text, and would swamp the question's own semantics;
    the earlier question is the compact statement of the topic.

    Truncated to `CONTENT_TOKEN_BUDGET` because anything beyond bge's window is silently
    dropped by the encoder anyway, and the current question is the part that must
    survive -- so the older text is what gets cut.
    """
    previous = next(
        (turn.content for turn in reversed(history) if turn.role is ChatRole.USER), None
    )
    if not previous:
        return question.strip()

    current = question.strip()
    budget = CONTENT_TOKEN_BUDGET - count_content_tokens(current)
    if budget <= 0:
        return current

    context = " ".join(previous.split())
    while context and count_content_tokens(context) > budget:
        # Drop leading words: the end of the previous turn is nearer in meaning to the
        # follow-up than its beginning.
        context = context.split(" ", 1)[1] if " " in context else ""

    return f"{context} {current}".strip() if context else current


def build_retrieval_query(
    question: str,
    history: Sequence[Turn] = (),
    *,
    mode: str | None = None,
) -> RetrievalQuery:
    """What to embed, and what else to embed alongside it.

    `also_search` carries the raw question whenever condensing happened, so the caller
    can fuse two result sets. That is what makes the cheap heuristic safe rather than
    merely cheap.
    """
    resolved = settings.CHAT_REWRITE_MODE if mode is None else mode
    stripped = question.strip()

    if resolved == "off":
        return RetrievalQuery(primary=stripped)

    needs_context, reason = looks_like_a_followup(stripped, history)
    if not needs_context:
        return RetrievalQuery(primary=stripped)

    condensed = condense(stripped, history)
    if condensed == stripped:
        # Nothing was added -- no previous user turn to draw on -- so there is nothing
        # to fuse either.
        return RetrievalQuery(primary=stripped, gate_reason=reason)

    return RetrievalQuery(
        primary=condensed,
        also_search=stripped if settings.CHAT_FUSE_RAW_QUERY else None,
        condensed=True,
        gate_reason=reason,
    )
