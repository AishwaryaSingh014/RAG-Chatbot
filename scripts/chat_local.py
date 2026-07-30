"""Ask a question with no server and no HTTP. Optionally with no LLM either.

    .venv/bin/python -m scripts.chat_local "what happened to ingestion latency?"
    .venv/bin/python -m scripts.chat_local "..." --show-prompt
    .venv/bin/python -m scripts.chat_local "..." --no-generate    # works with no Ollama

`--no-generate` is the useful one, and it is why this script exists. It runs the entire
pipeline -- condense, embed, search, floor, dedup, MMR, neighbour expansion, budget, prompt
assembly -- and prints the result WITHOUT calling the model. That turns "the answer was
wrong" into a specific diagnosis: either the wrong chunks were retrieved, or the right
chunks were retrieved and the model misread them. Guessing between those two is how RAG
systems get debugged badly.

`scripts/` is exempt from the no-print rule: here the output IS the interface.
"""

from __future__ import annotations

import argparse
import sys

from sqlalchemy.exc import OperationalError

from graph_rag.chat import ollama_client, ranking, service
from graph_rag.chat.types import LlmError
from graph_rag.config import settings
from graph_rag.config.logging import configure_logging
from graph_rag.db.base import SessionLocal


def report_database_error(exc: Exception) -> int:
    """A one-line diagnosis instead of a SQLAlchemy traceback.

    This script exists to make things explainable, so burying "run setup_db.sh" under
    thirty lines of stack would be self-defeating.
    """
    first = str(exc).splitlines()[0]
    print(f"\ncannot reach the database: {first}", file=sys.stderr)
    print(f"  DATABASE_URL = {settings.DATABASE_URL}", file=sys.stderr)
    print("\n  sudo ./scripts/setup_db.sh", file=sys.stderr)
    print("  .venv/bin/python -m alembic upgrade head", file=sys.stderr)
    return 3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.chat_local",
        description="Ask the indexed corpus a question, without the API server.",
    )
    parser.add_argument("question", help="the question to ask")
    parser.add_argument(
        "--document-id", type=int, default=None, help="restrict to one document"
    )
    parser.add_argument(
        "-k",
        "--context-chunks",
        type=int,
        default=None,
        help=f"context chunks (default CHAT_CONTEXT_CHUNKS={settings.CHAT_CONTEXT_CHUNKS})",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="print the full prompt exactly as the model would receive it",
    )
    parser.add_argument(
        "--no-generate",
        action="store_true",
        help="stop before calling the model (needs no Ollama at all)",
    )
    parser.add_argument(
        "--stream", action="store_true", help="print tokens as they are generated"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()

    db = SessionLocal()
    try:
        prepared = service.prepare(
            db,
            args.question,
            document_id=args.document_id,
            context_chunks=args.context_chunks,
        )
    except OperationalError as exc:
        return report_database_error(exc)
    finally:
        db.close()

    print(f"\nquestion : {args.question}")
    if prepared.query.condensed:
        print(f"embedded : {prepared.query.primary}")
        print(f"           (gate: {prepared.query.gate_reason})")
    print(
        f"retrieval: {prepared.candidates_considered} candidates, "
        f"{len(prepared.sources)} selected, "
        f"{len(prepared.deduplicated_chunk_ids)} deduplicated"
    )
    if prepared.top_score is not None:
        print(
            f"top score: {prepared.top_score:.4f} "
            f"(abstain below {settings.CHAT_ABSTAIN_SCORE})"
        )

    if prepared.abstained:
        print(f"\nABSTAINED: {prepared.abstain_reason}")
        print("The model was not called. Either the corpus does not cover this, or")
        print("CHAT_ABSTAIN_SCORE is too strict -- run `python -m scripts.calibrate_floor`.")
        return 0

    print(f"\nsources ({len(prepared.sources)}):")
    print(
        service.candidates_preview([source.candidate for source in prepared.sources])
        or "  (none)"
    )
    print(
        f"\ndistinct documents: "
        f"{ranking.distinct_documents(s.candidate for s in prepared.sources)}"
    )
    print(
        f"estimated prompt : {prepared.estimated_prompt_tokens} tokens "
        f"of {settings.CHAT_NUM_CTX} (num_ctx)"
    )
    if prepared.sources_dropped_for_budget:
        print(f"dropped for budget: {prepared.sources_dropped_for_budget}")

    if args.show_prompt:
        print("\n" + "=" * 78)
        print(service.messages_preview(prepared.messages))
        print("=" * 78)

    if args.no_generate:
        print("\n--no-generate: stopping before the model call.")
        return 0

    print("\nanswer:")
    try:
        if args.stream:
            stream = service.stream_answer(prepared, ollama_client.stream)
            for delta in stream:
                sys.stdout.write(delta)
                sys.stdout.flush()
            print()
            answer = stream.close()
        else:
            answer = service.answer(prepared, ollama_client.complete)
            print(answer.text)
    except LlmError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        hint = getattr(exc, "hint", None)
        if hint:
            print(f"       {hint}", file=sys.stderr)
        print("\nRetrieval worked -- rerun with --no-generate to inspect it.", file=sys.stderr)
        return 2

    if answer.citations:
        print("\ncitations:")
        for citation in answer.citations:
            page = "" if citation.page_no is None else f" p.{citation.page_no}"
            print(
                f"  [{citation.marker}] {citation.original_filename}{page} "
                f"— {citation.heading_path or '(no heading)'}"
            )
    else:
        print("\n(the model cited nothing -- see chat_answer_uncited in the log)")

    if answer.invalid_citations:
        print(f"\nINVALID citations: {answer.invalid_citations} (never offered)")

    if answer.stats is not None:
        print(
            f"\nmodel {answer.stats.model} · "
            f"prompt {answer.stats.prompt_tokens} (est. {prepared.estimated_prompt_tokens}) · "
            f"generated {answer.stats.completion_tokens} · {answer.duration_ms / 1000:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
