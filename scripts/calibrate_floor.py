"""Derive CHAT_ABSTAIN_SCORE / CHAT_MIN_SCORE from your own corpus, by measurement.

    .venv/bin/python -m scripts.calibrate_floor --write-template questions.json
    # edit it: ~10 questions your documents DO answer, ~10 they do not
    .venv/bin/python -m scripts.calibrate_floor --questions questions.json

This script exists because the shipped thresholds are guesses and say so. The reason they
cannot be reasoned about:

**bge does not put unrelated pairs near zero.** With the query instruction prefix,
genuinely unrelated query/passage pairs typically score somewhere around 0.5-0.7 cosine,
and relevant ones around 0.7-0.9. So an intuitive threshold of 0.3 would never fire -- the
chatbot would answer confidently from irrelevant text -- and 0.7 would abstain on
everything. The separating value is a property of THIS corpus and THIS model, and the only
honest way to get it is to measure both distributions and look at the gap.

Read-only: it embeds queries and runs searches. It writes nothing to the database.

`scripts/` is exempt from the no-print rule: the output IS the interface.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from sqlalchemy.exc import OperationalError

from graph_rag.chat import retrieval
from graph_rag.chat.types import RetrievalQuery
from graph_rag.config import settings
from graph_rag.config.logging import configure_logging
from graph_rag.db.base import SessionLocal

_TEMPLATE = {
    "_comment": [
        "answerable: questions your indexed documents genuinely answer.",
        "off_topic:  questions they certainly do not. Make them plausible-sounding but",
        "            unrelated -- 'what is the capital of Peru' is better than 'asdf',",
        "            because gibberish scores low for the wrong reason.",
        "Aim for ~10 of each. Fewer than 5 will not separate the distributions.",
    ],
    "answerable": [
        "what were the main findings?",
        "which region had the highest revenue?",
    ],
    "off_topic": [
        "what is the capital of Peru?",
        "how do I bake sourdough bread?",
        "who won the 1998 world cup?",
    ],
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.calibrate_floor",
        description="Measure the relevance-score distributions of your corpus.",
    )
    parser.add_argument(
        "--questions", type=Path, help="JSON file with 'answerable' and 'off_topic' lists"
    )
    parser.add_argument(
        "--write-template", type=Path, help="write a starter questions file and exit"
    )
    parser.add_argument("-k", type=int, default=5, help="candidates per query (default 5)")
    parser.add_argument(
        "--document-id", type=int, default=None, help="restrict to one document"
    )
    return parser


def top_scores(db, questions: list[str], *, k: int, document_id: int | None) -> list[tuple[str, float | None]]:
    results: list[tuple[str, float | None]] = []
    for question in questions:
        candidates = retrieval.search(
            db, RetrievalQuery(primary=question), candidates=k, document_id=document_id
        )
        best = max((candidate.score for candidate in candidates), default=None)
        results.append((question, best))
        marker = "  ---" if best is None else f"{best:6.4f}"
        print(f"  {marker}  {question[:64]}")
    return results


def describe(label: str, scores: list[float]) -> None:
    if not scores:
        print(f"  {label}: no scores (is anything indexed?)")
        return
    print(
        f"  {label}: n={len(scores)} "
        f"min={min(scores):.4f} median={statistics.median(scores):.4f} "
        f"max={max(scores):.4f}"
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()

    if args.write_template:
        args.write_template.write_text(json.dumps(_TEMPLATE, indent=2), encoding="utf-8")
        print(f"wrote {args.write_template}")
        print("Edit it, then rerun with --questions", args.write_template)
        return 0

    if not args.questions:
        build_parser().print_help()
        print("\nStart with:  --write-template questions.json", file=sys.stderr)
        return 1

    payload = json.loads(args.questions.read_text(encoding="utf-8"))
    answerable = [q for q in payload.get("answerable", []) if isinstance(q, str)]
    off_topic = [q for q in payload.get("off_topic", []) if isinstance(q, str)]

    if not answerable or not off_topic:
        print("error: both 'answerable' and 'off_topic' must be non-empty", file=sys.stderr)
        return 1

    db = SessionLocal()
    try:
        print(f"\nANSWERABLE ({len(answerable)} questions)")
        answerable_scores = [s for _, s in top_scores(db, answerable, k=args.k, document_id=args.document_id) if s is not None]
        print(f"\nOFF TOPIC ({len(off_topic)} questions)")
        off_topic_scores = [s for _, s in top_scores(db, off_topic, k=args.k, document_id=args.document_id) if s is not None]
    except OperationalError as exc:
        print(f"\ncannot reach the database: {str(exc).splitlines()[0]}", file=sys.stderr)
        print(f"  DATABASE_URL = {settings.DATABASE_URL}", file=sys.stderr)
        print("\n  sudo ./scripts/setup_db.sh", file=sys.stderr)
        print("  .venv/bin/python -m alembic upgrade head", file=sys.stderr)
        return 3
    finally:
        db.close()

    print("\ndistributions")
    describe("answerable", answerable_scores)
    describe("off-topic ", off_topic_scores)

    if not answerable_scores or not off_topic_scores:
        print("\nNot enough data to recommend a threshold.", file=sys.stderr)
        return 1

    highest_off_topic = max(off_topic_scores)
    lowest_answerable = min(answerable_scores)

    print("\nthe gap")
    print(f"  highest off-topic score : {highest_off_topic:.4f}")
    print(f"  lowest answerable score : {lowest_answerable:.4f}")

    if lowest_answerable <= highest_off_topic:
        overlap = highest_off_topic - lowest_answerable
        print(f"\n  THE DISTRIBUTIONS OVERLAP by {overlap:.4f}.")
        print("  No threshold separates them cleanly. Options, in order:")
        print("    1. Check the overlapping questions -- an 'off_topic' one may actually be")
        print("       answerable by your corpus, which is a labelling error not a model one.")
        print("    2. Prefer false answers over false abstentions: set the threshold just")
        print("       below the lowest answerable score and accept some off-topic answers.")
        print("    3. Prefer abstaining: set it just above the highest off-topic score and")
        print("       accept that some answerable questions will be refused.")
        recommended = lowest_answerable - 0.02
    else:
        recommended = (highest_off_topic + lowest_answerable) / 2
        print(f"\n  clean separation. Midpoint: {recommended:.4f}")

    print("\nPaste into .env:")
    print(f"  CHAT_ABSTAIN_SCORE={recommended:.2f}")
    print(f"  CHAT_MIN_SCORE={max(0.0, recommended - 0.10):.2f}")
    print(
        f"\ncurrently: CHAT_ABSTAIN_SCORE={settings.CHAT_ABSTAIN_SCORE} "
        f"CHAT_MIN_SCORE={settings.CHAT_MIN_SCORE}"
    )
    print(
        "\nAfter a week of real use, this query answers the same question from production"
        "\ndata rather than from a sample:"
        "\n  SELECT abstained, count(*), min(top_score), avg(top_score), max(top_score)"
        "\n    FROM chat_messages WHERE role = 'assistant' GROUP BY abstained;"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
