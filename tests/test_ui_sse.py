"""Tier 1: the SSE parser and the UI's separation from the package. No server, no API.

`ui/sse.py` is a hand-written parser rather than `httpx-sse`, and this file is the payoff:
the wire format we emit has an independent reader with its own tests. The framing case
that matters is a token containing a newline -- our server json-encodes every payload
precisely so that cannot corrupt the stream, and this asserts the reader agrees.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ui.sse import iter_sse

UI = Path(__file__).resolve().parents[1] / "ui"


def frames(text: str) -> list[tuple[str, dict]]:
    """Parse a raw event-stream body the way httpx's `iter_lines()` would hand it over."""
    return [(event.name, event.data) for event in iter_sse(iter(text.split("\n")))]


# --- parsing ----------------------------------------------------------------


def test_a_named_event_with_a_json_payload_is_parsed() -> None:
    body = 'event: token\ndata: {"text": "hello"}\n\n'
    assert frames(body) == [("token", {"text": "hello"})]


def test_several_events_are_yielded_in_order() -> None:
    body = (
        'event: meta\ndata: {"session_id": 7}\n\n'
        'event: token\ndata: {"text": "a"}\n\n'
        'event: token\ndata: {"text": "b"}\n\n'
        'event: done\ndata: {"message_id": 12}\n\n'
    )
    assert [name for name, _ in frames(body)] == ["meta", "token", "token", "done"]


def test_a_token_containing_a_newline_survives_the_round_trip() -> None:
    """The framing rule that matters: `data:` may not contain a bare newline, so the
    server json-encodes every payload. A parser that split on newlines naively would
    corrupt this and every event after it.
    """
    payload = {"text": "line one\nline two\n\nline four"}
    body = f"event: token\ndata: {json.dumps(payload)}\n\n"
    assert frames(body) == [("token", payload)]


def test_an_event_without_a_name_defaults_to_message() -> None:
    assert frames('data: {"x": 1}\n\n') == [("message", {"x": 1})]


def test_a_comment_line_is_ignored() -> None:
    body = ': keepalive\nevent: token\ndata: {"text": "a"}\n\n'
    assert frames(body) == [("token", {"text": "a"})]


def test_one_optional_space_after_the_colon_is_stripped_but_no_more() -> None:
    """Per the spec exactly one leading space is part of the framing; a second belongs to
    the data. Getting this wrong would corrupt any payload starting with a space.
    """
    assert frames('data: {"text": " padded"}\n\n') == [("message", {"text": " padded"})]


def test_the_event_name_does_not_leak_into_the_next_frame() -> None:
    """State has to reset on the blank line, or an unnamed frame would inherit the
    previous frame's name and be routed to the wrong handler.
    """
    body = 'event: token\ndata: {"text": "a"}\n\ndata: {"text": "b"}\n\n'
    assert frames(body) == [("token", {"text": "a"}), ("message", {"text": "b"})]


def test_a_final_frame_with_no_trailing_blank_line_is_still_yielded() -> None:
    """A stream cut off at the last frame would otherwise silently lose the `done` event,
    which carries the message id."""
    assert frames('event: done\ndata: {"message_id": 3}') == [("done", {"message_id": 3})]


def test_an_empty_stream_yields_nothing() -> None:
    assert frames("") == []


def test_multiple_data_lines_in_one_frame_are_rejoined_with_a_newline() -> None:
    """Our server never emits more than one -- it json-encodes into a single line -- but a
    parser that dropped the extras would corrupt any payload that ever did.
    """
    body = 'event: token\ndata: {"text":\ndata:  "split"}\n\n'
    assert frames(body) == [("token", {"text": "split"})]


def test_id_and_retry_fields_are_ignored_without_breaking_the_frame() -> None:
    body = 'id: 4\nretry: 3000\nevent: token\ndata: {"text": "a"}\n\n'
    assert frames(body) == [("token", {"text": "a"})]


# --- the separation between the UI and the package ---------------------------


def _ui_modules() -> list[Path]:
    return sorted(p for p in UI.rglob("*.py") if "__pycache__" not in p.parts)


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("path", _ui_modules(), ids=lambda p: p.name)
def test_the_ui_never_imports_the_graph_rag_package(path: Path) -> None:
    """The decision this directory rests on, so it gets a test rather than a comment.

    Importing graph_rag here would make Streamlit a SECOND in-process worker: the job
    queue is a module-global `queue.Queue`, so `enqueue_job` would push onto a queue no
    worker ever drains -- silently, with a cheerful log line. It would also load a second
    440 MB copy of the embedding model, and hold Sessions in a rerun that owns no
    transaction.
    """
    offenders = [name for name in _imports(path) if name.split(".")[0] == "graph_rag"]
    assert not offenders, f"ui/{path.name} must not import: {offenders}"


def _code_strings(path: Path) -> list[str]:
    """String literals that are documentation, excluded.

    "Documentation" means any string used as a *statement*, which covers both real
    docstrings and the attribute-docstring convention this codebase uses throughout
    (`schemas/search.py` documents every field that way). A string that is a statement
    is never data, so excluding all of them is exact rather than approximate.

    The distinction matters, and the first two versions of this function got it wrong in
    the same way `test_codebase_invariants.py` documents: a docstring explaining why
    something must not be referenced would otherwise fail the very rule it documents.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    documentation = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in documentation
    ]


def test_the_ui_never_reads_the_database_url() -> None:
    """It is an HTTP client. It has no business knowing where Postgres is, and naming
    DATABASE_URL in code would be the first step towards connecting to it.

    Checked against code strings rather than the file text, so the docstrings that
    explain this rule are not themselves violations of it.
    """
    for path in _ui_modules():
        offenders = [s for s in _code_strings(path) if "DATABASE_URL" in s]
        assert not offenders, f"ui/{path.name} names DATABASE_URL in code: {offenders}"


def test_the_ui_reads_its_own_api_url_environment_variable() -> None:
    """The positive half: it is configured by where the API is, and nothing else."""
    strings = _code_strings(UI / "api_client.py")
    assert "GRAPH_RAG_API_URL" in strings


def test_only_the_app_module_imports_streamlit() -> None:
    """`sse.py` and `api_client.py` stay importable without streamlit installed, which is
    what lets this test file run in the default environment.
    """
    for path in _ui_modules():
        if path.name == "app.py":
            continue
        assert "streamlit" not in _imports(path), (
            f"ui/{path.name} imports streamlit; only app.py may"
        )
