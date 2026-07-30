"""A minimal `text/event-stream` parser.

httpx has no SSE support, and `httpx-sse` is deliberately not a dependency -- the parser
is 30 lines and having an independent reader of our own wire format is worth more than
the import. It also means the SSE framing gets a tier-1 test with no server involved.

Imports nothing from `graph_rag`: this whole directory is an HTTP client, and the
separation is enforced by an AST test.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SseEvent:
    name: str
    data: dict[str, Any]


def iter_sse(lines: Iterator[str]) -> Iterator[SseEvent]:
    """Parse SSE frames from an iterator of terminator-stripped lines.

    Takes lines rather than a response so it can be tested against a plain list.
    `httpx.Response.iter_lines()` already strips `\\n` and `\\r\\n`, so the only framing
    rule left to implement is "a blank line ends a frame".

    Multiple `data:` lines in one frame are rejoined with a newline, per the spec. Our
    server never emits more than one -- it json-encodes everything into a single line --
    but a parser that silently dropped the extras would corrupt any payload that ever did.
    """
    name = "message"
    data: list[str] = []

    for line in lines:
        if line == "":
            if data:
                yield SseEvent(name, json.loads("\n".join(data)))
            name, data = "message", []
            continue

        if line.startswith(":"):
            continue  # a comment / keepalive

        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]  # one optional leading space, per spec

        if field == "event":
            name = value
        elif field == "data":
            data.append(value)
        # `id:` and `retry:` are ignored: the server emits neither, because resuming a
        # generation partway through is not possible.

    if data:  # a final frame with no trailing blank line
        yield SseEvent(name, json.loads("\n".join(data)))
