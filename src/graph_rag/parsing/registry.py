"""The `Parser` protocol and the handler registry.

This module is the structural replacement for the POC's `extract_content()`: one
~280-line function that was a flat `if/elif ext in [...]` ladder mixing routing,
temp-file management, Docling calls, error handling and status assignment. Adding a
format there meant editing three places with nothing checking they agreed.

Here, dispatch is a dict lookup in exactly one function (`orchestrator.dispatch`),
a handler declares which formats it claims, and `validate()` turns a forgotten
claim into a startup failure with a precise message.

`priority` exists for deliberate overrides -- shipping an alternative PDF handler
behind a flag, say -- and a tie at the same priority is an error rather than a
silent coin-flip on import order.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from graph_rag.parsing.formats import FORMATS, FormatKind, FormatSpec


class ConfigurationError(RuntimeError):
    """A registry/table inconsistency. Always raised at import or startup."""


class NoParserForFormat(LookupError):
    """No handler claims this format. Distinct from "we cannot identify the bytes"."""

    def __init__(self, kind: FormatKind) -> None:
        self.kind = kind
        super().__init__(f"no parser claims format {kind.value!r}")


@runtime_checkable
class Parser(Protocol):
    """What a format handler must provide.

    `parse` returns a `ParsedDocument` or raises `ParseSkipped`/`ParseFailed`. It
    never returns a status string and never touches the database -- that is what
    keeps `JobStatus` the single status vocabulary.
    """

    name: str
    """snake_case, recorded on the parse for traceability."""

    version: int
    """Bump when output changes materially, so a reparse can be identified."""

    claims: frozenset[FormatKind]
    """Which formats this handler handles."""

    priority: int
    """Higher wins. Only needed for a deliberate override."""

    def parse(self, request: object, ctx: object) -> object: ...


class ParserRegistry:
    """Maps `FormatKind` to the handler that claims it."""

    def __init__(self) -> None:
        self._by_kind: dict[FormatKind, list[Parser]] = {}

    def register(self, parser: Parser) -> Parser:
        for kind in parser.claims:
            bucket = self._by_kind.setdefault(kind, [])
            clash = next((p for p in bucket if p.priority == parser.priority), None)
            if clash is not None:
                raise ConfigurationError(
                    f"{kind.value}: {parser.name!r} and {clash.name!r} both claim it at "
                    f"priority {parser.priority}. Give one a higher priority to make "
                    "the override explicit."
                )
            bucket.append(parser)
            bucket.sort(key=lambda p: -p.priority)
        return parser

    def resolve(self, kind: FormatKind) -> Parser:
        bucket = self._by_kind.get(kind)
        if not bucket:
            raise NoParserForFormat(kind)
        return bucket[0]

    def claimed_kinds(self) -> frozenset[FormatKind]:
        return frozenset(self._by_kind)

    def parsers(self) -> tuple[Parser, ...]:
        seen: dict[str, Parser] = {}
        for bucket in self._by_kind.values():
            for parser in bucket:
                seen[parser.name] = parser
        return tuple(seen.values())

    def validate(self, specs: Sequence[FormatSpec] = FORMATS, *, phase: int = 1) -> None:
        """Assert every format at or below `phase` has a handler.

        Called from the FastAPI lifespan. This is what makes "add a FormatSpec, forget
        the handler" a boot failure naming the format, rather than a 500 the first
        time a user uploads one.

        `phase` lets phase-1 startup ignore the phase-2 formats (archives, email,
        legacy office) that are declared in the table but not yet implemented.
        """
        missing = [
            spec.kind.value
            for spec in specs
            if spec.phase <= phase and spec.kind not in self._by_kind
        ]
        if missing:
            raise ConfigurationError(
                f"formats declared in FORMATS with no registered parser: {missing}. "
                "Either add the kind to a handler's `claims`, or raise its "
                "FormatSpec.phase so it is not expected yet."
            )

        # The mirror-image mistake: a handler claiming something the table does not
        # declare, which means detection can never produce it.
        known = {spec.kind for spec in specs}
        orphans = sorted(k.value for k in self._by_kind if k not in known)
        if orphans:
            raise ConfigurationError(
                f"parsers claim formats absent from FORMATS: {orphans}"
            )

    def reset(self) -> None:
        """Drop all registrations. For tests only."""
        self._by_kind.clear()


REGISTRY = ParserRegistry()


def register(cls: type) -> type:
    """Class decorator: instantiate and register.

    Registration happens at import, so `handlers/__init__.py::load_handlers()`
    importing every handler module is what populates the registry.
    """
    REGISTRY.register(cls())  # type: ignore[arg-type]
    return cls
