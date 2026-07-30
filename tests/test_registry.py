"""Tier 1: the parser registry. No database, no model, no network.

What these assert is that the registry makes coverage *enforced* rather than
remembered. The POC's dispatch was a 280-line if/elif ladder plus a separate
extension allowlist plus a separate content-type map, with nothing checking the
three agreed -- so a format could be accepted at upload and then fall through the
ladder to a generic error.
"""

from __future__ import annotations

import pytest

from graph_rag.parsing.formats import FORMATS, FormatKind, FormatSpec
from graph_rag.parsing.registry import (
    ConfigurationError,
    NoParserForFormat,
    ParserRegistry,
)


class _FakeParser:
    """Minimal object satisfying the Parser protocol."""

    def __init__(
        self,
        name: str,
        claims: set[FormatKind],
        priority: int = 0,
        version: int = 1,
    ) -> None:
        self.name = name
        self.claims = frozenset(claims)
        self.priority = priority
        self.version = version

    def parse(self, request: object, ctx: object) -> object:  # pragma: no cover
        raise NotImplementedError


@pytest.fixture()
def registry() -> ParserRegistry:
    return ParserRegistry()


def test_resolve_returns_the_registered_parser(registry: ParserRegistry) -> None:
    parser = _FakeParser("pdf_handler", {FormatKind.PDF})
    registry.register(parser)
    assert registry.resolve(FormatKind.PDF) is parser


def test_resolve_raises_a_distinct_error_for_an_unclaimed_format(
    registry: ParserRegistry,
) -> None:
    """`NoParserForFormat` is deliberately not the same error as "we cannot identify
    these bytes" -- one is a coding gap, the other is a bad upload, and they warrant
    different responses.
    """
    with pytest.raises(NoParserForFormat) as excinfo:
        registry.resolve(FormatKind.PDF)
    assert excinfo.value.kind is FormatKind.PDF


def test_one_parser_can_claim_many_formats(registry: ParserRegistry) -> None:
    """The docling-native handler claims ten formats, because they all produce a
    DoclingDocument and therefore share one code path. That sharing is the point of
    replacing the if/elif ladder.
    """
    parser = _FakeParser(
        "docling_native", {FormatKind.PDF, FormatKind.DOCX, FormatKind.XLSX}
    )
    registry.register(parser)
    for kind in (FormatKind.PDF, FormatKind.DOCX, FormatKind.XLSX):
        assert registry.resolve(kind) is parser


def test_two_parsers_claiming_one_format_at_equal_priority_is_an_error(
    registry: ParserRegistry,
) -> None:
    """A tie must not be resolved by import order -- that makes behaviour depend on
    an unrelated edit elsewhere.
    """
    registry.register(_FakeParser("first", {FormatKind.PDF}, priority=0))
    with pytest.raises(ConfigurationError, match="both claim it at priority 0"):
        registry.register(_FakeParser("second", {FormatKind.PDF}, priority=0))


def test_a_higher_priority_parser_overrides_a_lower_one(
    registry: ParserRegistry,
) -> None:
    """Deliberate overrides are allowed; they just have to be explicit."""
    registry.register(_FakeParser("default_pdf", {FormatKind.PDF}, priority=0))
    override = _FakeParser("experimental_pdf", {FormatKind.PDF}, priority=10)
    registry.register(override)
    assert registry.resolve(FormatKind.PDF) is override


def test_override_order_is_independent_of_registration_order(
    registry: ParserRegistry,
) -> None:
    high = _FakeParser("high", {FormatKind.PDF}, priority=10)
    registry.register(high)
    registry.register(_FakeParser("low", {FormatKind.PDF}, priority=0))
    assert registry.resolve(FormatKind.PDF) is high


# --- validate() -------------------------------------------------------------


def test_validate_fails_naming_the_format_that_has_no_parser(
    registry: ParserRegistry,
) -> None:
    """This is what turns "added a FormatSpec, forgot the handler" into a boot
    failure with a precise message instead of a 500 six weeks later.
    """
    specs = (
        FormatSpec(
            kind=FormatKind.PDF,
            extensions=frozenset({"pdf"}),
            canonical_mime="application/pdf",
        ),
    )
    with pytest.raises(ConfigurationError, match="pdf"):
        registry.validate(specs)


def test_validate_passes_when_every_phase_1_format_is_claimed(
    registry: ParserRegistry,
) -> None:
    specs = (
        FormatSpec(
            kind=FormatKind.PDF,
            extensions=frozenset({"pdf"}),
            canonical_mime="application/pdf",
        ),
    )
    registry.register(_FakeParser("pdf_handler", {FormatKind.PDF}))
    registry.validate(specs)  # must not raise


def test_validate_ignores_formats_deferred_to_a_later_phase(
    registry: ParserRegistry,
) -> None:
    """Archives, email and legacy Office are declared in the table before their
    handlers exist. Startup must not fail over them.
    """
    specs = (
        FormatSpec(
            kind=FormatKind.PDF,
            extensions=frozenset({"pdf"}),
            canonical_mime="application/pdf",
            phase=1,
        ),
        FormatSpec(
            kind=FormatKind.ZIP,
            extensions=frozenset({"zip"}),
            canonical_mime="application/zip",
            phase=2,
        ),
    )
    registry.register(_FakeParser("pdf_handler", {FormatKind.PDF}))
    registry.validate(specs, phase=1)  # ZIP is phase 2, so ignored

    with pytest.raises(ConfigurationError, match="zip"):
        registry.validate(specs, phase=2)


def test_validate_rejects_a_parser_claiming_a_format_not_in_the_table(
    registry: ParserRegistry,
) -> None:
    """The mirror-image mistake: a handler claims something detection can never
    produce, so the code is dead and nobody notices.
    """
    specs = (
        FormatSpec(
            kind=FormatKind.PDF,
            extensions=frozenset({"pdf"}),
            canonical_mime="application/pdf",
        ),
    )
    registry.register(_FakeParser("pdf_handler", {FormatKind.PDF}))
    registry.register(_FakeParser("ghost", {FormatKind.SEVENZIP}))
    with pytest.raises(ConfigurationError, match="absent from FORMATS"):
        registry.validate(specs)


def test_validate_against_the_real_table_reports_every_gap(
    registry: ParserRegistry,
) -> None:
    """Sanity check on the real FORMATS table: an empty registry must be rejected,
    and the message must name the missing formats rather than just failing.
    """
    with pytest.raises(ConfigurationError) as excinfo:
        registry.validate(FORMATS, phase=1)
    message = str(excinfo.value)
    for kind in (FormatKind.PDF, FormatKind.XLSX, FormatKind.PPTX, FormatKind.IMAGE):
        assert kind.value in message


def test_claimed_kinds_and_parsers_report_registrations(
    registry: ParserRegistry,
) -> None:
    parser = _FakeParser("multi", {FormatKind.PDF, FormatKind.DOCX})
    registry.register(parser)
    assert registry.claimed_kinds() == frozenset({FormatKind.PDF, FormatKind.DOCX})
    # Deduplicated: one parser claiming two formats is still one parser.
    assert registry.parsers() == (parser,)
