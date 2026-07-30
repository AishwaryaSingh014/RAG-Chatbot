"""Format handlers.

`load_handlers()` imports every handler module, which is what runs the `@register`
decorators and populates `registry.REGISTRY`. It is called from the FastAPI lifespan
and from `scripts/parse_local.py`, immediately before `REGISTRY.validate(FORMATS)` --
so a format declared in the table with no handler becomes a startup failure naming
the format, rather than a 500 the first time someone uploads one.

Idempotent: module imports are cached, so `@register` runs once regardless of how
many times this is called.
"""

from __future__ import annotations

_loaded = False


def load_handlers() -> None:
    """Import every handler module so its `@register` decorator runs."""
    global _loaded
    if _loaded:
        return

    from graph_rag.parsing.handlers import (  # noqa: F401
        docling_native,
        structured,
        transcript,
    )

    # Phase 2 handlers get imported here as they are built:
    #   from graph_rag.parsing.handlers import email, archive, legacy_office

    _loaded = True


def reset_for_tests() -> None:
    """Let a test force handlers to be registered again."""
    global _loaded
    _loaded = False
