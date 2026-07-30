"""Tier 1: invariants enforced by walking the AST. No database, no model, no network.

Each of these corresponds to a POC defect that discipline alone failed to prevent. A
rule with a test is a rule that survives; a rule in a comment is a rule that erodes.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "graph_rag"
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _modules(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts and "migrations" not in path.parts
    )


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _relative(path: Path) -> str:
    return str(path.relative_to(SRC.parents[1]))


def _docstring_nodes(tree: ast.Module) -> set[int]:
    """`id()` of every string constant that is a docstring.

    Needed because these checks look for identifiers and table names in *code*. A
    docstring explaining why something must not be referenced would otherwise fail the
    very rule it documents -- which is how the first version of this file behaved.
    """
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = getattr(node, "body", [])
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            docstrings.add(id(body[0].value))
    return docstrings


def _code_strings(tree: ast.Module) -> list[ast.Constant]:
    """Every string literal that is NOT a docstring."""
    docstrings = _docstring_nodes(tree)
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


# --- no bare print() in the package -----------------------------------------


def test_no_print_calls_in_the_package() -> None:
    """The POC's `pipeline/` had ~40 bare `print()` calls with no job id attached, so a
    failure in production could not be traced back to the document that caused it.

    `scripts/` is exempt: those are CLIs whose output IS the interface.
    """
    offenders: list[str] = []
    for path in _modules(SRC):
        for node in ast.walk(_parse(path)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{_relative(path)}:{node.lineno}")

    assert not offenders, (
        "use log_event() or a JobLogger instead of print():\n  " + "\n  ".join(offenders)
    )


# --- no naive datetimes -----------------------------------------------------


def test_no_module_uses_naive_utcnow() -> None:
    """`datetime.utcnow()` is naive AND deprecated in 3.12. The POC used it everywhere,
    alongside naive DateTime columns. `db.repository.utcnow()` is the replacement.
    """
    offenders: list[str] = []
    for path in _modules(SRC) + _modules(SCRIPTS):
        for node in ast.walk(_parse(path)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "utcnow"
            ):
                offenders.append(f"{_relative(path)}:{node.lineno}")

    assert not offenders, (
        "use graph_rag.db.repository.utcnow() (timezone-aware) instead of "
        "datetime.utcnow():\n  " + "\n  ".join(offenders)
    )


def test_every_datetime_column_is_timezone_aware() -> None:
    """A naive timestamp column silently loses the offset. The POC had no
    `timezone=True` anywhere.
    """
    models = SRC / "db" / "models.py"
    offenders: list[str] = []
    for node in ast.walk(_parse(models)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        if node.func.id != "DateTime":
            continue
        aware = any(
            keyword.arg == "timezone" and getattr(keyword.value, "value", False) is True
            for keyword in node.keywords
        )
        if not aware:
            offenders.append(f"db/models.py:{node.lineno}")

    assert not offenders, (
        "every DateTime column needs timezone=True:\n  " + "\n  ".join(offenders)
    )


# --- the pgvector seam ------------------------------------------------------


def test_only_the_vectors_module_names_the_vector_table() -> None:
    """CLAUDE.md rule 1. The table is created by raw SQL outside the ORM, so every
    access must go through `db/vectors.py` -- otherwise the raw-SQL boundary spreads.

    `db/migrations/` is excluded by `_modules`, since migration 0002 must name it.
    """
    allowed = {SRC / "db" / "vectors.py"}
    # The rule is "no SQL against this table outside the seam". Naming it in an error
    # message is not only allowed but desirable -- an exception should say which table it
    # is talking about. So a literal is an offender only if it also contains SQL.
    sql_keywords = (
        "select ",
        "insert ",
        "update ",
        "delete ",
        " from ",
        "create table",
        "drop table",
        "alter table",
    )

    offenders: list[str] = []
    for path in _modules(SRC):
        if path in allowed:
            continue
        # Only real string literals: a docstring explaining this very rule is not a
        # violation of it.
        for node in _code_strings(_parse(path)):
            if "document_chunk_vectors" not in node.value:
                continue
            lowered = node.value.lower()
            if any(keyword in lowered for keyword in sql_keywords):
                offenders.append(f"{_relative(path)}:{node.lineno}")

    assert not offenders, (
        "go through db/vectors.py rather than writing SQL against "
        "document_chunk_vectors:\n  " + "\n  ".join(offenders)
    )


# --- transactions -----------------------------------------------------------


_MAY_COMMIT = {
    "worker/runner.py",  # owns the job transaction
    "worker/reconciler.py",  # owns the orphan-recovery transaction
    "api/routers/documents.py",  # route handlers own their request transaction
    # The chat router owns two boundaries: the user turn (committed before generation,
    # so a crash mid-answer leaves the question recorded) and the assistant turn. The
    # streaming variant commits from its OWN short-lived session inside the response
    # generator, because that generator runs after the handler has returned. That
    # generator deliberately lives in the router rather than in chat/service.py, so
    # this whitelist stays exactly as narrow as it was.
    "api/routers/chat.py",
}


def test_only_the_worker_and_route_handlers_commit() -> None:
    """CLAUDE.md rule 2: "Does not commit -- the caller owns the transaction."

    This is what guarantees chunk rows and their vectors land together or not at all.
    A helper that commits mid-way would break that atomicity invisibly.
    """
    offenders: list[str] = []
    for path in _modules(SRC):
        relative = path.relative_to(SRC).as_posix()
        if relative in _MAY_COMMIT:
            continue
        for node in ast.walk(_parse(path)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "commit"
            ):
                offenders.append(f"{_relative(path)}:{node.lineno}")

    assert not offenders, (
        "helpers must not commit -- the caller owns the transaction. Offenders:\n  "
        + "\n  ".join(offenders)
        + f"\n(allowed: {sorted(_MAY_COMMIT)})"
    )


# --- layering ---------------------------------------------------------------


def test_indexing_never_imports_docling() -> None:
    """`indexing/` consumes `docling.json` as a plain dict through
    `parsing.provenance`. Keeping docling out of it is what lets the chunking tests run
    against a hand-written fixture with no model load.
    """
    offenders: list[str] = []
    for path in _modules(SRC / "indexing"):
        for node in ast.walk(_parse(path)):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in ("docling", "docling_core"):
                    offenders.append(f"{_relative(path)}:{node.lineno} imports {name}")

    assert not offenders, "\n  ".join(["indexing/ must not import docling:", *offenders])


def test_parsing_never_imports_the_database() -> None:
    """Handlers return a value or raise; they never touch job status or any table.

    That is the mechanism -- not the convention -- that keeps `JobStatus` the single
    status vocabulary: there is no code path through which a handler could invent one.
    `db.enums` is the deliberate exception, because the typed exceptions carry a
    `JobErrorCode`.
    """
    offenders: list[str] = []
    for path in _modules(SRC / "parsing"):
        for node in ast.walk(_parse(path)):
            module: str | None = None
            if isinstance(node, ast.ImportFrom) and node.module:
                module = node.module
            elif isinstance(node, ast.Import):
                module = node.names[0].name
            if module is None:
                continue
            if module.startswith("graph_rag.db") and module != "graph_rag.db.enums":
                offenders.append(f"{_relative(path)}:{node.lineno} imports {module}")

    assert not offenders, "\n  ".join(
        ["parsing/ may import only graph_rag.db.enums:", *offenders]
    )


def test_route_handlers_reach_the_worker_only_through_enqueue_job() -> None:
    """CLAUDE.md rule 4. Calling `run_job` from a request handler would block the
    response for the length of a Docling conversion.
    """
    offenders: list[str] = []
    for path in _modules(SRC / "api"):
        for node in ast.walk(_parse(path)):
            if isinstance(node, ast.Call):
                func = node.func
                name = getattr(func, "id", None) or getattr(func, "attr", None)
                if name in ("run_job", "_handle", "_worker_loop"):
                    offenders.append(f"{_relative(path)}:{node.lineno} calls {name}")

    assert not offenders, "\n  ".join(
        ["api/ must use enqueue_job(), never run a job inline:", *offenders]
    )


def _imported_modules(tree: ast.Module) -> set[str]:
    """Every module name this file imports, top-level and `from` alike."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


# --- invariant 9: the LLM lives behind one file ------------------------------


def test_only_the_ollama_client_imports_httpx() -> None:
    """CLAUDE.md rule 9. `chat/ollama_client.py` is the only module that speaks HTTP to
    the model server.

    Two things depend on this. The chat package stays testable with no Ollama installed,
    because everything else is pure or database-only and the one HTTP module is covered
    with `httpx.MockTransport`. And replacing Ollama with llama.cpp or vLLM later is a
    one-file change rather than a hunt.
    """
    allowed = {SRC / "chat" / "ollama_client.py"}
    offenders: list[str] = []
    for path in _modules(SRC):
        if path in allowed:
            continue
        for name in _imported_modules(_parse(path)):
            if name.split(".")[0] == "httpx":
                offenders.append(_relative(path))

    assert not offenders, "\n  ".join(
        ["only chat/ollama_client.py may import httpx:", *offenders]
    )


def test_the_ollama_client_never_imports_the_database() -> None:
    """It takes no Session and knows nothing of our tables. That is what keeps the
    generation seam swappable, and what stops a retry loop from holding a transaction
    open across a 30-second CPU generation.
    """
    tree = _parse(SRC / "chat" / "ollama_client.py")
    offenders = [
        name for name in _imported_modules(tree) if name.startswith("graph_rag.db")
    ]
    assert not offenders, f"chat/ollama_client.py must not import: {offenders}"

    annotated = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.arg)
        and isinstance(node.annotation, ast.Name)
        and node.annotation.id == "Session"
    ]
    assert not annotated, (
        f"chat/ollama_client.py takes a Session on lines {annotated}; it must not"
    )


def test_the_chat_package_never_imports_torch_or_docling_directly() -> None:
    """The heavy dependencies stay behind their own seams: torch loads lazily inside
    `indexing.embeddings.get_model()`, and docling belongs to `parsing/`. Importing
    either here would put a 440 MB model load on the import path of the chat tests.
    """
    forbidden = {"torch", "torchvision", "docling", "docling_core", "sentence_transformers"}
    offenders: list[str] = []
    for path in _modules(SRC / "chat"):
        for name in _imported_modules(_parse(path)):
            if name.split(".")[0] in forbidden:
                offenders.append(f"{_relative(path)} imports {name}")

    assert not offenders, "\n  ".join(["chat/ must not import:", *offenders])


def test_the_chat_package_never_imports_fastapi() -> None:
    """`chat/` raises its own typed exceptions; `api/errors.translate_llm_error` owns the
    HTTP meaning. Otherwise the status-code decisions would be spread across two layers.
    """
    offenders: list[str] = []
    for path in _modules(SRC / "chat"):
        for name in _imported_modules(_parse(path)):
            if name.split(".")[0] in {"fastapi", "starlette"}:
                offenders.append(f"{_relative(path)} imports {name}")

    assert not offenders, "\n  ".join(["chat/ must not import fastapi:", *offenders])


# --- constants that must not become settings --------------------------------


@pytest.mark.parametrize(
    "name", ["MODEL_NAME", "MAX_SEQ_TOKENS", "SPECIAL_TOKEN_COUNT", "CONTENT_TOKEN_BUDGET"]
)
def test_embedding_constants_are_not_read_from_the_environment(name: str) -> None:
    """CLAUDE.md rule 6. An env var that changes the model or its dimension silently
    invalidates every vector already stored, with nothing able to detect it.
    """
    text = (SRC / "indexing" / "embeddings.py").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.strip().startswith(f"{name}:") or line.strip().startswith(f"{name} ="):
            assert "getenv" not in line and "settings." not in line, (
                f"{name} must be a constant, not a setting: {line.strip()}"
            )


def test_embed_dim_is_a_constant_not_a_setting() -> None:
    text = (SRC / "db" / "vectors.py").read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if line.startswith("EMBED_DIM"))
    assert "getenv" not in line and "settings." not in line
    assert "768" in line


# --- migrations -------------------------------------------------------------


def test_the_vector_dimension_is_a_literal_in_the_migration() -> None:
    """A migration is immutable history. Interpolating a live constant would mean that
    editing EMBED_DIM silently rewrites the past.
    """
    path = SRC / "db" / "migrations" / "versions" / "0002_chunk_vectors.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    assert any("vector(768)" in node.value for node in _code_strings(tree)), (
        "the dimension must appear as a literal in the DDL"
    )

    # A reference in code, not a mention in the docstring that explains the rule.
    referenced = [
        node.lineno
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id == "EMBED_DIM")
        or (isinstance(node, ast.Attribute) and node.attr == "EMBED_DIM")
    ]
    assert not referenced, (
        f"migration 0002 must not reference EMBED_DIM (lines {referenced}); "
        "interpolating a live constant would let an edit rewrite history"
    )


def test_autogenerate_is_configured_to_ignore_the_vector_table() -> None:
    """Without the `include_object` hook, `alembic revision --autogenerate` emits
    `op.drop_table('document_chunk_vectors')` on every run, because the table is
    invisible to `Base.metadata`. The POC has this landmine armed.
    """
    env = (SRC / "db" / "migrations" / "env.py").read_text(encoding="utf-8")
    assert "include_object" in env
    assert "document_chunk_vectors" in env
