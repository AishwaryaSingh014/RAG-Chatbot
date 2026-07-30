"""The Streamlit front end. NOT part of the installed `graph_rag` package.

It lives outside `src/` on purpose: `pyproject.toml` has `where = ["src"]`, so anything
under `src/graph_rag/` ships in the wheel and would make `streamlit` an install-time
concern for a headless API box. Keeping it here also keeps it out of
`tests/test_codebase_invariants.py::_modules(SRC)`, whose no-print and no-commit rules
are the wrong questions to ask of a UI script.

This file exists only so `from ui.sse import iter_sse` works in a test; setuptools still
excludes the directory, and `testpaths = ["tests"]` means pytest never collects it.
"""
