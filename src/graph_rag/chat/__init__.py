"""Retrieval-augmented answering over the indexed chunks.

The read path this package completes:

    question ─► condense (history-aware) ─► embed ─► pgvector cosine search
             ─► floor / dedup / MMR ─► prompt with numbered sources
             ─► Ollama ─► answer + citations back to filename/heading/page

Module responsibilities, and the boundary that matters:

    types.py          dataclasses, Protocols, the LlmError hierarchy. No httpx,
                      no Session, no fastapi.
    ollama_client.py  the ONLY module under src/ that imports httpx or knows the
                      Ollama wire protocol, and it never takes a Session.
    ranking.py        pure functions over candidates. No I/O whatsoever.
    query_rewrite.py  history-aware retrieval query. Heuristic, no LLM.
    prompt.py         token estimation, context blocks, budget fitting.
    citations.py      marker parsing and marker -> chunk/document/page mapping.
    retrieval.py      the DB-touching orchestration. Takes a Session, never commits.
    service.py        prepare() / answer() / stream_answer(). Generator injected.

`ollama_client.py` being a leaf is invariant 9, enforced by an AST test. It is what
makes this whole package testable with no Ollama installed -- everything else is
either pure or database-only -- and what makes a future llama.cpp or vLLM backend a
one-file swap rather than a refactor.
"""
