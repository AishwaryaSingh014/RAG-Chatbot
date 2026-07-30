# Graph_RAG — notes for working in this codebase

Upload a document → detect its format → parse it with Docling → chunk it with LangChain
→ embed the chunks → store the vectors in Postgres/pgvector → answer questions about
them with a local Ollama model, citing the file, heading and page.

## Commands

The venv's console scripts (`.venv/bin/uvicorn`, `.venv/bin/alembic`) have brittle
shebangs if the venv is ever copied between machines. Always go through `python -m`.

```bash
# setup
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-torch-cpu.txt   # CPU torch FIRST
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .                            # src layout
sudo ./scripts/setup_db.sh                                      # Postgres + pgvector
.venv/bin/python -m alembic upgrade head
.venv/bin/python -m scripts.check_pgvector

# the chatbot needs a local Ollama; without it everything else still works
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b

# run
./scripts/run_dev.sh                     # uvicorn --workers 1
./scripts/run_ui.sh                      # streamlit, port 8501

# tests
.venv/bin/python -m pytest -m "not slow" # tiers 1-2: no models
.venv/bin/python -m pytest               # everything; skips what is not installed

# parse one document, no server and no database
.venv/bin/python -m tests.fixtures.generate /tmp/fx
.venv/bin/python -m scripts.parse_local /tmp/fx/report.pdf --show-items 12

# ask a question with no server, and (with --no-generate) no Ollama either
.venv/bin/python -m scripts.chat_local "what happened to latency?" --show-prompt
.venv/bin/python -m scripts.chat_local "what happened to latency?" --no-generate
```

`--workers 1` is **required**, not preferred. The worker thread, the job queue, the
Docling converter and the embedding model all live in-process; N workers means N queues,
N converters, N models and N reconcilers racing the same rows. `api/main.py` warns
loudly if `WEB_CONCURRENCY` says otherwise.

## Layout

```
src/graph_rag/
  config/     settings (flat os.getenv) + logging. Imports nothing of ours.
  storage/    content-addressed artifacts on local disk, atomic writes
  db/         models, migrations, and the pgvector seam
  parsing/    format detection + Docling. Owns the docling/torch dependency.
  indexing/   chunking + embeddings. Owns langchain/sentence-transformers.
  chat/       retrieval + prompting + generation. Owns the httpx/Ollama dependency.
  worker/     the in-process queue, its runner, and the reconciler
  api/        FastAPI. Reaches the worker only via worker.jobqueue.enqueue_job

ui/           Streamlit. An HTTP client; imports nothing from graph_rag. Outside src/
              on purpose, so `streamlit` never becomes an install-time dependency of
              the API (requirements-ui.txt, not requirements.txt).
```

`parsing/` and `indexing/` are separate packages because they have disjoint dependency
sets and disjoint test tiers. The only type crossing between them is
`parsing.models.ParsedDocument`.

`chat/` is one package rather than a `retrieval/` + `generation/` split, because that
same rationale does not apply: the test tiers cut *across* the retrieve/generate line
(`ranking`, `prompt` and `citations` are tier 1, `retrieval` is tier 2, only the live
Ollama test is tier 3), and history-aware retrieval is coupled to conversation state by
definition. The boundary worth defending there is narrower and is invariant 9.

## The nine invariants

Each is enforced by a test in `tests/test_codebase_invariants.py`, because a rule in a
comment erodes and a rule with a test survives.

1. **Never write SQL against `document_chunk_vectors` outside `db/vectors.py`.** The
   table is created by raw SQL in migration 0002 and is invisible to `Base.metadata`;
   routing every access through the seam keeps that boundary one file wide.
2. **Helpers never commit.** *"Does not commit — the caller owns the transaction."* Only
   `worker/runner.py`, `worker/reconciler.py` and route handlers call `db.commit()`. This
   is what makes chunk rows, their vectors and `documents.indexed_at` land together or
   not at all.
3. **`JobStatus` is the only status vocabulary.** No function returns a status string.
   Handlers return a value or raise a typed exception carrying a `JobErrorCode`.
   Enforced additionally by a native PG enum and a CHECK constraint tying `status` to
   `error_code`.
4. **Route handlers reach the worker only through `enqueue_job()`.** Commit the row
   first; the queue is a hint, not the source of truth.
5. **No absolute paths in the database, ever.** Store relative to `ARTIFACT_ROOT`;
   resolve with `storage.artifacts.absolute()`, which is also the traversal guard.
6. **The chunking tokenizer IS the embedding model's tokenizer.** Size chunks with
   `indexing.embeddings.count_content_tokens` and nothing else. `MODEL_NAME`,
   `EMBED_DIM`, `MAX_SEQ_TOKENS` and `CONTENT_TOKEN_BUDGET` are constants, not settings.
7. **Adding a format is one `FormatSpec` row plus one `claims` entry** — never a branch
   in a dispatch function. `REGISTRY.validate(FORMATS)` runs at startup, so a missing
   handler is a boot failure naming the format.
8. **Tables live inline in `content.md` and structurally in `docling.json`. Nowhere
   else.** No per-table artifact files, and images are written exactly once.
9. **The LLM lives behind one file.** `chat/ollama_client.py` is the only module under
   `src/` that imports `httpx` or knows Ollama's wire protocol, and it never takes a
   `Session`. That is what makes the whole chat package testable with no Ollama installed
   — everything else is pure or database-only, and the one HTTP module is covered with
   `httpx.MockTransport` — and it makes a future llama.cpp or vLLM backend a one-file
   swap. `chat/` also imports neither torch/docling nor fastapi: it raises its own typed
   exceptions and `api/errors.translate_llm_error` owns the HTTP meaning.

## Non-obvious things worth knowing

**Docling's defaults are not the defaults you want.** Verified against the installed
2.93.0, not recalled: `do_ocr` defaults to `True`, `ocr_options` defaults to
`OcrAutoOptions` whose `lang` is `[]`, and `RapidOcrOptions().lang` is `["chinese"]`.
`images_scale` defaults to `1.0`, i.e. ~72 dpi. `document_timeout` defaults to `None`
and is checked only between page batches in paginated pipelines, so DOCX/XLSX/PPTX/HTML/
CSV/VTT have no timeout at all — hence the outer watchdog in `parsing/docling_engine.py`.

**Setting `DOCLING_OCR_LANGS` is inert on its own.** `RapidOcrModel.__init__` only
resolves a language to a model set when `artifacts_path` is not None. Without
`DOCLING_ARTIFACTS_PATH`, RapidOCR downloads its own Chinese-trained PP-OCRv4 models
regardless of the setting. Latin text is still recognised (the dictionary covers ASCII),
but the English-specific models are not used. `ocr_model_status()` reports which case you
are in, `/health` exposes it, and startup logs a warning. Fix:
`python -m scripts.warmup_models --docling-artifacts DIR` then set the env var.

**`export_to_dict()` embeds images as base64.** Measured: 1.82 MB of JSON for a
5-figure PDF. `artifacts_writer` writes the PNGs itself and rewrites
`pictures[*].image.uri` keyed on `self_ref`. Do **not** switch to
`save_as_json(artifacts_dir=...)`: it writes a second copy of every image, which is how
ten files appeared for five figures during development.

**LangChain's token length function excludes `[CLS]`/`[SEP]`.**
`RecursiveCharacterTextSplitter.from_huggingface_tokenizer` uses
`len(tokenizer.tokenize(text))`. So `chunk_size=512` would yield 514 model inputs and
silent truncation. `CONTENT_TOKEN_BUDGET` is 510, and `count_tokens` (which includes the
specials) is what gets stored in `token_count`, because that is the number that decides
truncation.

**`.json` maps to `InputFormat.JSON_DOCLING`**, whose backend expects a *serialised
DoclingDocument*. Ordinary JSON must never be routed there — hence
`docling_format=None` for JSON/NDJSON/YAML, and `handlers/structured.py` renders to
Markdown and feeds that back through Docling so every format still yields a real
`DoclingDocument`.

**Email headers are shaped like YAML.** `sniff_yaml` matches `Key: value`, so `.eml`
needs a lower `sniff_priority` than YAML or every email detects as YAML. Similarly, a
`.md` file with `---` frontmatter would detect as YAML, which is why a sniffer at or
above `WEAK_SNIFF_PRIORITY` cannot override a recognised extension.

**`attempts` increments on claim, not on failure.** That is what stops a document which
crashes the process from restart-looping forever: each restart costs it an attempt.

**Ollama silently truncates a prompt that exceeds `num_ctx`, and its default `num_ctx`
is far smaller than the model's own window.** A model tagged with a 32k context is served
at 4096 (2048 on older builds) unless the request says otherwise: the value comes from the
server default or the Modelfile, never from the model's metadata. Five retrieved chunks
are ~3000 tokens before the system message, the history and the question — and an
over-long prompt does not fail. It is trimmed to fit and the answer arrives looking
perfectly normal, which is the worst possible shape for this bug: with the system message
first, the "use only these sources and cite them" contract is the part most likely to be
dropped, and the model then answers from parametric memory with no citations and no log
line. So: every `/api/chat` call sends `options.num_ctx` explicitly (`CHAT_NUM_CTX`,
default 8192); `chat/prompt.prompt_budget_tokens()` is computed *from that same number*
minus `CHAT_MAX_TOKENS` and a 256-token allowance for the chat template we never see;
`validate_settings()` rejects `CHAT_NUM_CTX < CHAT_MAX_TOKENS + 1024`; and
`prompt_eval_count` from the response is compared against our estimate on every turn,
logging `chat_prompt_estimate_low` and `chat_context_window_pressure`. Both numbers are
stored on `chat_messages`, so drift is queryable rather than merely greppable.

> **Unusually for this file, one claim above is not verified against an installed
> version.** Ollama was not installed on the machine this was written on, so *which end*
> of an over-long prompt gets dropped is unconfirmed, and it has varied across releases.
> That is precisely why the grounding rule is stated **twice** — once in the system
> message and once immediately before the question — so either end being dropped still
> leaves the contract in the prompt. To confirm it: send a deliberately oversized prompt,
> read `prompt_eval_count`, and see which instruction the model stops obeying. Correct
> this paragraph and delete this note when you do.
> `tests/test_chat_ollama_live.py::test_the_reported_prompt_token_count_stays_inside_the_configured_context_window`
> is the automated half of that check.

**The token estimate is a proxy, by necessity.** The only tokenizer in this project is
bge's WordPiece, which is not the tokenizer any Ollama model uses, and Ollama has no
count-tokens endpoint — `/api/chat` returns `prompt_eval_count` only *after* evaluating
the prompt. So `estimate_llm_tokens()` returns the max of three estimators, each wrong in
a different direction: bge's count (over-counts English against a 128k BPE vocabulary,
badly under-counts CJK), `len(text) / 3.5`, and the non-ASCII character count. Biased high
on purpose, and audited by the response's own counter on every turn.

**bge does not put unrelated pairs near zero.** With the query instruction prefix,
genuinely unrelated query/passage pairs typically score around 0.5–0.7 cosine and relevant
ones around 0.7–0.9. So the intuitive relevance floor of 0.3 would never fire — the
chatbot would answer confidently from irrelevant text — and 0.7 would abstain on
everything. `CHAT_ABSTAIN_SCORE` and `CHAT_MIN_SCORE` ship labelled PROVISIONAL for that
reason; `python -m scripts.calibrate_floor` measures both distributions against a real
corpus and prints the `.env` lines, and `chat_messages.top_score` is persisted so
production usage keeps correcting them.

**`CHUNK_OVERLAP_TOKENS = 64` is what makes deduplication and the per-document cap
necessary rather than decorative.** Adjacent prose chunks literally share 64 tokens of
text, and every chunk within a section carries the same heading prefix inside `content` —
so chunks 12–16 of one section have near-identical embeddings and will occupy every
context slot for any question that section answers. MMR's penalty is *soft*, so an exact
duplicate can still win a slot at λ=0.7; `ranking.deduplicate` is the hard drop, and the
cap is what forces a second document in.

**Ollama streams newline-delimited JSON, not SSE**, and an error can arrive as an
`{"error": ...}` object **mid-body on an HTTP 200**, long after the headers. Appending it
would put "model not found" into the answer text as though the model had said it, so
`ollama_client.stream` raises instead. Translating NDJSON to SSE is
`api/routers/chat.py`'s job, and every SSE payload is `json.dumps`-encoded because `data:`
may not contain a bare newline — a token containing `\n` sent raw would corrupt every
following event.

**`chunk_id` is not stable across a reindex.** `indexing.indexer._clear_existing` deletes
and recreates every chunk row, so `POST /api/documents/{id}/reindex` renumbers them. That
is why `chat_messages.sources` is a JSONB snapshot carrying the filename, heading and page
as plain data rather than a foreign key to `document_chunks`: an FK would either
cascade-delete conversation history or blank itself on every reindex.

## Tests

Three tiers. Every document the suite parses is **generated** by
`tests/fixtures/generate.py` — nothing is read from the machine it runs on, so the suite
is hermetic and behaves identically on a clean checkout. The PDF is written by a small
hand-rolled writer, because no pure-Python PDF writer is in the dependency set and
LibreOffice conversion fails in a sandbox.

- **Tier 1** — pure logic. Tokenizer only (~200 ms), no encoder weights, no database.
- **Tier 2** — database and the vector seam, with hand-written vectors like
  `[1.0] + [0.0] * (EMBED_DIM - 1)` so no model loads. Marked `db`, and they **skip**
  rather than error when Postgres is unreachable — a skip says "not verified here", an
  error says "broken", and conflating them makes a red suite uninformative on a fresh
  checkout.
- **Tier 3** — `@pytest.mark.slow`. Real Docling conversions and real embeddings. The live
  Ollama file carries `slow` *and* `llm` *and* a `skipif`, so `pytest -m "not slow"` keeps
  meaning "tiers 1–2" and a plain `pytest` skips rather than fails with no Ollama.

The tier-2 fixtures live in the root `conftest.py`: `db` opens a transaction and always
rolls it back (with `join_transaction_mode="create_savepoint"`, so a route handler's own
`db.commit()` releases a savepoint rather than the real transaction), and `client`
overrides `get_db` so API tests land in that same rollback. `_schema` runs
`alembic upgrade head` rather than `Base.metadata.create_all`, deliberately: the vector
table and its HNSW index exist only in migration 0002's raw SQL and are invisible to
`Base.metadata`, so `create_all` would build a schema silently missing the thing every
retrieval test depends on.

The chat layer is testable with **no Ollama installed at all** — that is the point of
invariant 9. `chat/ollama_client.py` is covered with `httpx.MockTransport` (the wire
protocol, the option payload, the mid-stream error case, the error mapping, `health()`),
and the API tests inject a stub generator through `app.dependency_overrides` rather than
monkeypatching, which is what lets
`test_asking_about_something_absent_from_the_corpus_abstains_without_calling_the_model`
assert the stub was **never invoked**.

Test names are behavioural sentences, and the ones that pin a specific past defect say
so in their docstring.

## Phase 2, not built

`handlers/email.py`, `handlers/archive.py`, `handlers/legacy_office.py`. The formats are
already declared in `FORMATS` with `phase=2`, so `REGISTRY.validate(..., phase=1)`
ignores them and an upload of one gets a clean 415 rather than a crash. The recursion
seam (`ParseContext.dispatch`) and the budget (`IngestBudget`) exist and are checked in
`orchestrator.dispatch` — one place — so nesting will be governed identically for
archives, attachments and converted legacy documents when those land.
