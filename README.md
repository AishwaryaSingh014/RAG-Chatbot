# Graph_RAG — document ingestion pipeline + RAG chatbot

Upload a document, parse it with [Docling](https://github.com/DS4SD/docling), chunk it
with LangChain, embed the chunks locally, search them in Postgres/pgvector, and ask a
local [Ollama](https://ollama.com) model questions about them — with citations back to the
file, heading and page.

```
POST /api/documents  ──►  detect format  ──►  Docling  ──►  content.md + docling.json
                                                                     │
                                              chunk (header-aware, token-counted)
                                                                     │
                                              embed (BAAI/bge-base-en-v1.5, 768-dim)
                                                                     │
                                              Postgres + pgvector (HNSW, cosine)
                                                                     │
POST /api/search  ◄──────────────────────────────────────────────────┤
                                                                     │
POST /api/chat  ──► condense ──► embed ──► search ──┬────────────────►┘
                                                    │
                          floor / dedup / MMR ──► prompt ──► Ollama ──► answer + [1][2]
```

Nothing leaves the machine: the embedding model, the vector store and the LLM are all
local. Everything except `/api/chat` works with no Ollama installed at all.

## Setup

Requires Python 3.12 and a local Postgres 16 with the `pgvector` extension. No Docker.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-torch-cpu.txt   # CPU torch FIRST — see below
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -e .

sudo ./scripts/setup_db.sh          # installs postgresql-16 + pgvector, creates the databases
cp .env.example .env                # optional; every key has a working default

.venv/bin/python -m alembic upgrade head
.venv/bin/python -m scripts.check_pgvector      # extension, vector(768), HNSW index
.venv/bin/python -m scripts.warmup_models       # ~1 GB, once

./scripts/run_dev.sh                            # http://127.0.0.1:8000/docs
```

For the chatbot, add a local Ollama and one model:

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b                         # ~2 GB, CPU-friendly
```

`qwen2.5:7b-instruct` follows the citation rule noticeably better if you have the RAM and
the patience; set `CHAT_MODEL` to switch. Without Ollama, ingestion and `/api/search` work
exactly as before, `/health` still reports `ok`, and only `/api/chat` returns 503 — with
the install command in the message.

For the browser UI:

```bash
.venv/bin/python -m pip install -r requirements-ui.txt   # streamlit only
./scripts/run_ui.sh                                      # http://localhost:8501
```

Install order matters: Docling and sentence-transformers both depend on torch, and
installing `requirements.txt` first resolves torch from PyPI and pulls the CUDA build
plus its bundled `nvidia-*` wheels — about 2 GB of them — on a CPU-only machine.

`setup_db.sh` puts the cluster on **port 5433**, because 5432 was already occupied on the
original development machine. Change `PORT=` and `DATABASE_URL` together if you want
5432.

## Try it

```bash
# generate a test corpus (nothing is read from your own files)
.venv/bin/python -m tests.fixtures.generate /tmp/fx

curl -F file=@/tmp/fx/report.pdf localhost:8000/api/documents
curl localhost:8000/api/jobs/1                          # poll to succeeded
curl "localhost:8000/api/documents/1/chunks?limit=3"     # heading_path, page_no, token_count
curl -X POST localhost:8000/api/search \
     -H 'content-type: application/json' \
     -d '{"query":"what happened to ingestion latency","k":5}'
```

The search response is the real acceptance test: it exercises parse → provenance →
chunk → embed → pgvector → rank in one call.

Then ask it something:

```bash
curl -X POST localhost:8000/api/chat \
     -H 'content-type: application/json' \
     -d '{"question":"what happened to ingestion latency?"}'

# tokens as they are generated
curl -sN -X POST localhost:8000/api/chat/stream \
     -H 'content-type: application/json' \
     -d '{"question":"what happened to ingestion latency?"}'

# and the honest case: a question the documents cannot answer
curl -X POST localhost:8000/api/chat \
     -H 'content-type: application/json' \
     -d '{"question":"what is the capital of Peru?"}'
```

The last one is the acceptance test that matters: it must return
`"abstained": true` with no citations, **without calling the model at all**. A RAG system
that cannot decline is worse than no RAG system, because a confident wrong answer is harder
to catch than a refusal.

To parse a document with no server and no database at all:

```bash
.venv/bin/python -m scripts.parse_local /tmp/fx/report.pdf --show-items 12
```

To ask a question with no server, and with `--no-generate` no Ollama either — which prints
the retrieved chunks and the exact prompt, so a bad answer becomes a diagnosis rather than
a guess:

```bash
.venv/bin/python -m scripts.chat_local "what happened to latency?" --show-prompt
.venv/bin/python -m scripts.chat_local "what happened to latency?" --no-generate
```

## Supported formats

| Format | Handler | Notes |
|---|---|---|
| PDF | `docling_native` | layout + TableFormer + OCR; page provenance |
| DOCX, XLSX, PPTX | `docling_native` | PPTX uses the native backend, not LibreOffice |
| PNG, JPG, TIFF, BMP, WEBP, GIF | `docling_native` | OCR'd |
| HTML, Markdown, TXT, CSV | `docling_native` | `.txt` routes to the Markdown backend |
| VTT | `docling_native` | time provenance instead of pages |
| SRT | `transcript_srt` | normalised to WebVTT first |
| JSON, NDJSON, YAML | `structured_data` | rendered to Markdown, then re-parsed |

Detection is **magic bytes → container probe → content sniffer → extension**, in that
order. A file whose extension lies about its content is routed on its content, and the
disagreement is recorded on the document rather than silently corrected.

Declared but not yet implemented (`phase=2` in the format table, so they return a clean
415): EML, MSG, ZIP, 7Z, TAR, and legacy DOC/XLS/PPT/RTF/ODT.

## Chunking

```
content.md
   │
   1  excise tables      → replaced by one-line sentinels, positions preserved
   2  MarkdownHeaderTextSplitter on #/##/###   → no chunk crosses a section
   3  heading_path = "Results > Regional breakdown", prepended to every chunk
   4  budget = 510 − tokens(prefix)            → per section, before splitting
   5  RecursiveCharacterTextSplitter(length_function=count_content_tokens,
                                     chunk_size=budget, chunk_overlap=64)
   6  segment on sentinels → [prose, table, prose, …] in document order
   7  emit: prose → N chunks;  table → exactly ONE chunk, never split
```

510 rather than 512 because `[CLS]` and `[SEP]` occupy two of the model's 512 input
slots, and LangChain's own token length function does not count them.

Each chunk carries `heading_path`, `page_no`, `page_source`, `token_count` and
`content_type`. `page_source` is `provenance` (matched against a `docling.json` item),
`inferred` (carried from the enclosing section) or `unknown` — so a UI can decline to
print "p. 7" for a guess.

## Data model

| Table | Holds |
|---|---|
| `documents` | one row per distinct content, keyed by `sha256` (UNIQUE) |
| `document_images` | extracted pictures, addressed by ordinal |
| `ingest_jobs` | one row per upload; status, attempts, backoff |
| `document_chunks` | chunk text and metadata; `token_count` is NOT NULL |
| `document_chunk_vectors` | `vector(768)` + HNSW cosine index; raw SQL, reached only through `db/vectors.py` |
| `chat_sessions` | one conversation; optionally scoped to a single document |
| `chat_messages` | one turn; assistant rows carry the citation snapshot and the token audit |

`chat_messages.sources` is a **JSONB snapshot**, not a foreign key to `document_chunks`,
and the reason is decisive rather than stylistic: reindexing a document deletes and
recreates its chunk rows, so `chunk_id` is not stable across
`POST /api/documents/{id}/reindex`. An FK would either cascade-delete conversation history
or blank itself on every reindex. Each entry copies the filename, heading and page, so a
year-old answer stays readable after the document it cited has been reindexed or deleted.

Artifacts live on disk under `ARTIFACT_ROOT`, keyed by content hash:

```
originals/<sha[:2]>/<sha>/original.pdf      mode 0444
parsed/<sha[:2]>/<sha>/content.md           canonical text, tables inline
parsed/<sha[:2]>/<sha>/docling.json         export_to_dict(), images referenced
parsed/<sha[:2]>/<sha>/images/0000.png
```

Every path stored in the database is **relative** to that root, so the tree can be moved
without a migration. Every write is atomic (`*.part` → `fsync` → `os.replace`).

## Job lifecycle

```
QUEUED ──claim (atomic UPDATE, attempts+=1)──► RUNNING ──┬─► SUCCEEDED
   ▲                                                      ├─► SKIPPED   (+ error_code)
   └────── next_attempt_at = now + backoff ◄── retryable? ─┴─► FAILED    (+ error_code)
```

The in-memory queue is a hint; the `ingest_jobs` row is the truth. A lost enqueue is
healed by the startup reconciler or, within `WORKER_SWEEP_SECONDS`, by the worker's idle
sweep — which is also the only thing that can observe retry backoff, since a queue has no
concept of time.

A skip is a first-class outcome with a queryable `error_code`
(`unsupported_format`, `file_too_large`, `duplicate_content`, `empty_document`), not a
failure with the reason buried in prose. A CHECK constraint enforces that `status` and
`error_code` agree.

Chunking or embedding failure **fails the job**, deliberately: the job's contract is
"this document is now searchable". `scripts/reindex_document.py` recovers a document
whose artifacts are fine but whose indexing broke, without re-parsing.

## The chatbot

```
question + history
   │
   1  condense if it looks like a follow-up ("and the south region?")
   │     → embeds previous user turn + question. No LLM call.
   │     → searches the RAW question too and fuses the rankings, so a short but
   │       self-contained question cannot be diluted by an unrelated previous turn
   │
   2  search 30 candidates by cosine distance (pgvector HNSW)
   │
   3  abstain if the best score is below CHAT_ABSTAIN_SCORE
   │     → the model is NEVER called; answer is a fixed sentence, citations []
   │
   4  drop weak candidates (absolute floor + a relative margin)
   5  deduplicate: normalised-text hash, then cosine ≥ 0.97
   6  select 5 by MMR under a per-document cap (which relaxes rather than starving)
   7  expand neighbours into leftover budget only
   │
   8  prompt: system rules + last 4 turns + numbered sources + question
   │     → budget = CHAT_NUM_CTX − CHAT_MAX_TOKENS − 256 (the chat template)
   │
   9  Ollama /api/chat  →  answer with [n] markers
  10  map [n] back to chunk / document / page; report any the model invented
```

Steps 4–7 are **latency features before they are quality features.** On CPU, prompt
*evaluation* dominates — a 3B q4 model reads ~100–200 tok/s and generates ~10–20 — so a
4000-token prompt is 20–40 seconds of reading before the first token. Every chunk dropped
before the prompt is built is several seconds the user never waits for. Step 3 is the
extreme case: it turns a 40-second confidently-wrong answer into a 100 ms honest one.

Steps 5 and 6 are required rather than decorative, because our own chunker manufactures
near-duplicates: `chunk_overlap = 64` means adjacent prose chunks literally share text, and
every chunk in a section carries the same heading prefix. Without them, chunks 12–16 of one
section take all five context slots.

**The abstention threshold is measured, not guessed.** bge does not put unrelated pairs near
zero — with the query prefix they sit around 0.5–0.7 cosine and relevant ones around
0.7–0.9 — so an intuitive 0.3 would never fire and 0.7 would abstain on everything. The
shipped values are labelled PROVISIONAL, and:

```bash
.venv/bin/python -m scripts.calibrate_floor --write-template questions.json
# ~10 questions your documents answer, ~10 they do not
.venv/bin/python -m scripts.calibrate_floor --questions questions.json
```

prints both distributions and the exact `.env` lines. `chat_messages.top_score` is
persisted on every turn, so after a week of real use the same question is answerable from
production data.

### Citations

Three fields, which dissolves the "markers vs. everything retrieved" argument:

| field | meaning |
|---|---|
| `sources` | everything that went into the prompt, in rank order, with full provenance |
| `citations` | the subset whose `[n]` the model actually emitted, in reading order |
| `invalid_citations` | markers the model invented — render `[n]` as a link only if `n` is in `citations` |

The answer text is returned **exactly as generated**; a bad marker is reported, never
rewritten out. Pages are shown only when `page_source` is `provenance`, so a model
parroting an inferred page cannot launder a guess into a confident citation.

What this cannot catch, stated rather than hidden: a model citing a *valid* number for a
claim that chunk does not support. The only honest mitigation is showing the user the source
text, which is what `sources` is for.

### SSE events

`POST /api/chat/stream` emits:

| event | payload |
|---|---|
| `meta` | `session_id`, `sources`, `retrieval_query`, `top_score`, `abstained` — **before generation starts**, so the UI renders sources while the first token is still cooking |
| `token` | `{"text": "..."}` — json-encoded, because `data:` may not contain a bare newline |
| `done` | `message_id`, `citations`, `invalid_citations`, `usage` |
| `error` | the same `{"error": {code, message}}` envelope a 5xx body would carry |

## Tests

```bash
.venv/bin/python -m pytest -m "not slow"   # no models; needs Postgres for tier 2
.venv/bin/python -m pytest                 # adds real Docling, embeddings, Ollama
```

Every document the suite parses is generated by `tests/fixtures/generate.py`. Nothing is
read from the machine the tests run on.

Tests that need something you have not installed **skip rather than fail**: tier 2 is
marked `db` and probes Postgres at collection time, and the live-Ollama file is marked
`slow` + `llm` with a `skipif`. A skip says "not verified here"; an error says "broken".

The entire chat layer is testable with **no Ollama installed**. That is what invariant 9
buys: `chat/ollama_client.py` is the only module that speaks HTTP, so it is covered with
`httpx.MockTransport`, and everything else is either pure or database-only.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/setup_db.sh` | install Postgres + pgvector, create role and databases |
| `scripts/run_dev.sh` | run the API with `--workers 1` |
| `scripts/check_pgvector.py` | verify extension, column width and HNSW index |
| `scripts/warmup_models.py` | pre-download Docling and embedding models |
| `scripts/parse_local.py` | parse one file; no server, no database |
| `scripts/ingest_local.py` | full ingest of a file or directory, no HTTP |
| `scripts/reindex_document.py` | re-chunk and re-embed from existing artifacts |
| `scripts/run_ui.sh` | run the Streamlit UI on port 8501 |
| `scripts/chat_local.py` | ask a question with no server; `--no-generate` needs no Ollama |
| `scripts/calibrate_floor.py` | measure the relevance-score distributions of your corpus |

## Configuration

Every key has a working default; see `.env.example` for the full list. The ones worth
knowing:

| Variable | Default | Notes |
|---|---|---|
| `DATABASE_URL` | `…@localhost:5433/graphrag` | port 5433, not 5432 |
| `ARTIFACT_ROOT` | `<repo>/artifacts` | must be absolute |
| `MAX_UPLOAD_BYTES` | 64 MiB | enforced mid-stream, not after |
| `DOCLING_IMAGES_SCALE` | `2.0` | docling's own default of 1.0 is ~72 dpi |
| `DOCLING_TABLE_MODE` | `accurate` | TableFormer; `fast` is the alternative |
| `DOCLING_ARTIFACTS_PATH` | unset | **required for `DOCLING_OCR_LANGS` to have any effect** |
| `JOB_TIMEOUT_SECONDS` | 900 | per-job watchdog |
| `WORKER_SWEEP_SECONDS` | 20 | idle sweep interval, and the retry granularity |
| `OLLAMA_URL` | `http://localhost:11434` | not `OLLAMA_HOST`, which is the *server's* bind address |
| `CHAT_MODEL` | `llama3.2:3b` | tag the size/quant explicitly, or `:latest` wins |
| `CHAT_NUM_CTX` | 8192 | **sent on every request.** Ollama's own default is 4096 and it *truncates* an over-long prompt rather than refusing it |
| `CHAT_ABSTAIN_SCORE` | 0.55 | **provisional** — measure it with `scripts/calibrate_floor.py` |
| `CHAT_CONTEXT_CHUNKS` | 5 | not 10: on CPU each extra chunk is seconds of prompt-eval latency |
| `CHAT_KEEP_ALIVE` | `30m` | Ollama unloads after 5 min idle; not `-1`, which would pin GBs against Docling |
| `GRAPH_RAG_API_URL` | `http://127.0.0.1:8000` | read by `ui/` only. It never reads `DATABASE_URL` |

`MODEL_NAME`, `EMBED_DIM` and the chunk token budget are deliberately **not**
configurable: changing them via the environment would silently invalidate every vector
already stored.

`CHAT_MODEL` *is* a setting, and the contrast is worth stating because it looks like a
contradiction. `MODEL_NAME` is a data-integrity constant — changing it invalidates every
768-dim vector with nothing able to detect the mismatch. The generation model **persists
nothing**: it reads a prompt and returns text, so swapping it changes answer quality, not
data validity, and which tag is actually pulled is a genuine per-machine fact. The audit
trail a constant would have given for free is preserved by writing the tag to
`chat_messages.model` on every row, exactly as `document_chunks.embedding_model` does.

See [CLAUDE.md](CLAUDE.md) for the invariants and the non-obvious library behaviours
this design works around.
