# RagLLM API

A RAG (Retrieval-Augmented Generation) project that runs entirely on your own machine. You upload documents and ask questions; a local LLM answers using only those documents and cites its sources.

The goal is to learn RAG and vector databases by building the pieces by hand and measuring them. Every retrieval feature can be switched per request, every request leaves a trace, and the defaults were chosen by measuring them on an evaluation set.

This is a learning project, not a production service: there is no authentication and every port is bound to `127.0.0.1`.

This repository holds the backend, `docker-compose.yml` and the evaluation set. The web interface lives in a separate repository: [ragllm-next-web](https://github.com/IsmailTan35/ragllm-next-web).

Contents: [Quick start](#quick-start) · [Architecture](#architecture) · [Features](#features) · [Measured results](#measured-results) · [Tests](#tests) · [Changing models](#changing-models) · [Troubleshooting](#troubleshooting) · [Extending the project](#extending-the-project) · [Further documentation](#further-documentation)

> The interface, API messages, command-line output, code, comments and documentation are in English. The system is built for Turkish and English content, so some things are still Turkish: the prompts sent to the answer model (system prompt templates, query rewriting and expansion; the evaluation judge's prompts are English), the abstention sentence (`Bu bilgi yüklenen belgelerde bulunmuyor.`) and the markers written into extracted text and embedding prefixes (`Belge:`, `Başlık:`, `Konuşmacı notu:`...). The evaluation set and the sample documents are in Turkish and English.

## Quick start

### Requirements

- Windows 11 with Docker Desktop (WSL2 backend) and Docker Compose v2
- An NVIDIA graphics card with a current driver; the `ollama` and `reranker` services reserve the GPU
- About 15 GB of free disk space for images and models

Python and Node are not needed on the host. Everything runs in containers.

### Run

The interface repository must be cloned next to this one. `docker-compose.yml` builds it from `../ragllm-next-web`; if it is somewhere else, set `FRONTEND_DIR` in `.env`.

```
RagLLM/
├── ragllm-api/        (this repo: backend, docker-compose.yml, eval/)
└── ragllm-next-web/   (interface)
```

Run every command from the `ragllm-api` folder.

```powershell
Copy-Item .env.example .env
```

```powershell
docker compose up -d --build
```

Skip the copy step if `.env` already exists, otherwise your settings are overwritten.

On first start the images are built and `ollama-pull` downloads the models (`bge-m3` about 1.2 GB, `gemma3:4b` about 3.3 GB). This takes from a few minutes to half an hour depending on your connection. The backend starts without waiting for the models; uploads and questions fail until they are downloaded. Follow the progress:

```powershell
docker compose logs -f ollama-pull
```

Check that the system is ready (`embed_ready` and `llm_ready` must be `True`):

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

Then open http://localhost:3000. Stop with `docker compose down`; data and models stay in their volumes.

The command also starts the `reranker` and `qdrant` services. Both are optional. If you do not need them, stop them with `docker compose stop reranker qdrant`; retrieval works without them.

### First try

Upload the sample documents (the 10 files in `eval/docs`):

```powershell
Get-ChildItem eval\docs -File | ForEach-Object { curl.exe -s -F "files=@$($_.FullName)" http://localhost:8000/api/documents }
```

Ask a question in the interface, or try retrieval alone without the LLM:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType "application/json" -Body '{"query": "XR-2040 pil omru", "top_k": 5, "mode": "hybrid"}'
```

In the result, `vector_rank` and `keyword_rank` show which search each chunk came from; `vector_score` is cosine similarity and `keyword_score` is the `ts_rank_cd` score.

## Architecture

Diagrams, the data model and design decisions are in [docs/architecture.md](docs/architecture.md).

| Service | Role | Address |
|---|---|---|
| `frontend` | Next.js interface (separate repository) | http://localhost:3000 |
| `backend` | FastAPI: upload, processing, retrieval, chat, evaluation | http://localhost:8000 (API reference at `/docs`) |
| `postgres` | PostgreSQL 17 with pgvector; the source of truth | `127.0.0.1:5432` |
| `ollama` | Embedding model and LLM, on the GPU | `127.0.0.1:11434` |
| `ollama-pull` | One-off job that downloads the models and exits | |
| `reranker` | Optional cross-encoder (`bge-reranker-v2-m3`, text-embeddings-inference), on the GPU | `127.0.0.1:8081` |
| `qdrant` | Optional second vector store; the backend syncs it from PostgreSQL | `127.0.0.1:6333` (gRPC 6334) |

Models: `bge-m3` for embeddings (1024 dimensions) and `gemma3:4b` for answers, both served by Ollama.

**Uploading a document:** the file is written to disk and hashed (SHA-256) → text is extracted (with OCR when needed) → the text is split into chunks → chunks are embedded in batches of 16 → text, vector and full-text column are written to the `chunks` table in one transaction. Processing runs in the background; stage and percentage are visible on the document record.

**Asking a question:** query rewriting (follow-up questions only) → query expansion (optional) → embedding → vector and keyword search, merged with weighted RRF → reranker (optional) → context budget → LLM (streamed) → citation and number checks → message and trace are saved.

### Code layout

```
app/
├── main.py            builds the app; loads every module in routers/ automatically
├── config.py          settings from environment variables
├── db.py              connection pool and query helpers
├── migrate.py         migration runner (runs at startup)
├── migrations/        NNNN_name.sql files
├── routers/           endpoints: health, documents, chunks, collections, search, chat, conversations,
│                      feedback, traces, stats, settings, models, evaluation
├── rag/
│   ├── pipeline.py    RagOptions and the retrieval stages: rewrite → expand → embed → search → rerank
│   ├── retrieval.py   candidate lists (vector store + full text), weighted RRF, document filter
│   ├── expansion.py   query expansion (multi-query, HyDE)
│   ├── rerank.py      reranker stage (HTTP call to a separate service; skipped when it is down)
│   ├── prompts.py     system prompt templates, query rewriting prompt, context building
│   ├── generation.py  answer generation: context budget, citation validation, number check, follow-ups
│   └── tracing.py     trace records
├── vectorstores/      vector store interface; pgvector and Qdrant implementations; PostgreSQL → Qdrant sync
├── ingest/
│   ├── parsing.py     text extraction and OCR (PDF, DOCX, text, images); dispatch by type
│   ├── formats.py     HTML, PPTX, XLSX, CSV, EPUB, e-mail
│   ├── html_text.py   main text from HTML (drops navigation and footers)
│   ├── urlfetch.py    safe download from a URL (internal network addresses are blocked)
│   ├── chunking.py    chunking strategies: recursive, markdown, sentence, semantic
│   ├── collections.py collections
│   ├── store.py       document queries (listing, filtering, duplicate lookup)
│   └── service.py     document processing (extract → chunk → embed → store), queue and progress
├── evaluation/        metrics, rule-based checks, LLM judge, runner, comparison
└── llm/
    └── ollama.py      Ollama client (embedding, chat, model management, concurrency limit)
scripts/eval.py             retrieval and answer quality evaluation
scripts/bench_retrieval.py  compares retrieval configurations (hits, MRR, stage latency)
scripts/bench_hnsw.py       HNSW parameters: recall and latency in pgvector and Qdrant (synthetic data)
eval/                       evaluation set: 10 documents, 60 questions
tests/unit/                 unit tests (pytest; need no database or model)
tests/smoke*.py             end-to-end tests (against running services)
```

## Features

### Document processing

Endpoints and fields: [docs/api/ingestion.md](docs/api/ingestion.md).

- **Sources:** file upload (`POST /api/documents`), import from a URL (`/url`), pasted text (`/text`). File limit: 50 MB.
- **Types:** PDF, DOCX, PPTX, XLSX, CSV/TSV, HTML, EPUB, e-mail (`.eml`), Markdown, TXT and images (PNG, JPG, TIFF, BMP, WEBP).
- **Text extraction:** PDFs are read page by page; a page with fewer than 50 characters of text is rendered at 200 DPI and passed to Tesseract (`tur+eng`). Images go straight to OCR. Each PPTX slide, XLSX sheet and EPUB chapter counts as a page. Spreadsheet rows become `Header: value; Header: value` text, using the sheet's own column headers. Navigation, footers and sidebars are removed from HTML.
- **Chunking:** four strategies. `recursive` (default; about 1200 characters with 200 overlap), `markdown` (by headings), `sentence` (at sentence boundaries; does not split Turkish abbreviations), `semantic` (where the embedding similarity of consecutive sentences drops). Strategy, size, overlap and "contextual chunks" (document name and heading path are added to the embedded text) are chosen at upload. `POST /api/documents/{id}/reindex` changes them without uploading the file again.
- **Duplicate detection:** if the same content (SHA-256) was uploaded before, the existing document is returned. `on_duplicate=allow` uploads it anyway.
- **Organisation:** collections (a document belongs to one collection), tags, free-form metadata.
- **Progress:** at most 2 documents are processed at once. A failed document can be retried with `POST /api/documents/{id}/retry`.
- **Inspection:** the full extracted text, the chunk list, each chunk's character range and heading path, chunk length statistics.

### Retrieval

Endpoints and fields: [docs/api/retrieval.md](docs/api/retrieval.md). Measurements and the reasoning behind the defaults: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).

In `hybrid` mode two candidate lists are fetched, up to 30 chunks each:

- vector: the chunks with the smallest cosine distance to the question embedding (pgvector, HNSW),
- keyword: chunks containing any word of the question, ranked by `ts_rank_cd` (PostgreSQL full-text search with Turkish and English stemming).

The lists are merged with weighted **RRF** (Reciprocal Rank Fusion): a chunk's score is the sum of `weight / (rrf_k + rank)` over the lists it appears in, so raw scores never need to be put on a common scale. The defaults are `rrf_k=2`, vector weight 1.0 and keyword weight 0.3. With these values keyword search settles ties between the top two vector candidates, but a weak word match cannot displace the top vector result. The best `TOP_K` (6) chunks are kept. The `vector` and `keyword` modes use only their own list.

Optional additions, each switchable per request:

- **Short code query boost** (`code_boost`, on by default): when the query has at most three words and one of them looks like a code (`RMA-4471`), the keyword list is given more weight than the vector list.
- **Reranker** (`rerank`, off by default): re-orders the top 20 candidates with a cross-encoder.
- **Query expansion** (`query_expansion`, off by default): the LLM rewrites the question in several ways (`multi_query`) or writes a hypothetical answer (`hyde`); each query is searched separately and the lists are merged with the same RRF.
- **Qdrant** (`vector_store`): vector candidates come from Qdrant instead of pgvector. With `native_hybrid`, Qdrant does the merging itself (dense + sparse vectors).

The reranker and Qdrant are separate services. When one is down, retrieval completes without it and the trace records what happened.

The `options` object in the request body (`RagOptions`) overrides the settings for that request:

| Field | Default | Meaning |
|---|---|---|
| `mode` | `hybrid` | `hybrid`, `vector` or `keyword` |
| `top_k` | `TOP_K` (6) | number of chunks given to the model |
| `candidates` | 30 | candidates taken from each search |
| `temperature` | 0.2 | generation temperature |
| `model` | `LLM_MODEL` | answer model (must be downloaded in Ollama) |
| `document_ids` | none | restricts retrieval to these documents |
| `vector_weight`, `keyword_weight`, `rrf_k` | 1.0, 0.3, 2 | hybrid weights and the RRF constant |
| `keyword_ranker` | `ts_rank_cd` | keyword ranking: `ts_rank_cd` or `bm25` |
| `code_boost` | `true` | favour the keyword list for short code queries |
| `rerank`, `rerank_candidates` | `RERANK` (`false`), 20 | cross-encoder reranking and how many candidates it receives |
| `query_expansion`, `expansion_queries` | `"none"`, 3 | `none`, `multi_query` or `hyde`; number of generated queries |
| `vector_store`, `native_hybrid` | `VECTOR_STORE` (`pgvector`), `false` | `pgvector` or `qdrant`; Qdrant's own hybrid search |
| `ef_search` | store default | HNSW search width |

### Chat and answer generation

Endpoints and the full list of NDJSON events: [docs/api/chat.md](docs/api/chat.md).

- **Streaming** (`POST /api/chat`): the response arrives as one JSON object per line (NDJSON): `meta`, `sources`, `token`..., `done`. The `done` event carries the request's `trace_id` and the check results.
- **Query rewriting:** when the conversation has earlier messages, the LLM looks at the last ones (6 by default) and turns a question like "and what about that one?" into a standalone question. The step is skipped for the first question.
- **Prompt:** chunks are numbered and passed as context. The system prompt asks the model to use only the context, to cite sources as `[1]` and to answer in the language of the question. Templates: `default`, `concise`, `detailed`, `bullets`, `quotes`, `custom`.
- **Context budget:** history and chunks are fitted into the model's context window (`LLM_NUM_CTX`, 8192). Chunks that do not fit are reported in the `done` event. Older messages that fall outside the window are summarised by the LLM.
- **Answer checks:** when the answer is complete, `[n]` markers are extracted (`used_sources`, `invalid_citations`) and numbers and codes in the answer are checked against the chunks (`warnings`). The checks never change the answer.
- **"Not found" shortcut** (`no_answer_mode: "skip"`): when there are no chunks, or the best similarity is below the threshold, the LLM is not called.
- **Conversation operations** (`/api/conversations`): regenerate (the old answer is kept as a version), edit a message, rename, pin, archive, text search, LLM-generated titles, Markdown/JSON export, persistent per-conversation options (document or collection filter).
- **Feedback** (`/api/messages/{id}/feedback`, `/api/feedback`): like/dislike, reason tag, comment; disliked answers can be exported as JSONL in the evaluation set format.
- **Robustness:** when Ollama is unreachable or a model is missing, the `error` event carries a `code` (`ollama_unreachable`, `model_not_found`, `timeout`). When the concurrency limit is reached the request waits in a queue and receives a `queue` event. If the client disconnects, the partial answer is saved and marked as interrupted.

Limit of the number check: it only asks whether a number or code appears anywhere in the chunks. It cannot catch a correct number attached to the wrong thing.

### Runtime settings and models

- **Settings** (`/api/settings`): default `RagOptions` values, the system prompt template and generation settings are stored in the database and change without a restart. Precedence: `.env` → setting → the conversation's persistent options → `options` / `generation` in the request. `GET /api/settings/schema` lists every field with its type, limits and description; a field added to `RagOptions` appears there automatically.
- **Models** (`/api/models`): downloaded models (size, family, context window, loaded or not, approximate VRAM), download with a progress stream, delete, default chat model. The embedding model cannot be changed here.

### Tracing

Every chat request leaves a row in the `traces` table (`app/rag/tracing.py`): the question, the (rewritten) query used for retrieval, the resolved options, the model, the `message_id` of the answer, any error, the retrieved chunks (id, vector and keyword rank and score, RRF score) and the stage timings:

| Timing | What it measures |
|---|---|
| `rewrite_ms` | query rewriting (follow-up questions only) |
| `expand_ms` | query expansion (only when enabled); generated queries are in `extra.expansion` |
| `embed_ms` | question embedding (absent in `keyword` mode) |
| `search_ms` | candidate lists, merging and chunk texts; the store used is in `extra.vector_store` |
| `rerank_ms` | reranker call (only when enabled); result in `extra.rerank` |
| `first_token_ms` | from the start of the LLM request to the first token |
| `llm_ms` | from the start of the LLM request to the end of the answer |
| `total_ms` | the whole pipeline |

`GET /api/traces` returns a page, newest first. `GET /api/traces/{id}` returns one record with its chunks. `POST /api/traces/{id}/replay` re-runs a trace's question with the same or changed options. Deleting a conversation deletes its traces.

`GET /api/stats` summarises the traces: questions per day, p50/p95 of stage latencies, model usage, feedback and the "not found" rate.

### Evaluation

`eval/docs/` holds 10 sample documents and `eval/questions.jsonl` holds 60 questions, each with a reference answer and a type. Two things are measured:

- **Retrieval:** Hit@1/@3/@K, MRR, nDCG, recall on multi-document questions, a chunk-level "did the chunk with the answer arrive" metric, and stage timings (p50/p95), all broken down by question type.
- **Answer quality:** correctness against the reference answer, faithfulness to the context, accuracy of `[n]` citations, abstaining on unanswerable questions, answer language. Numbers and codes are checked by rules; a local LLM judge handles the rest.

Saved runs, comparison of two runs and experiment grids are also available through the API (`/api/evaluation`) and have their own page in the interface.

- Question format, flags, metric definitions and limits: [eval/README.md](eval/README.md)
- Endpoints: [docs/api/evaluation.md](docs/api/evaluation.md)

## Measured results

Source: [docs/evaluation-baseline.md](docs/evaluation-baseline.md) and [docs/retrieval-experiments.md](docs/retrieval-experiments.md), measured on 26 December 2026. Setup: 10 documents, 30 chunks (`CHUNK_SIZE=1200`), `bge-m3` embeddings, RTX 4070 Ti. Every row is a single run; treat differences of one or two questions as noise.

Summary:

- Retrieval is strong. The right document is in the top 3 chunks for all 52 questions that have an expected document.
- The answer model was the bottleneck. With the default `gemma3:4b`, 45 of 60 answers are correct (75%); with a larger model and the same retrieval, 56–57 of 60.
- Hybrid search was worse than vector search in the first version; weighted RRF fixed it.
- The LLM judge is reliable for correctness and unreliable for faithfulness.

### Retrieval (52 questions with an expected document, `top_k=6`)

| Mode | Hit@1 | Hit@6 | MRR | Chunk with the answer in the top 6 |
|---|---|---|---|---|
| `hybrid` (default) | 50/52 (96%) | 52/52 | 0.981 | 49/52 (94%) |
| `vector` | 49/52 | 52/52 | 0.971 | 49/52 (94%) |
| `keyword` | 35/52 | 44/52 | 0.739 | 40/52 (77%) |

A larger `top_k` helps at chunk level, not document level: in hybrid mode the chunk with the answer reaches the context in 90% / 94% / 100% of questions at `top_k` 3 / 6 / 12. Its effect on answer correctness has not been measured.

### Hybrid search, before and after (first 30 questions)

| Version | Mode | Hit@1 | Hit@6 | MRR |
|---|---|---|---|---|
| First | `hybrid` (`rrf_k=60`, weights 1:1) | 23/30 | 29/30 | 0.829 |
| First | `vector` | 27/30 | 30/30 | 0.950 |
| First | `keyword` | 19/30 | 24/30 | 0.700 |
| Current | `hybrid` (`rrf_k=2`, keyword weight 0.3) | 28/30 | 30/30 | 0.967 |
| Current | `vector` | 27/30 | 30/30 | 0.950 |

With `rrf_k=60` and equal weights, any chunk that appeared in both lists beat a chunk that was first in only one, so weak word matches pushed down the chunk that vector search had found correctly. The new weights were chosen on these 30 questions. On the 22 questions that were not used for tuning, hybrid and vector gave the same Hit@1. What is certain is that hybrid is no longer worse than vector.

### Answer quality by answer model (60 questions, same retrieval)

| Metric | `gemma3:4b` (default) | `bonsai-2:9b` | `qwen3:8b` |
|---|---|---|---|
| Correct, all questions | 45/60 (75%) | 57/60 (95%) | 56/60 (93%) |
| Correct, answerable questions | 39/52 | 49/52 | 48/52 |
| Abstains on unanswerable questions | 6/8 | 8/8 | 8/8 |
| Wrongly says "not in the documents" | 6/52 | 3/52 | 3/52 |
| Citation points to the right chunk | 30/52 | 45/52 | 47/52 |
| Context was right, answer was wrong | 10/49 | 0/49 | 1/49 |

- The small model's errors with correct context (wrong table row, an off-topic answer, an invented price) disappear with `bonsai-2:9b`.
- The errors that remain with the larger models come from retrieval: the three wrong abstentions are the three questions whose answer chunk did not make the top 6.
- The difference between the two larger models (57 vs 56) is not meaningful at this set size.
- Latency was not compared: the baseline was measured while the GPU was shared with another project.
- `gemma3:4b` stays the default. The other two models are not downloaded by `docker compose up`; pull them and select one on the Settings page or with `LLM_MODEL` to try them.

Other rule-based results for the default model: every number in every answer appears in the context (60/60), and the answer language matches the question language (58/58).

### Judge reliability

The judge (`gemma3:4b`) was checked against 71 labelled examples: 59 real answers and 12 answers with a deliberately changed number.

| Decision | Agreement | Cohen's kappa |
|---|---|---|
| Correctness (correct / not correct) | 96% | 0.92 |
| Faithfulness to the context | 71% | 0.40 |

The faithfulness decision should not be trusted: the judge accepted 5 of 16 answers with a wrong number as supported, and rejected 7 plain "not in the documents" answers. The labels were assigned by the model that maintains this project, not by a person, and the judge's verdict was visible while labelling correctness, which may inflate the 96%. Details: [docs/evaluation-baseline.md](docs/evaluation-baseline.md#judge-reliability).

### Retrieval experiments

Source: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).

Vector stores (52 questions):

| Configuration | Hit@1 | MRR | Search p50 / p95 |
|---|---|---|---|
| pgvector, hybrid | 50/52 | 0.981 | 3.0 / 5.2 ms |
| Qdrant, hybrid (RRF in the application) | 50/52 | 0.981 | 4.3 / 6.1 ms |
| Qdrant, native hybrid | 43/52 | 0.901 | 5.7 / 8.0 ms |

- Both stores return the same ranking. Qdrant's own hybrid is worse because its server-side RRF is unweighted.
- Qdrant first measured about 45 ms slower. The cause was on the client side: Qdrant writes a gzip response in two segments and the client waited on TCP delayed ACK. The client now asks for an uncompressed response.
- HNSW on 10,000 synthetic vectors (`scripts/bench_hnsw.py`): a full scan in pgvector takes 24 ms; with `m=16`, `ef_search=40` recall is 1.000 at about 0.9 ms. Qdrant with the same parameters: recall 0.999 at about 2.2 ms. On the 30-chunk evaluation set `ef_search` changes nothing.

Reranker and query expansion. These rows were measured before the benchmark script was fixed to count multi-document questions the way `scripts/eval.py` does, so the absolute numbers are about 6 questions lower than the tables above (hybrid shows 44/52 here and 50/52 there). The differences between rows are valid.

| Configuration (52 questions, K=6) | Hit@1 | MRR | Added latency (p50) |
|---|---|---|---|
| `vector` | 43/52 | 0.913 | - |
| `hybrid` (default) | 44/52 | 0.920 | - |
| `hybrid` + reranker (10 / 20 / 30 candidates) | 46/52 | 0.939 | 50 / 74 / 92 ms |
| `vector` + `multi_query` | 38/52 | 0.859 | ~600 ms |
| `vector` + `hyde` | 43/52 | 0.913 | ~1200 ms |

- **Reranker:** +2 questions at Hit@1; the number of candidates made no difference on this set. It needs about 1.6 GB of VRAM and was not usable on CPU, so it is off by default.
- **Query expansion:** `multi_query` hurt on this set and `hyde` was neutral. Both add one LLM call per question. Off by default.
- **BM25** brought no clear gain over `ts_rank_cd` and its query is about 3 times slower.

### Not measured

- The effect of the reranker, query expansion, `top_k` and the chunking strategy on **answer** correctness (only retrieval metrics exist).
- The spread of repeated runs of the same configuration.
- A different embedding model.
- The effect of `code_boost` on the evaluation set as a separate experiment.

### Re-running the measurements

The sample documents must be uploaded (see [First try](#first-try)). First make PowerShell send UTF-8 to Docker; without this line Windows PowerShell 5.1 sends Turkish letters as `?`:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

Retrieval only (the LLM is not called):

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

Add `--answers` to measure answer quality as well. The baseline run (60 questions with the judge) took about 30 minutes on this machine:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --answers
```

Useful flags: `--mode {hybrid,vector,keyword}`, `--top-k N`, `--option rerank=true` for any `RagOptions` field, `--grid mode=hybrid,vector --grid top_k=3,6` for an experiment grid, `--scope` to restrict retrieval to the evaluation documents (needed when other documents are in the database), `--save` to store the results. The exact commands behind the baseline are at the end of [docs/evaluation-baseline.md](docs/evaluation-baseline.md).

## Tests

Tests run inside the backend image; Python is not needed on the host.

Unit tests and lint (need no database, Ollama or GPU; also run by GitHub Actions on every push and pull request, see `.github/workflows/ci.yml`):

```powershell
powershell -ExecutionPolicy Bypass -File tests\unit.ps1
```

End-to-end smoke test (the services must be running; it deletes the documents and conversations it creates and restarts the backend once):

```powershell
powershell -ExecutionPolicy Bypass -File tests\smoke.ps1
```

End-to-end checks for chat (makes real LLM calls and takes a few minutes; deletes the conversations it opens and restores the settings it changes):

```powershell
docker compose run --rm --no-deps -T -e API_URL=http://backend:8000 -v "${PWD}\tests:/tests" backend python /tests/smoke_chat.py
```

The other areas have their own scripts that read the target address from `API_URL`: `tests/smoke_ingestion.py`, `tests/smoke_retrieval.py` (also exercises the reranker and Qdrant when they are up) and `tests/smoke_evaluation.py`. Each script states at the top what it uploads and what it deletes.

## Changing models

Models are selected in `.env`.

### Answer model

Change `LLM_MODEL`, then:

```powershell
docker compose up -d
```

The new model is downloaded. The database is not affected.

It can also be changed without a restart: `POST /api/models/pull` downloads a model and `PUT /api/models/default` makes it the default (the setting is stored in the database and takes precedence over `LLM_MODEL`). For a single request, `options.model` is enough. The `llm_model` and `llm_ready` fields of `GET /api/health` only reflect `LLM_MODEL`.

If the model does not fit in VRAM, Ollama moves part of it to the CPU and answers become very slow.

### Embedding model

Vectors from different models cannot be compared, and the vector dimension is part of the table schema. When `EMBED_MODEL` changes, set `EMBED_DIM` to the new model's dimension, reset the database and upload the documents again.

To delete only the database and the uploaded files (downloaded models are kept):

```powershell
docker compose down
```

```powershell
docker volume rm ragllm_pgdata ragllm_uploads
```

```powershell
docker compose up -d
```

`docker compose down -v` also works but deletes the models too. Both ways permanently delete the documents and the chat history.

If you use Qdrant, rebuild its collection as well (`POST /api/vector-stores/qdrant/rebuild`); the existing collection keeps the old vector dimension.

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `ollama` does not start, `could not select device driver "nvidia"` | Docker cannot see the GPU. Check the NVIDIA driver and the WSL2 backend. To try without a GPU, remove the `deploy:` block of the `ollama` service in `docker-compose.yml` (much slower). The `reranker` service also reserves the GPU; do not start it if you do not need it. |
| Answers are very slow | Check `docker compose exec ollama ollama ps` to see whether the model runs on the GPU or the CPU. Choose a smaller model if VRAM is short. |
| `model "..." not found` | The download has not finished or failed. See `docker compose logs ollama-pull`; run `docker compose up -d ollama-pull` if needed. |
| `port is already allocated` | Change the relevant `*_PORT` value in `.env`. If `BACKEND_PORT` changes, the interface needs `docker compose up -d --build`. |
| A document is in the `failed` state | The error text is on the document record (`GET /api/documents`). See `docker compose logs backend` for details. |
| Embedding dimension does not match `EMBED_DIM` | `EMBED_DIM` is wrong; fix it and reset the database (see [Changing models](#changing-models)). |
| The same chunk appears twice in results | The same file was uploaded twice with `on_duplicate=allow`; delete one. Documents with the same `content_hash` are duplicates. |
| OCR output is garbled | The scan resolution may be low or the page skewed. If a PDF page has a (broken) text layer longer than 50 characters, OCR does not run at all. |
| Code changes have no effect | Code is copied into the image: `docker compose up -d --build`. |
| A new endpoint returns 404 | The router module may have failed to import. Check `router_errors` in `GET /api/health` and `docker compose logs backend`. |
| The backend does not start after a migration error | Only the failing migration is rolled back. Fix the file and run `docker compose up -d --build backend`. |
| Changed `POSTGRES_PASSWORD`, cannot connect | The password is applied only when the volume is first created; reset the database. |
| `rerank=true` changes nothing | The reranker service may be down; retrieval completes without it. Check `extra.rerank` in the trace or `reranker.available` in `GET /api/search/config`. |
| Docker memory keeps growing during long runs | Ollama's runner keeps a prompt cache in host RAM. It is capped at 512 MB here through `OLLAMA_CACHE_RAM_MB` in `.env`. |

## Extending the project

Rule: **add a new file, and add at most one line to a shared file.**

### New endpoint

Create a file under `app/routers/`. Do not touch `app/main.py`; every module in the folder is loaded automatically.

```python
# app/routers/counts.py
from fastapi import APIRouter

from .. import db

router = APIRouter(prefix="/api/counts", tags=["counts"])


@router.get("")
async def counts():
    return await db.fetch_one("SELECT count(*) AS documents FROM documents")
```

- The module must define an `APIRouter` named `router`. Optional `async def startup()` and `async def shutdown()` functions are called at startup and shutdown, after the database pool is open and migrations are applied.
- Modules whose name starts with `_` are not loaded (use them for helpers).
- If a module fails to import, the API still starts; the error is logged and shown in `router_errors` of `GET /api/health`.
- Do not remove fields from existing endpoints or change their meaning. Adding fields is fine.

### Database change

Add a file named `NNNN_name.sql` under `app/migrations/` (four digits, lower case and underscores). Files are applied at startup in number order, each in its own transaction and only once; applied files are recorded in `schema_migrations`.

Number ranges are reserved per area to avoid clashes. If two files use the same number, the application does not start.

| Range | Area |
|---|---|
| 0001–0009 | skeleton |
| 0010–0019 | retrieval |
| 0020–0029 | document processing |
| 0030–0039 | evaluation |
| 0040–0049 | chat / product |
| 0050+ | general |

- Do not edit an applied file; add a new one. An edited file logs a warning at startup and is not run again.
- Write files so they can be re-run (`CREATE TABLE IF NOT EXISTS`, `ADD COLUMN IF NOT EXISTS`) and never delete existing data.
- The order is not "everything above the last applied number": if `0020` is applied and `0012` is added later, `0012` is applied too. Do not depend on another area's migration.
- A migration normally stays in its own area's range. `0043_default_collection_english.sql` is the exception: it renames the default collection (created by `0020_ingestion.sql`) from "Varsayılan" to "Default" and was numbered with the change that made the interface English.
- Use the `__EMBED_DIM__` placeholder for the vector dimension. `CREATE INDEX CONCURRENTLY` cannot be used because it does not run inside a transaction.

### New pipeline stage

1. In a new file under `app/rag/`, write `async def stage(ctx: RagContext) -> None`. A stage reads and changes `ctx.query`, `ctx.queries` and `ctx.hits`, and returns without doing anything when its own option is off.
2. Measure its time with `with ctx.trace.span("name"):` (written to the trace as `name_ms`) and put extra data in `ctx.trace.extra["name"]`. Numeric fields you add to chunks (such as `rerank_score`) are written to the trace automatically. No migration is needed.
3. Add the function at the right position in `RETRIEVAL_STAGES` in `app/rag/pipeline.py`. The list runs the same way in chat, in `POST /api/search` and in the evaluation script, so the new stage can be measured at once.
4. If a new setting is needed, add a field to `RagOptions` whose default keeps the old behaviour. The field is then accepted in `options` of `POST /api/chat`, written to the trace and listed in the settings schema.

Measure every new feature before and after with the evaluation script and record the result under `docs/`. After a change, `tests\unit.ps1` and `tests\smoke.ps1` must pass.

## Further documentation

- [docs/architecture.md](docs/architecture.md): architecture, data model, design decisions
- [docs/api/](docs/api/): endpoint reference for ingestion, retrieval, chat and evaluation
- [docs/retrieval-experiments.md](docs/retrieval-experiments.md): retrieval experiments and why the defaults are what they are
- [docs/evaluation-baseline.md](docs/evaluation-baseline.md): baseline, answer model comparison, judge reliability
- [eval/README.md](eval/README.md): evaluation set format and metric definitions
