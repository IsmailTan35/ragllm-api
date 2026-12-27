# Architecture

This document describes RagLLM's components, data model, pipeline stages and design decisions. Each section points to the relevant source file. Measurement results are not repeated here: [evaluation-baseline.md](evaluation-baseline.md) and [retrieval-experiments.md](retrieval-experiments.md).

Contents: [Components](#components) · [Document upload](#document-upload-sequence) · [Question answering](#question-answering-sequence) · [Data model](#data-model) · [Pipeline stages](#pipeline-stages) · [Design decisions](#design-decisions-and-trade-offs) · [Known limitations](#known-limitations)

## Components

```mermaid
flowchart LR
    browser["Browser<br/>(Next.js UI)"]
    subgraph compose["docker compose (ports on 127.0.0.1 only)"]
        frontend["frontend<br/>Next.js, :3000"]
        backend["backend<br/>FastAPI, :8000"]
        postgres[("postgres<br/>PostgreSQL 17 + pgvector")]
        ollama["ollama<br/>bge-m3, gemma3:4b (GPU)"]
        reranker["reranker (optional)<br/>TEI, bge-reranker-v2-m3 (GPU)"]
        qdrant[("qdrant (optional)<br/>second vector store")]
        uploads[/"uploads volume<br/>original files"/]
    end
    browser -- "page and JS" --> frontend
    browser -- "REST + NDJSON" --> backend
    backend -- "SQL, LISTEN/NOTIFY" --> postgres
    backend -- "embedding, chat" --> ollama
    backend -. "POST /rerank" .-> reranker
    backend -. "search, sync" .-> qdrant
    backend --> uploads
```

- **frontend** only serves the pages. The browser calls the API directly at `http://localhost:8000`; there is no proxy or server-side data layer in between. The backend opens CORS for `http://localhost:${FRONTEND_PORT}` (`docker-compose.yml`).
- **backend** is a single process (`uvicorn app.main:app`). Document processing, Qdrant sync and evaluation runs do not run in a separate worker process, but as asyncio tasks inside this process.
- **postgres** is the source of truth: documents, chunks, vectors, the full-text index, conversations, traces, settings and evaluation results are here.
- **ollama** serves two models: embedding (`bge-m3`, 1024 dimensions) and answer (`gemma3:4b`). The `ollama-pull` service downloads the models once and exits.
- **reranker** and **qdrant** are optional. In Compose, `backend` is not tied to them with `depends_on`; when they are off, retrieval completes without them.

### Startup sequence

`lifespan` in `app/main.py`:

1. The connection pool is opened (`app/db.py`).
2. The migrations are applied (`app/migrate.py`). If there is an error, startup stops.
3. The `startup()` function of every module under `app/routers/` is called:
   - `documents`: creates the upload folder, marks documents with a stale heartbeat as failed, starts the task that scans for interrupted jobs.
   - `search`: starts the Qdrant sync task.
   - `evaluation`: starts the evaluation queue.

Router modules are loaded automatically from the folder. A module that cannot be imported does not bring the API down; the error appears in the `router_errors` field of the `GET /api/health` response.

## Document upload sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as routers/documents.py
    participant S as ingest/service.py
    participant O as Ollama (bge-m3)
    participant P as PostgreSQL
    participant Q as Qdrant (optional)

    C->>R: POST /api/documents (file, chunking settings)
    R->>R: Write the file to disk, compute SHA-256, check the size
    R->>P: Is there a processing/ready document with the same hash?
    alt duplicate and on_duplicate=return
        R-->>C: 202, existing document (duplicate: true)
    else new document
        R->>P: INSERT documents (status=processing, stage=queued)
        R->>S: schedule() → asyncio task
        R-->>C: 202, document record
    end
    Note over S: At most INGEST_CONCURRENCY (2) documents at the same time
    S->>S: Text extraction and OCR (separate thread)
    S->>S: Normalize, chunk
    loop batches of 16
        S->>O: POST /api/embed
        O-->>S: vectors
    end
    S->>P: Single transaction: delete old chunks, write document_pages + chunks, status=ready
    P-->>S: NOTIFY chunks_changed (trigger)
    S->>Q: reconcile(): write missing points, delete extra ones
    C->>R: GET /api/documents/{id} (stage, progress are polled)
```

Notes:

- There are three inputs and all of them land in the same registration (`_register`): file (`POST /api/documents`), URL (`POST /api/documents/url`), pasted text (`POST /api/documents/text`). URL and text are first written to disk as a file. This way re-indexing works from the same file for every source type.
- Progress is kept in memory and written to the `documents` row as it changes (`stage`, `progress`, `stage_detail`); even if it does not change, `heartbeat_at` is refreshed every 10 seconds. If the heartbeat is older than 90 seconds, the document is considered interrupted.
- The write is a single transaction. During re-indexing the old chunks stay in place until the new ones are ready; retrieval does not see empty or mixed chunks. If re-indexing fails, the old chunks stay, the document remains `ready` and the error is written to the `reindex_error` field.
- If the embedding dimension does not match `EMBED_DIM`, `app/llm/ollama.py` raises an explicit error.

## Question answering sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as routers/chat.py
    participant J as _chat_service.py (ChatJob)
    participant G as rag/generation.py
    participant L as rag/pipeline.py
    participant O as Ollama
    participant P as PostgreSQL

    C->>R: POST /api/chat {message, conversation_id?, options?, generation?}
    R->>P: Resolve the setting layers, open or load the conversation, read the latest messages
    R->>P: INSERT messages (role=user)
    R->>J: stream(job) → generation in a separate task, events in a queue
    J-->>C: meta {conversation_id, user_message_id}
    J->>G: GenerationRun.events()
    G->>L: run_retrieval(ctx)
    opt the conversation has an earlier message
        L->>O: Rewrite the query (LLM)
    end
    opt query_expansion ≠ none
        L->>O: Extra queries or a hypothetical answer (LLM)
    end
    L->>O: Query embedding (skipped in keyword mode)
    par candidate lists
        L->>P: Vector candidates (pgvector or Qdrant)
    and
        L->>P: Keyword candidates (tsvector)
    end
    L->>L: Fuse with weighted RRF
    L->>P: Text and document name of the selected chunks
    opt rerank is on and the service is up
        L->>L: Reorder with the cross-encoder
    end
    G->>G: Context budget: fit the history and the chunks into the window
    G-->>C: sources {sources[], query}
    opt concurrent generation limit is full
        G-->>C: queue {position}
    end
    G->>O: POST /api/chat (stream)
    loop each token
        O-->>G: token
        G-->>C: token {text}
    end
    G->>G: finalize(): extract the [n] citations, check numbers and codes
    J->>P: INSERT messages (assistant) + INSERT traces
    J-->>C: done {trace_id, message_id, used_sources, invalid_citations, warnings, ...}
    J->>P: Update the summary of old messages if needed (after the stream)
```

Notes:

- The response is NDJSON (`application/x-ndjson`): each line is one event. The mandatory order is `meta`, `sources`, `token`..., `done`. Optional events: `queue`, `followups`, `title`, `error`. Full list: [api/chat.md](api/chat.md).
- The same `ChatJob` runs in four places: new question, regeneration, message editing and trace replay (`POST /api/traces/{id}/replay`). In a replay no message is added to the conversation; only a new trace is saved.
- Generation is in an asyncio task separate from the HTTP request. If the client drops the connection, the task is cancelled, the text up to that point is saved with the mark `interrupted: "client_disconnected"` and the trace is still written.
- `POST /api/search` runs the same retrieval stages without the LLM (`pipeline.search`). The evaluation scripts also use this entry point.

## Data model

The schema is in the `app/migrations/*.sql` files. The files are applied at startup in number order, each in its own transaction and once; the applied ones are kept in the `schema_migrations` table.

```mermaid
erDiagram
    collections ||--o{ documents : "collection_id"
    documents ||--o{ chunks : "document_id (CASCADE)"
    documents ||--o{ document_pages : "document_id (CASCADE)"
    chunks ||--o| vector_sync_dirty : "chunk_id (no FK)"
    conversations ||--o{ messages : "conversation_id (CASCADE)"
    conversations ||--o{ traces : "conversation_id (CASCADE)"
    messages ||--o{ message_versions : "message_id (CASCADE)"
    messages ||--o| feedback : "message_id (CASCADE, unique)"
    messages ||--o| traces : "message_id (SET NULL)"
    traces ||--o{ feedback : "trace_id (SET NULL)"
    eval_datasets ||--o{ eval_questions : "dataset_id (CASCADE)"
    eval_datasets ||--o{ eval_runs : "dataset_id (SET NULL)"
    eval_datasets ||--o{ eval_experiments : "dataset_id (SET NULL)"
    eval_experiments ||--o{ eval_runs : "experiment_id (CASCADE)"
    eval_runs ||--o{ eval_results : "run_id (CASCADE)"

    documents {
        uuid id PK
        text filename
        text stored_path
        text status "processing | ready | failed"
        text stage "queued ... done | failed"
        text content_hash "SHA-256"
        uuid collection_id FK
        text source_type "file | url | text"
        text_array tags
        jsonb chunking "strategy, size, overlap"
    }
    chunks {
        bigserial id PK
        uuid document_id FK
        int idx
        int page
        text content
        vector embedding "EMBED_DIM dimensions, HNSW cosine"
        tsvector tsv "generated column, GIN"
        text_array heading_path
        int char_start
        int char_end
    }
    document_pages {
        uuid document_id PK
        int idx PK
        int page
        int char_start
        text content
    }
    messages {
        bigserial id PK
        uuid conversation_id FK
        text role "user | assistant"
        text content
        jsonb sources
        jsonb meta "trace_id, warnings, citations"
    }
    traces {
        uuid id PK
        uuid conversation_id FK
        bigint message_id FK
        text question
        text rewritten_query
        jsonb options "resolved RagOptions"
        jsonb timings "stage timings (ms)"
        jsonb hits "chunk ids and scores"
        jsonb extra "extra data of the stages"
    }
```

The tables by area:

| Table | Migration | Content |
|---|---|---|
| `documents` | 0001, 0020 | Document record, processing status and stage, content hash, collection, tags, the chunking settings used |
| `chunks` | 0001, 0020 | Chunk text, vector, full-text column, heading path, character range in the document's full text |
| `document_pages` | 0020 | Extracted and normalized page texts (for the chunk browser and re-indexing) |
| `collections` | 0020, 0043 | Document groups; a document is in a single collection. The id of the default collection is fixed. 0043 renames the default collection from "Varsayılan" to "Default" (only if the name was not edited) |
| `vector_sync_dirty` | 0010 | Ids of chunks updated in place (for Qdrant sync) |
| `conversations` | 0001, 0041 | Title, pinning, archive, persistent options, summary of old messages |
| `messages` | 0001, 0041 | User and assistant messages; on the assistant message, the source list and the check results |
| `message_versions` | 0041 | Old versions of regenerated answers |
| `feedback` | 0042 | One feedback per message: like/dislike, reason, comment |
| `traces` | 0002 | The trace of every chat request |
| `app_settings` | 0040 | Runtime settings: the `rag`, `generation`, `server` sections, each a single row |
| `eval_datasets`, `eval_questions` | 0030 | Imported question sets |
| `eval_runs`, `eval_results` | 0030 | Runs, aggregate metrics and per-question results |
| `eval_experiments` | 0030 | Experiment grids; each configuration is an `eval_runs` row |

Details:

- The dimension of the `chunks.embedding` column comes from the `__EMBED_DIM__` placeholder in the migration. Because the dimension is written into the schema, the database must be reset when the embedding model changes.
- `chunks.tsv` is a generated column: `to_tsvector('turkish', content) || to_tsvector('english', content)`. A chunk is indexed with the stems of both languages together; no language detection is done.
- `traces.timings`, `traces.extra` and `messages.meta` are JSONB. Adding a new stage to the pipeline does not require a migration; a new key is written.
- `traces.hits` does not store the chunk text; it only keeps the id, rank and scores. If the document is deleted, the chunk text in the trace can no longer be read.
- `eval_results.question_data` stores the full state of the question at the time of the run. The run stays readable even if the dataset is deleted.

## Pipeline stages

The retrieval stages are the `RETRIEVAL_STAGES` list in `app/rag/pipeline.py`. Each stage has the signature `async def stage(ctx: RagContext) -> None`, reads and writes the fields on `ctx`, and does nothing if its own option is off. Timings are measured with `ctx.trace.span("name")`.

| Order | Stage | File | What it does | Why it exists |
|---|---|---|---|---|
| 1 | `rewrite_query` | `pipeline.py` | If the conversation has an earlier message, the LLM turns the last question into a retrieval query that can be understood on its own | A follow-up question such as "Peki ya o?" ("And what about that one?") cannot be searched for on its own |
| 2 | `expand_query` | `expansion.py` | `multi_query`: rewrites the question in several forms. `hyde`: writes a hypothetical answer | Widens the candidate set when the user's words do not overlap with those in the document. Off by default |
| 3 | `embed_query` | `pipeline.py` | Turns all the queries that will go into vector search into embeddings in a single call. Skipped in `keyword` mode | Embedding time is measured separately from retrieval |
| 4 | `retrieve` | `retrieval.py` | For each query, fetches the vector and keyword candidate lists concurrently, fuses them with weighted RRF, reads the chunk texts | The actual retrieval |
| 5 | `rerank` | `rerank.py` | Scores the first `rerank_candidates` chunks with the cross-encoder; the first `top_k` remain | The embedding encodes the question and the chunk separately; the cross-encoder reads the two together. Off by default |

The part that goes to the LLM is `GenerationRun` in `app/rag/generation.py`:

| Step | What it does | Why it exists |
|---|---|---|
| Context budget | Reduces the history to at most 30% of the window (dropping from the oldest message onwards), fits the chunks in order. Starting from the first chunk that does not fit, all are dropped | If `num_ctx` is exceeded, Ollama silently truncates the prompt. No chunk is picked out of the middle; the source numbers do not shift |
| "Not found" shortcut | If `no_answer_mode: "skip"`, the LLM is not called when there is no chunk or when the best vector similarity is below the threshold | Skips the LLM call and the risk of fabrication. Default `llm` (off) |
| Generation queue | At most `max_concurrent_generations` (2) generations run at the same time; the rest go into the queue | On a single GPU, concurrent generations slow each other down |
| Streaming and timeout | Tokens are forwarded as they arrive; if `generation_timeout_s` (180) is exceeded, it is cut off and the partial answer is saved | A stuck generation does not keep the connection open |
| Citation validation | Extracts the `[1]`, `[1, 2]`, `[1-3]` markers in the answer; reports numbers that do not exist as `invalid_citations` | The model may write a source number that does not exist |
| Numeric check | Looks for the numbers and codes in the answer in the retrieved chunks and in the question; those that do not appear become warnings | A small model may carry numbers over wrongly |
| Follow-up questions | Optional extra LLM call | Off by default |

The prompt is built in `app/rag/prompts.py`: the system prompt, the summary of old messages if there is one, the history, then the numbered context and the question in a single user message. The prompts of the answer pipeline (system prompt templates, reminders, query rewriting and expansion, summary, title and follow-up prompts, the `Bağlam:` / `Soru:` labels around the context) are written in Turkish, and the abstention sentence the model is told to use is `Bu bilgi yüklenen belgelerde bulunmuyor.`; the template titles and descriptions shown in the interface are English, and so are the evaluation judge's prompts (`app/evaluation/judge.py`). The language and number reminders are added right after the question. According to the comment in the code, the reason is that the small model does not apply a rule in the system prompt after a long context, and answers an English question in Turkish when given Turkish context.

### Option layers

For a request, the effective value is determined in this order; a later one overrides the earlier one (`app/routers/_settings_store.py`):

1. The model's default (`RagOptions`, `GenerationOptions`)
2. `.env` (`TOP_K`, `LLM_MODEL`, `LLM_NUM_CTX`)
3. Runtime setting (`app_settings` table, `PUT /api/settings`)
4. The conversation's persistent options (`conversations.options`)
5. `options` and `generation` in the request (only the fields that are given explicitly)

The resolved options are written to the trace. In a trace replay, the base is not today's settings but the options recorded in the trace.

## Design decisions and trade-offs

### PostgreSQL as the source of truth, Qdrant as a second store

The `VectorStore` interface in `app/vectorstores/base.py` answers a single question: "which chunk ids are the closest to this vector?" The chunk text and the document information are always read from PostgreSQL. No text is written to Qdrant; each point carries the `chunks.id` id, the dense vector, the BM25-weighted sparse vector and the `document_id` value for the document filter.

Sync (`app/vectorstores/sync.py`, migration `0010_vector_sync.sql`):

1. The trigger on `chunks` sends a `NOTIFY` to the `chunks_changed` channel on every INSERT, UPDATE, DELETE and TRUNCATE statement. The trigger is per statement, not per row: an upload of 1000 chunks produces a single notification.
2. The ids of rows whose content, vector or document changes in place are written to the `vector_sync_dirty` table. Added and deleted chunks are not written there because they are found by comparing ids.
3. The backend listens on the channel. When a notification arrives it waits 0.3 seconds (to collect ones that arrive in quick succession), then `reconcile()` runs: those that are in PostgreSQL but not in Qdrant, and those marked dirty, are written; those that are in Qdrant but not in PostgreSQL are deleted.
4. If a notification is missed (a change made while the backend is down), the comparison is done again at startup and every 60 seconds. If Qdrant cannot be reached, it is retried every 15 seconds.
5. A PostgreSQL advisory lock is used so that multiple backends connected to the same database do not sync at the same time.

Why this way:

- The document processing code does not know about Qdrant. Adding or removing a second store does not change the upload path.
- The embedding is not recomputed; the vector in PostgreSQL is copied. Qdrant can be deleted and rebuilt from scratch with `POST /api/vector-stores/qdrant/rebuild`.
- If Qdrant returns an error, retrieval completes with pgvector and the state is written to the trace (`extra.vector_store.used`, `error`).

The cost:

- The sync is eventually consistent. Between the moment the upload finishes and the moment Qdrant is updated, a search made through Qdrant does not see the new chunks.
- Every time `reconcile()` runs it reads all the ids on both sides. At this scale (tens or hundreds of chunks) this is not a problem; with millions of chunks a method based on a change log is needed.
- A chunk that is left in Qdrant but has been deleted from PostgreSQL can get into the search result. For this reason retrieval reads the text for `top_k + 10` candidates and drops those that are not in PostgreSQL.
- Keeping two stores consistent has an operational burden. At this size no speed or hit gain from Qdrant was measured (the comparison scripts are ready, there is no result: [retrieval-experiments.md](retrieval-experiments.md), section 6).

Qdrant also has its own hybrid search (`native_hybrid`): the dense and sparse prefetches are fused with RRF on the server. The terms of the sparse vector are the stems in PostgreSQL's `tsv` column (`app/vectorstores/sparse.py`); the two stores use the same vocabulary.

### Weighted RRF

In hybrid mode two ranked lists are fused (`retrieval.fuse`):

```
score(chunk) = Σ weight / (rrf_k + rank in the list)
```

Defaults: `rrf_k=2`, `vector_weight=1.0`, `keyword_weight=0.3`. RRF looks at ranks, not at raw scores; there is no need to bring the scales of cosine similarity and the `ts_rank_cd` score into line.

What these values mean:

- The chunk that is 1st in vector gets `1/3 = 0.333`.
- The chunk that is 2nd in vector and 1st in keyword gets `1/4 + 0.3/3 = 0.350` and moves ahead.
- The chunk that is 3rd in vector and 1st in keyword gets `1/5 + 0.3/3 = 0.300` and cannot move ahead.

In other words, keyword search only acts as a judge between the top two vector candidates. In the first version the values were `rrf_k=60` and equal weights. With that setting every chunk that appeared in both lists beat the chunk that was first in a single list, and weak word matches pushed down the chunk that vector search had found correctly. Grid search and question-by-question analysis: [retrieval-experiments.md](retrieval-experiments.md), sections 1 and 2.

The fusion is in Python, not in SQL. The reason is that multiple queries (query expansion) and the second store can go through the same function. The cost is that hybrid retrieval is three queries instead of one: vector candidates, keyword candidates (the first two concurrent) and chunk texts.

The keyword side:

- The query words are joined with OR. In a natural-language question, all the words are not expected to appear in the same chunk.
- A word that is a stop word in either the Turkish or the English dictionary is dropped. Otherwise "ve" and "bir" count as ordinary words in the English dictionary, and "the" and "and" in the Turkish dictionary, and they match almost every chunk.
- Ranking is `ts_rank_cd` by default. `keyword_ranker: "bm25"` computes BM25 inside SQL over the same stems (k1=1.2, b=0.75; the average chunk length is fixed at 150 stems).

### Keyword boost for short code queries (`code_boost`)

If the query has at most three words and contains a code-like token (`RMA-4471`, `ERR-7Q42`, `XR2040`, `v2.3.1`), the weight of the keyword list in hybrid mode becomes `max(keyword_weight, 1.5 × vector_weight)` (`retrieval.is_code_query`, `CODE_KEYWORD_WEIGHT`).

Reasoning: when searching for an exact code, an exact match is more reliable than semantic similarity. With the default weights, the first keyword result cannot move ahead if it is below 3rd place in vector. With the boost, the chunk that is 1st in keyword gets `1.5/3 = 0.5` on its own and beats the chunk that is 1st in vector and does not appear in the keyword list (`0.333`).

Its limits:

- It only works on short queries. A natural-language question that contains a code, such as "XR-2040'ın pilleri kaç ay dayanır?" ("How many months do the XR-2040's batteries last?"), is searched with the normal weights.
- It is not applied when `native_hybrid` is on.
- When it is applied, `extra.vector_store.code_boost: true` is written to the trace. It is turned off with `options.code_boost: false`.
- The behaviour is tested with a unit test (`tests/unit/test_retrieval_code_query.py`). Its effect on the evaluation set was not measured separately: only one of the 60 questions has three words.
- The pattern does not recognise codes whose first part is letters only and whose second part starts with a letter (`MK-DIN35`, `MK-XR2040-G`). `XR-2040` and `GW-500` are recognised.

### The reranker is optional

The reranker is a separate service (Hugging Face text-embeddings-inference, `BAAI/bge-reranker-v2-m3`) and the backend reaches it over HTTP. The model is not loaded into the backend process; the backend image carries no GPU library.

- When it is on, retrieval fetches `max(top_k, rerank_candidates)` chunks, the reranker scores them, and the first `top_k` remain.
- If the service cannot be reached, retrieval continues with its own order and `extra.rerank = {"applied": false, "error": "..."}` is written to the trace. After a connection error it is not retried for 10 seconds; not every request waits for the connection timeout.
- It is off by default (`RERANK=false`). It gave the best retrieval result in the measurements, but it needs about 1.6 GB of VRAM, and in the worst case, where desktop applications are using VRAM, it exceeds 12 GB together with the LLM. Numbers and reasoning: [retrieval-experiments.md](retrieval-experiments.md), section 4.
- The reranker cannot bring back a chunk that is not in the candidate set.

### Chunking strategies

There are four strategies (`app/ingest/chunking.py`). The strategy, size and overlap are chosen at upload and stored on the document (`documents.chunking`).

| Strategy | How it splits | When |
|---|---|---|
| `recursive` (default) | Fixed size (1200 characters). Paragraph, line, sentence and word boundaries are tried in that order. Neighbouring chunks overlap by up to 200 characters | Text whose structure is unknown |
| `markdown` | By headings. A section that exceeds the size is split internally with `recursive`. A heading with no body is merged with the next section | Documents that have headings (Markdown, DOCX, HTML) |
| `sentence` | At sentence boundaries; sentences are merged up to the size limit. Turkish abbreviations and ordinal numbers ("3. madde", "article 3") are not counted as the end of a sentence | Text that should not be split in the middle of a sentence |
| `semantic` | Where the embedding similarity of consecutive two-sentence groups drops. If no threshold is given, the bottom 30% of the document's own similarities is the split point | Text where topic changes are not marked with a heading. Requires extra embedding calls at upload |

Common rules:

- No strategy crosses a page boundary. Each chunk has a single page number; source display uses this number. The cost is that a sentence split at the end of a page falls into two chunks.
- Each chunk is a contiguous substring of the page text. `char_start` and `char_end` give the range in the document's full text; the UI can highlight the chunk inside the text.
- The heading path (`heading_path`) is stored on every chunk. The DOCX parser and the parsers in `app/ingest/formats.py` (HTML, PPTX, XLSX, CSV, EPUB, email) write the headings into the text with `#`; the path is derived from this.
- If "contextual chunk" (`contextual`) is on, the chunk is sent to embedding with the document name and the heading path prepended (as `Belge: …` and `Başlık: …` lines; these markers are Turkish). The stored text does not change.
- `POST /api/documents/{id}/reindex` processes the document from its stored file with new settings; there is no need to upload the file again.

The effect of the strategies on retrieval and answer quality was not measured. The baseline was taken only with `recursive`, 1200/200.

### Duplicate detection

The SHA-256 hash of the uploaded file's bytes is written to the `documents.content_hash` column. If there is a document with the same hash in the `processing` or `ready` state, no new document is created; the existing one is returned with `duplicate: true` and the uploaded file is deleted. `on_duplicate=allow` skips this.

- Failed documents are not counted as duplicates; the same file can be uploaded again.
- The comparison is at byte level. The same text in another format (PDF and DOCX) or with a single character changed is not counted as a duplicate.
- There is no uniqueness constraint in the database (there is only an index on `content_hash`). The check is in the application layer; two concurrent uploads of the same file may both be saved.
- Why detection matters: if the same document is uploaded twice, the same chunk appears twice in the search results and half of the `top_k` chunks that go to the model are repeats.

### SSRF protection for URL import

Because the server sends a request to the address given by the user, access to the internal network is blocked (`app/ingest/urlfetch.py`):

- Only `http` and `https`. A user name or password in the address is not accepted. The names `localhost`, `.local`, `.internal` are rejected outright.
- The host name is resolved. If any of the resolved addresses is not public (loopback, private network, link-local, `169.254.169.254`, CGNAT), the request is rejected. IPv4 addresses embedded in IPv6 (mapped, 6to4, NAT64, Teredo) are unpacked and checked separately.
- The connection is made to the checked IP address; the name is not resolved again. Changing the DNS record between the check and the connection (DNS rebinding) cannot bypass the check. The `Host` header and the TLS SNI are sent with the domain name.
- Redirects are followed manually (at most 5) and every step goes through the same check.
- The total time (20 s) and the decompressed body size (10 MB) are limited. The content type must be HTML, plain text, Markdown or PDF. The proxy settings in the environment are not used.

This check exists even though the project runs locally: the backend container can reach the `postgres`, `ollama` and `qdrant` services on the compose network.

### Citation and number checks

Both run after the answer is finished, do not change the answer, and only produce warnings (`generation.finalize`). The result is kept in the `done` event, in the `meta` field of the saved message and in the trace.

- **Citation:** the `[n]` numbers are extracted. A number that is not in the source list becomes `invalid_citations`. In the saved source list a `used` field is added to every source.
- **Number and code:** every number and every mixed letter-digit token in the answer is looked for in the retrieved chunks and in the question. Spelling differences are ignored (`1.200` = `1200`, `0,3` = `0.3`); small numbers written out in words in the context are also accepted.

Their limits:

- The citation check only looks at whether the number is valid. It does not check whether the cited chunk really contains that information. The evaluation measures this separately; in the baseline the citation points to the right chunk in 58% of the answers.
- The number check asks "does this value appear in the context at all". It cannot catch the right number being attributed to the wrong thing. In the baseline the evaluation's equivalent rule ("all numbers in the answer are in the context") passed in 60 of the 60 answers; in the same run the answer was wrong in 10 of the 49 questions where the context contained the answer.

The checks are rule-based; they make no extra LLM call and add no latency.

### Tracing

Every chat request writes one row to the `traces` table (`app/rag/tracing.py`): the question, the rewritten query, the resolved options, the model, the stage timings, the ids and scores of the chunks found, the extra data of the stages, the error text.

- The trace is written even if there is an error. It is also written if generation is cut off halfway.
- Timings and extra data are JSONB. A new stage is measured with `with ctx.trace.span("name")` and requires no migration. Numeric fields added to the chunks (such as `rerank_score`) pass into the trace automatically.
- Whether an option was really applied is read from the trace: whether the reranker was skipped, which store was used, which queries were generated, how many chunks did not fit into the context.
- A trace can be replayed (`POST /api/traces/{id}/replay`): the same question, with the recorded or modified options. This is how the result of a single question under two configurations is compared.
- `GET /api/stats` computes the p50/p95 values of the stage latencies from the traces; replays are not included in these statistics.

No distributed tracing tool (such as OpenTelemetry) was used. In a single-process application, keeping the traces in the same database makes it possible to join them with SQL to the chat message, the feedback and the evaluation result.

### Other decisions

- **Routers are loaded automatically, migrations are split into number ranges.** For a new endpoint it is enough to add a file under `app/routers/`. Ranges: 0001–0009 skeleton, 0010–0019 retrieval, 0020–0029 document processing, 0030–0039 evaluation, 0040–0049 chat (`0043_default_collection_english.sql`, which renames the default collection to "Default", also sits in this range). The rule "a smaller number added later is also applied" keeps areas that work in parallel from waiting for each other.
- **The evaluation calls the pipeline's own entry points.** `app/evaluation/runner.py` runs retrieval with `pipeline.search`. Every field added to `RagOptions` can be measured with `--option` and `--grid`; there is no separate experiment code.
- **The schema of the runtime settings is generated from the pydantic models.** `GET /api/settings/schema` lists the fields with their type and limits; the UI builds the form from this. A field added to `RagOptions` appears without a UI change.

## Known limitations

Scope:

- There is no authentication, authorization or multi-user support. The ports are opened only on the `127.0.0.1` address.
- The backend is a single process. Document processing, sync and evaluation are in-process asyncio tasks; there is no persistent job queue. If the process restarts, an interrupted document becomes `failed` (it remains `ready` if its old chunks are still there) and is retried manually (`POST /api/documents/{id}/retry`).
- The generation queue (`max_concurrent_generations`) is per process.

Retrieval:

- The vector dimension is written into the schema. When the embedding model changes, the database is reset and the documents are uploaded again.
- Full-text search only uses Turkish and English stems.
- `POST /api/search` does not apply the runtime settings (`/api/settings`); it uses the `RagOptions` defaults and the `.env` values. To see the same result as the chat, the options must be given in the request.
- The effect of the HNSW index cannot be seen on the evaluation set (30 chunks). The expectation in the code and in [retrieval-experiments.md](retrieval-experiments.md) is that at this size both stores effectively do a full scan. This was measured: `ef_search` 10 / 40 / 200 changes no result on the evaluation set, and on 10,000 synthetic vectors HNSW brings a pgvector full scan from 24 ms to under 1 ms (retrieval-experiments.md, section 6).

Answer generation:

- The context budget estimates the token count from the character count (3 characters = 1 token). A real tokenizer is not used.
- Language detection is crude: if there is no Turkish letter and common English words appear, the question is considered English.
- "Not found" detection is pattern matching.
- The limits of the citation and number checks are described above.

Measurement:

- The evaluation generates answers with `pipeline.answer`, while the chat uses `GenerationRun`. The two use the same system prompt and the same retrieval stages, but `pipeline.answer` does not apply the context budget, the number reminder (`fidelity_reminder`) or the generation queue. For this reason the answer quality numbers in the baseline do not measure the chat path exactly.
- The set is small: 10 documents, 30 chunks, 60 questions. Each row is a single run; differences of 1–2 questions are noise.
- The LLM judge was checked against 71 labelled examples (`eval/judge-calibration.jsonl`): its correctness decision agrees with the labels in 96% of cases (kappa 0.92), its faithfulness decision in 71% (kappa 0.40). Faithfulness numbers from the judge should not be trusted; see [evaluation-baseline.md](evaluation-baseline.md#judge-reliability).
- The retrieval numbers in the two documents cannot be compared directly. `scripts/bench_retrieval.py` only looks at the `expected_file` field; `scripts/eval.py` looks at the union of the `expected_file` and `expected_files` fields. In multi-document questions the second one counts more hits. The two measurements were taken at different times; the difference between them was not fully broken down.
- Not measured: the effect of the reranker, query expansion, `top_k` and the chunking strategy on answer correctness; the hit and latency comparison of pgvector and Qdrant; the HNSW parameters; a larger answer model.

Configuration:

- `INGEST_CONCURRENCY`, `MAX_UPLOAD_MB`, `URL_FETCH_TIMEOUT`, `URL_MAX_MB`, `OCR_LANGUAGES`, `QDRANT_HNSW_M`, `QDRANT_HNSW_EF_CONSTRUCT` and `GPU_VRAM_GB` are read in the code, but `docker-compose.yml` does not pass them to the `backend` service. To change them, they must be added to the service's `environment` section.
- When the Qdrant collection is created, the vector dimension is taken from the `EMBED_DIM` value; the dimension of an existing collection is not checked. If the embedding model changes, the collection must be rebuilt with `POST /api/vector-stores/qdrant/rebuild`.
