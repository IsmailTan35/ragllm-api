# Retrieval API

This document describes the endpoints of the retrieval area: search (without generating an answer), retrieval configuration, the status of the vector stores and Qdrant synchronisation. The base address is `http://localhost:8000`. There is no authentication, and bodies are JSON. Error responses are in FastAPI format (`{"detail": "..."}`); validation errors return 422.

The same retrieval options apply in chat as well: the `options` object (`RagOptions`) in the `POST /api/chat` body takes the fields in the [options](#retrieval-options) table below.

| Path | What it does |
|---|---|
| `POST /api/search` | Runs a search and returns the chunk list. |
| `POST /api/search/detail` | The same search; with the generated queries, stage durations, reranker and store status. |
| `GET /api/search/config` | Selectable values, defaults, reranker and Qdrant status (for the settings screen). |
| `GET /api/vector-stores` | Record count, index parameters and sync status of each store. |
| `POST /api/vector-stores/qdrant/sync` | Synchronises Qdrant now. |
| `POST /api/vector-stores/qdrant/rebuild` | Deletes the Qdrant collection and builds it from scratch. |

## Retrieval options

They are given as flat fields alongside `query` in the body of `POST /api/search` and `/api/search/detail`, and in the `options` object in `POST /api/chat`. All are optional.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `hybrid` \| `vector` \| `keyword` | `hybrid` | Retrieval mode. |
| `top_k` | 1–50 | `TOP_K` (6) | Number of chunks returned. |
| `candidates` | 1–500 | 30 | Number of candidates taken from each search (vector and keyword separately for each query). |
| `document_ids` | UUID list | none | If given, only these documents are searched; an empty list returns no results. |
| `vector_weight` | 0–10 | 1.0 | Weight of the vector list in hybrid fusion. |
| `keyword_weight` | 0–10 | 0.3 | Weight of the keyword list in hybrid fusion. 0: ranking by vector only. |
| `rrf_k` | 1–1000 | 2 | RRF constant. A chunk's score = Σ `weight / (rrf_k + rank in the list)`. A small value favours the top ranks. |
| `keyword_ranker` | `ts_rank_cd` \| `bm25` | `ts_rank_cd` | Ranking formula for the keyword candidates. `bm25` gives more weight to rare terms. |
| `code_boost` | bool | `true` | When `mode=hybrid`, for a query of at most 3 words that contains a code-like word (letters + digits; `RMA-4471`, `MK-XR2040-G`), sets the weight of the keyword list to `max(keyword_weight, 1.5 × vector_weight)`; an exact code match takes precedence over vector similarity. When it kicks in, `code_boost: true` appears in the trace. |
| `rerank` | bool | `RERANK` setting (`false`) | Re-ranks the top candidates of the search with a cross-encoder. Skipped if the service is down. |
| `rerank_candidates` | 1–200 | 20 | Number of candidates given to the reranker. If smaller than `top_k`, `top_k` is used. |
| `query_expansion` | `none` \| `multi_query` \| `hyde` | `none` | Generating queries with the LLM before the search (see below). |
| `expansion_queries` | 1–6 | 3 | Number of extra queries generated in `multi_query` mode. |
| `vector_store` | `pgvector` \| `qdrant` | `VECTOR_STORE` setting (`pgvector`) | The store the vector candidates are taken from. If Qdrant is down, it falls back to pgvector. |
| `native_hybrid` | bool | `false` | When `mode=hybrid`, the store itself does the fusion (Qdrant only: dense + sparse BM25 vector, RRF on the server). `vector_weight`, `keyword_weight`, `rrf_k`, `keyword_ranker` are not used in this case. |
| `ef_search` | 1–10000 | the store's default | HNSW search width (pgvector `hnsw.ef_search`, Qdrant `hnsw_ef`). |
| `model` | text | `LLM_MODEL` | The LLM used for query expansion (and for the answer in chat). |
| `temperature` | 0–2 | 0.2 | Chat only: answer temperature. |

Query expansion modes:

- `multi_query`: the LLM rewrites the question in `expansion_queries` different ways (one of them in the other language). The original question and each variant are searched separately, and the lists are fused with RRF.
- `hyde`: the LLM writes a hypothetical answer paragraph for the question. Vector search is done with the embeddings of the original question and of this paragraph; keyword search is done with the original question only. Skipped when `mode=keyword`.

If the LLM cannot be reached, the search continues with the original question; the error is written to the `extra.expansion.error` field.

## `POST /api/search`

```json
{"query": "XR-2040 pil ömrü", "top_k": 2, "rerank": true}
```

Only `query` is required (1–2000 characters). The response is the chunk list, from best to worst: (in the response examples in this document the fields and format are real; the IDs, durations and some scores are example values)

```json
[
  {
    "id": 28,
    "content": "# XR-2040 Kablosuz Sıcaklık ve Nem Sensörü ...",
    "page": null,
    "document_id": "5d0c6a0e-...",
    "filename": "xr-2040-teknik-ozellikler.md",
    "score": 0.4333,
    "vector_rank": 1,
    "keyword_rank": 1,
    "vector_score": 0.593,
    "keyword_score": 1.7,
    "rerank_score": 0.976084,
    "rerank_rank": 1
  }
]
```

| Field | Meaning |
|---|---|
| `id` | Chunk ID (`chunks.id`). |
| `score` | Fusion (RRF) score. In single-list modes, `1 / (rrf_k + rank)`. |
| `vector_rank`, `vector_score` | Rank in the vector list and cosine similarity; `null` in `keyword` mode. If there is more than one query, the best rank and the highest score. |
| `keyword_rank`, `keyword_score` | Rank in the keyword list and raw score (`ts_rank_cd` or BM25); `null` in `vector` mode or if there is no match. |
| `rerank_score` | Cross-encoder relevance score (0–1). `null` if the reranker was not applied. |
| `rerank_rank` | Rank after the reranker (starts at 1). `null` if not applied. |

When the reranker is applied, the list is sorted by `rerank_score`; the `score` and `*_rank` fields keep the original values from the search.

Errors: 422 invalid field (`mode`, `vector_store`, `query_expansion`, `keyword_ranker`, out-of-range numbers); 503 Ollama cannot be reached or the embedding model is missing. Reranker and Qdrant failures do not return an error (the search completes without them); use `/api/search/detail` to see what happened.

## `POST /api/search/detail`

The body is the same as for `/api/search`. Response:

```json
{
  "query": "İade süresi kaç gün?",
  "queries": [
    {"kind": "original", "text": "İade süresi kaç gün?", "vector": true, "keyword": true},
    {"kind": "variant", "text": "ürün iade etme süresi", "vector": true, "keyword": true},
    {"kind": "variant", "text": "return period in days", "vector": true, "keyword": true}
  ],
  "options": {"mode": "hybrid", "top_k": 6, "rerank": true, "query_expansion": "multi_query", "vector_store": "qdrant", "...": "..."},
  "timings": {"expand_ms": 612.4, "embed_ms": 38.1, "search_ms": 6.2, "rerank_ms": 74.9, "total_ms": 731.9},
  "extra": {
    "expansion": {"mode": "multi_query", "queries": [{"kind": "variant", "text": "ürün iade etme süresi"}, {"kind": "variant", "text": "return period in days"}]},
    "vector_store": {"requested": "qdrant", "used": "qdrant", "native_hybrid": false, "lists": 6},
    "rerank": {"applied": true, "candidates": 20, "changed": 2}
  },
  "hits": [{"id": 4, "filename": "iade-politikasi.md", "...": "..."}]
}
```

| Field | Meaning |
|---|---|
| `queries` | The queries used in the search. `kind`: `original` (the question), `variant` (product of `multi_query`), `hyde` (hypothetical answer). `vector` / `keyword`: which searches the query was used in. |
| `options` | Resolved options (defaults filled in). |
| `timings` | Stage durations (ms). `expand_ms` is present only when expansion is on, `embed_ms` except in `keyword` mode, `rerank_ms` when the reranker was called. |
| `extra.expansion` | `mode`, the generated `queries`; where present `error` (LLM error) or `skipped` (why it was skipped). Absent when expansion is off. |
| `extra.vector_store` | `requested` (the requested store), `used` (the one used), `native_hybrid`, `lists` (number of lists fused); `error` if the store failed, `note` if the requested feature is not supported. |
| `extra.rerank` | `applied` (whether it was applied), `candidates` (number of candidates sent to the reranker), `changed` (number of chunks within the first `top_k` whose rank changed); `error` if it could not be applied. Absent when the reranker is off. |
| `hits` | The same list as the `/api/search` response. |

Chat traces (`GET /api/traces/{id}`) contain the same `timings` and `extra` keys; `rerank_score` and `rerank_rank` are also written to the chunks.

## `GET /api/search/config`

Everything the settings screen needs in a single response:

```json
{
  "defaults": {
    "mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b", "document_ids": null,
    "vector_weight": 1.0, "keyword_weight": 0.3, "rrf_k": 2, "keyword_ranker": "ts_rank_cd",
    "rerank": false, "rerank_candidates": 20, "query_expansion": "none", "expansion_queries": 3,
    "vector_store": "pgvector", "native_hybrid": false, "ef_search": null
  },
  "modes": ["hybrid", "vector", "keyword"],
  "keyword_rankers": ["ts_rank_cd", "bm25"],
  "query_expansions": ["none", "multi_query", "hyde"],
  "vector_stores": [
    {"name": "pgvector", "default": true, "available": true, "supports_native_hybrid": false},
    {"name": "qdrant", "default": false, "available": true, "supports_native_hybrid": true}
  ],
  "reranker": {
    "available": true, "url": "http://reranker:80", "model": "BAAI/bge-reranker-v2-m3", "dtype": "float16",
    "max_input_length": 8192, "max_batch": 32, "enabled_by_default": false
  },
  "limits": {
    "top_k": {"min": 1, "max": 50}, "candidates": {"min": 1, "max": 500}, "vector_weight": {"min": 0, "max": 10},
    "keyword_weight": {"min": 0, "max": 10}, "rrf_k": {"min": 1, "max": 1000},
    "rerank_candidates": {"min": 1, "max": 200}, "expansion_queries": {"min": 1, "max": 6},
    "ef_search": {"min": 1, "max": 10000}
  },
  "embed_model": "bge-m3",
  "embed_dim": 1024
}
```

- If `reranker.available` is `false`, the response has an `error` field and fields such as `model` are absent. The UI can still show the `rerank` switch; the request does not fail, the reranker is simply not applied.
- If a store whose `vector_stores[].available` is `false` is selected, the search is done with pgvector.
- This endpoint does not return an error; it probes the service statuses again on every call (waiting at most about 2 seconds for a service that is down).

## `GET /api/vector-stores`

```json
{
  "default": "pgvector",
  "stores": [
    {
      "name": "pgvector",
      "available": true,
      "count": 30,
      "sync": {"state": "source", "pending": 0},
      "index": {"type": "hnsw", "name": "chunks_embedding_idx", "distance": "cosine", "m": 16, "ef_construction": 64, "ef_search": 40, "size_bytes": 475136}
    },
    {
      "name": "qdrant",
      "available": true,
      "url": "http://qdrant:6333",
      "collection": "ragllm_chunks",
      "collection_exists": true,
      "count": 30,
      "index": {
        "type": "hnsw", "distance": "cosine", "m": 16, "ef_construction": 100, "ef_search": null,
        "full_scan_threshold_kb": 10000, "indexed_vectors_count": 30, "segments_count": 6, "status": "green",
        "sparse": {"name": "sparse", "modifier": "idf", "weights": "bm25"}
      },
      "sync": {
        "state": "ok", "last_sync_at": "2026-12-26T08:34:08+00:00", "last_duration_ms": 19.9,
        "last_upserted": 0, "last_deleted": 0, "total_upserted": 30, "total_deleted": 0, "runs": 4,
        "error": null, "listening": true,
        "pending": {"missing": 0, "stale": 0, "postgres_count": 30},
        "in_sync": true
      }
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `count` | Number of chunks (points) in the store. |
| `index.m`, `index.ef_construction`, `index.ef_search` | HNSW parameters. In Qdrant, if `ef_search` is `null`, Qdrant's default is used unless one is given in the query. |
| `index.full_scan_threshold_kb` | Qdrant: for segments below this size HNSW is not built and a full scan is done (which is why `indexed_vectors_count` can be 0 for small sets). |
| `sync.state` | Always `source` for pgvector (the source of truth). For Qdrant: `idle` (not attempted yet), `syncing`, `ok`, `unavailable` (Qdrant could not be reached), `error`. |
| `sync.pending.missing` | Number of chunks that are in PostgreSQL but have not yet been written to Qdrant (or were updated in place). |
| `sync.pending.stale` | Number of chunks that are in Qdrant but have been deleted from PostgreSQL. |
| `sync.in_sync` | `true` if both are 0. |
| `sync.listening` | Whether this backend instance is listening for `chunks_changed` notifications. |
| `sync.last_*`, `sync.total_*`, `sync.runs` | The syncs performed by this backend instance (reset when the instance restarts). |

If Qdrant is down, its record has the form `{"name": "qdrant", "available": false, "url": "...", "error": "...", "sync": {...}}`; `count`, `index` and `sync.pending` are absent. The endpoint does not return an error.

## Qdrant synchronisation

The `chunks` table in PostgreSQL is the source of truth. The backend synchronises Qdrant automatically at startup and whenever `chunks` changes (document upload, deletion, re-index); it also compares them every 60 seconds. The endpoints below are for triggering it by hand.

### `POST /api/vector-stores/qdrant/sync`

There is no body. Writes what is missing, deletes what is extra:

```json
{"upserted": 3, "deleted": 0, "postgres_count": 33, "rebuilt": false, "collection_created": false, "duration_ms": 41.7}
```

If another backend instance is synchronising at the same time, it returns `{"skipped": true, "reason": "başka bir örnek eşitliyor"}` ("another instance is synchronising").

### `POST /api/vector-stores/qdrant/rebuild`

There is no body. Deletes the collection, rebuilds it and copies all chunks from PostgreSQL (embeddings are not recomputed). It is needed when the `QDRANT_HNSW_M` or `QDRANT_HNSW_EF_CONSTRUCT` setting changes and when the sparse vector formula changes. The response has the same format as `sync` (`"rebuilt": true`). Qdrant searches that arrive during the rebuild fall back to pgvector.

For both: 503 Qdrant cannot be reached.

## Notes for the UI

- The settings screen should start with `defaults` from the `GET /api/search/config` response, and take the selection lists from the `modes`, `keyword_rankers`, `query_expansions`, `vector_stores` fields and the numeric limits from the `limits` field.
- `native_hybrid` is meaningful only when a store with `supports_native_hybrid: true` is selected and `mode=hybrid`.
- New fields that can be shown in the result list: `rerank_score`, `rerank_rank`. In the trace viewer: `timings.expand_ms`, `timings.rerank_ms`, `extra.expansion.queries`, `extra.rerank`, `extra.vector_store`.
- Query expansion adds one LLM call to every question (measured: `multi_query` about 0.6 s, `hyde` about 1.2 s); it is useful to indicate this in the UI.
