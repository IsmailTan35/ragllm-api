# Chat and product API

This document describes all endpoints of the chat/product area: the chat stream, conversation operations, runtime settings, model management, feedback, statistics and traces. The base address is `http://localhost:8000`. There is no authentication. Bodies are JSON; timestamps are ISO 8601 (UTC).

Error responses are in FastAPI format: `{"detail": "..."}`. On the model endpoints `detail` is an object: `{"message": "...", "code": "..."}`. Validation errors return 422. Error messages, warning texts and labels returned by the API are in English.

Contents: [Chat stream](#chat-stream) · [NDJSON events](#ndjson-events) · [Option layers](#option-layers) · [Conversations](#conversations) · [Settings](#runtime-settings) · [Models](#models) · [Feedback](#feedback) · [Statistics](#statistics) · [Traces](#traces)

## Chat stream

Three endpoints produce the same NDJSON stream (`Content-Type: application/x-ndjson`, each line is one JSON object):

| Path | What it does |
|---|---|
| `POST /api/chat` | Asks a new question; opens a conversation if there is no `conversation_id`. |
| `POST /api/conversations/{id}/regenerate` | Regenerates the last answer. |
| `POST /api/conversations/{id}/messages/{message_id}/edit` | Changes a user message, deletes everything after it, and continues from there. |

### `POST /api/chat`

```json
{
  "message": "XR-2040'ın pilleri kaç ay dayanır?",
  "conversation_id": null,
  "options": {"mode": "vector", "top_k": 4, "model": "gemma3:4b"},
  "generation": {"template": "bullets", "followups": true}
}
```

| Field | Required | Meaning |
|---|---|---|
| `message` | yes | 1–4000 characters. |
| `conversation_id` | no | ID of an existing conversation; if `null`, a new conversation is opened. |
| `options` | no | Retrieval options (`RagOptions`). Field list: `GET /api/settings/schema`, section `rag`. |
| `generation` | no | Answer generation options. Field list below and in the schema, section `generation`. |

A request in the old format (`{"message": ..., "conversation_id": null}`) works as before and gives the same event order: `meta`, `sources`, `token`..., `done`.

Errors: 404 conversation not found; 422 invalid field (including an unknown `options`/`generation` field); 400 message is whitespace only. Errors after the stream has started arrive as an `error` event, not as an HTTP code.

`generation` fields (all optional):

| Field | Default | Meaning |
|---|---|---|
| `template` | `default` | System prompt template: `default`, `concise` (at most two sentences), `detailed` (detailed explanation), `bullets` (bullet points), `quotes` (quotes only; `> sentence [n]` lines), `custom`. |
| `custom_system_prompt` | none | The system prompt used when `template: "custom"` (at most 8000 characters). If empty, the default prompt. |
| `num_ctx` | `LLM_NUM_CTX` (8192) | Context window (tokens). Chunks are trimmed to fit it. |
| `max_tokens` | none | Maximum number of tokens in the answer. |
| `top_p`, `seed` | none | Sampling settings. |
| `history_messages` | 6 | Number of previous messages given to the model and to query rewriting. |
| `summarize_history` | `true` | Older messages that fall outside the window are summarised with the LLM (after the answer has been sent, in the background) and added to the system prompt in later requests. |
| `language_reminder` | `true` | An "answer in the language of the question" reminder is added to the question. |
| `fidelity_reminder` | `true` | A "reproduce numbers and codes exactly as they appear in the context" reminder is added to the question. |
| `no_answer_mode` | `llm` | `skip`: if there are no chunks, or the best vector similarity is below `min_vector_score`, a canned "not found" answer is returned without calling the LLM. |
| `min_vector_score` | none | Threshold for `skip` mode (0–1, cosine similarity). In `keyword` mode there is no vector score, so only the "no chunks at all" rule applies. |
| `no_answer_text` | none | Text of the canned answer. If empty, it depends on the language of the question: `Bu bilgi yüklenen belgelerde bulunmuyor.` for a Turkish question, `This information is not available in the uploaded documents.` for an English one. |
| `verify_citations` | `true` | The `[n]` markers in the answer are extracted. |
| `numeric_check` | `true` | The numbers and codes in the answer are looked up in the chunks. |
| `followups` | `false` | Follow-up questions are generated after the answer (an extra LLM call, `followups` event). |
| `followup_count` | 3 | Number of follow-up questions (1–5). |

### `POST /api/conversations/{id}/regenerate`

The body is optional: `{"options": {...}, "generation": {...}}` (to regenerate with different options).

- If the last message is the assistant's, it is overwritten: the message's `id` value does **not change**, the old content is kept as a version (`GET .../messages/{message_id}/versions`), the message's `meta.version` value is incremented by one, and any feedback given on the message is moved to the old version's `meta.feedback` field.
- If the last message is the user's (the previous generation failed), only the missing answer is generated.
- If the new answer comes out empty (error), the old answer stays in place.
- `regenerated_message_id` is added to the `meta` event. Errors: 404 conversation not found, 409 the conversation has no messages.

### `POST /api/conversations/{id}/messages/{message_id}/edit`

```json
{"message": "XR-2040 hangi pillerle çalışır?", "options": null, "generation": null}
```

Changes the text of the user message, **deletes all messages** after it, and generates an answer to the new text. The original text remains in the message's `meta.original_content` field (`meta.edited: true`). If the conversation's title was derived automatically from the first message, it is adapted to the new text. `edited: true` and `removed_messages` are added to the `meta` event. Errors: 404 conversation or message not found, 409 the message is an assistant message.

## NDJSON events

Order: `meta` → `sources` → (`queue`) → `token`... → (`followups`) → (`error`) → (`title`) → `done`. The ones in parentheses arrive only in the relevant situation. The UI must ignore any event type it does not recognise.

| Event | When | Fields |
|---|---|---|
| `meta` | Always, first line (absent in trace replay) | `conversation_id`, `user_message_id`; on regenerate `regenerated_message_id`; on edit `edited`, `removed_messages` |
| `sources` | When retrieval finishes | `sources[]`, `query` (the query used for retrieval, rewritten if necessary) |
| `queue` | If the concurrent generation limit is full, before the first `token` | `position` (place in the queue, starts at 1), `active`, `waiting`, `limit` |
| `token` | While the answer is being generated, many times | `text` |
| `followups` | If `generation.followups` is on, when the answer finishes | `questions[]` |
| `error` | If an error occurs | `message`, `code` |
| `title` | If the server setting `auto_title` is on, after the first answer of a new conversation | `title` |
| `done` | Always, last line | see below |

`sources[]` item: `n` (the `[n]` in the answer), `document_id`, `filename`, `page`, `snippet` (first 400 characters), `score`, `chunk_id`. The list contains only the chunks given to the model (those that did not fit the context budget are not included).

`done` fields:

| Field | Meaning |
|---|---|
| `trace_id` | Trace ID of the request (`GET /api/traces/{id}`); `null` if the trace could not be saved. |
| `message_id` | The saved assistant message; `null` if the answer is empty. |
| `used_sources` | Source numbers actually cited in the answer, e.g. `[1, 3]`. |
| `invalid_citations` | Numbers that appear in the answer but are not in the source list, e.g. `[7]`. |
| `warnings` | `[{type, value, message}]`. Types: `invalid_citation`, `unsupported_number` (the number does not appear in the chunks), `unsupported_code` (the code does not appear in the chunks). The answer text is not modified. |
| `no_answer` | Whether the answer is "not found": the LLM was skipped, or the model said "this information is not in the documents" without citing a source (pattern matching; approximate). |
| `interrupted` | `null`, `"timeout"` or `"error"` (a partial answer was saved). If the client disconnects, `done` is not sent; the saved message has `"client_disconnected"`. |
| `usage` | `prompt_tokens`, `completion_tokens`, `done_reason` (Ollama's counters; empty if the LLM was skipped). |
| `context` | `hits_total`, `hits_used`, `dropped` (source numbers that did not fit the budget), `truncated`, `summary_used`. |

`error.code` values:

| Code | Meaning |
|---|---|
| `model_not_found` | The requested model has not been pulled in Ollama. |
| `ollama_unreachable` | Could not connect to the Ollama service. |
| `timeout` | Generation exceeded `generation_timeout_s`; the text up to that point was saved. |
| `ollama_error` | Ollama returned some other error. |
| `internal_error` | Unexpected server error. |

Example stream (abbreviated):

```
{"type": "meta", "conversation_id": "0106b570-…", "user_message_id": 79}
{"type": "sources", "sources": [{"n": 1, "document_id": "e7539a55-…", "filename": "xr-2040-teknik-ozellikler.md", "page": null, "snippet": "# XR-2040 …", "score": 0.4333, "chunk_id": 49}], "query": "XR-2040'ın pilleri kaç ay dayanır?"}
{"type": "token", "text": "XR"}
{"type": "token", "text": "-2040"}
{"type": "done", "trace_id": "15890521-…", "message_id": 80, "used_sources": [1], "invalid_citations": [], "warnings": [], "no_answer": false, "interrupted": null, "usage": {"prompt_tokens": 1901, "completion_tokens": 47, "done_reason": "stop"}, "context": {"hits_total": 6, "hits_used": 6, "dropped": [], "truncated": [], "summary_used": false}}
```

Behaviour notes:

- **If the connection drops**, generation stops and the answer up to that point is saved with `meta.interrupted: "client_disconnected"`; the trace is saved as well.
- **The numeric check** only looks at the question "does this value appear anywhere in the chunks or in the question". It cannot catch a correct number being attributed to the wrong thing (4 months instead of 14 months). Differences in decimal and thousands separators (`1.200` = `1200`, `0,3` = `0.3`) and small numbers written out in words in the context (`iki` or `two` = `2`; Turkish and English number words are recognised) are treated as equal.
- **The context budget** is an estimate (3 characters ≈ 1 token). Chunks that do not fit are dropped from the end; the trace's `hits` field keeps all chunks that retrieval found, and `extra.generation.context` shows the ones given to the model.

## Option layers

The effective value in a request is determined in this order; each later layer overrides the earlier one:

1. the model's default
2. `.env` (`TOP_K`, `LLM_MODEL`, `LLM_NUM_CTX`)
3. the runtime setting (`PUT /api/settings`)
4. the conversation's persistent options (`PATCH /api/conversations/{id}`)
5. `options` and `generation` in the request

In a request, only the fields that are explicitly given override. The `server` section (concurrency limit, timeout, automatic title) cannot be changed per request.

## Conversations

### `GET /api/conversations`

Pinned ones first, then most recently updated. Archived ones are **hidden** by default.

| Parameter | Default | Meaning |
|---|---|---|
| `limit` | none | 1–200. If omitted, the response is a plain list (old format); if given, `{items, total, limit, offset}`. |
| `offset` | 0 | |
| `archived` | `false` | `false`, `true` (archive only) or `all`. |
| `pinned` | none | Filters with `true`/`false`. |
| `q` | none | Searches in the title. |

Item: `id`, `title`, `created_at`, `updated_at`, `pinned`, `archived`, `message_count`.

### `GET /api/conversations/search?q=...`

Searches titles and message texts case-insensitively (`q` at least 2 characters; `limit`, `offset`, `archived` default `all`).

```json
{
  "items": [{
    "id": "…", "title": "Smoke: pil sohbeti", "created_at": "…", "updated_at": "…",
    "pinned": true, "archived": false, "title_match": false, "match_count": 1,
    "matches": [{"message_id": 131, "role": "user", "snippet": "XR-2040 hangi pillerle çalışır?", "created_at": "…"}]
  }],
  "total": 1, "limit": 20, "offset": 0, "q": "hangi pillerle"
}
```

At most 3 matches are returned per conversation; `match_count` is the total number of matching messages.

### `GET /api/conversations/{id}`

`id`, `title`, `created_at`, `updated_at`, `pinned`, `archived`, `options`, `has_summary`, `messages[]`.

Message: `id`, `role`, `content`, `sources`, `created_at`, `meta`, `feedback`.

- In an assistant message, `used` (whether it was cited in the answer) is added to the `sources[]` items.
- `meta` (assistant): `trace_id`, `model`, `template`, `used_sources`, `invalid_citations`, `warnings`, `no_answer`, `interrupted`, `followups`, `version` (2+ if regenerated). In messages saved before this version, `meta` is an empty object.
- `meta` (user): if edited, `edited`, `original_content`.
- `feedback`: `{rating: "up"|"down", reason, comment, updated_at}` or `null`.

### `PATCH /api/conversations/{id}`

Only the given fields change.

```json
{
  "title": "Pil ömrü",
  "pinned": true,
  "archived": false,
  "options": {"document_ids": ["e7539a55-…"], "top_k": 3},
  "generation": {"template": "concise"},
  "collection_ids": ["00000000-0000-0000-0000-000000000001"]
}
```

- `options` (a subset of `RagOptions`) and `generation` are the conversation's persistent options. Giving `null` clears them.
- `collection_ids`: "search only in these collections". On every request it is converted to a document list with the document processing side's `document_ids_for_collection` function and merged with `options.document_ids`. An empty or non-existent collection means a retrieval with no results. If `options.document_ids` is given in the request, that takes precedence.
- Response: the list item fields + `options`. Changing the name, pinning or options does not change the `updated_at` value.
- Errors: 404; 422 invalid option or invalid collection ID.

### `POST /api/conversations/{id}/title`

Generates a short title from the first user message with the LLM and saves it. Response: `{id, title, generated, model}`. If `generated: false`, the model did not give a usable title and the title was cut from the first message. Errors: 404, 409 (the conversation has no messages).

### `GET /api/conversations/{id}/messages/{message_id}/versions`

```json
{"message_id": 80, "current_version": 2, "versions": [
  {"version": 1, "content": "…", "sources": [...], "meta": {...}, "created_at": "…", "replaced_at": "…"}
]}
```

### `GET /api/conversations/{id}/export?format=markdown|json&download=true`

- `markdown` (default, `text/markdown`): title, each message as a section, and under assistant messages the source list (`[1] file.md, page 3 (cited): "start of the chunk…"`), warnings, the interruption note and feedback.
- `json`: `{format: "ragllm.conversation", version: 1, exported_at, conversation: {...}, messages: [{id, role, content, created_at, sources, meta, feedback}]}`.
- If `download=true`, `Content-Disposition: attachment` is added.

### `DELETE /api/conversations/{id}`

204. The messages, versions, feedback and the conversation's traces are deleted as well.

## Runtime settings

Settings are stored in the database (`app_settings`) and take effect without a restart. Only fields that differ from the default are stored.

### `GET /api/settings`

```json
{
  "rag": {"mode": "hybrid", "top_k": 6, "temperature": 0.2, "model": "gemma3:4b", "...": "..."},
  "generation": {"template": "default", "num_ctx": 8192, "...": "..."},
  "server": {"max_concurrent_generations": 2, "generation_timeout_s": 180, "auto_title": false},
  "overrides": {"rag": {"top_k": 4}, "generation": {}, "server": {}},
  "defaults": {"rag": {...}, "generation": {...}, "server": {...}},
  "updated_at": "2026-12-26T08:40:11Z"
}
```

`rag`/`generation`/`server` are the effective values; `overrides` contains only the stored fields; `defaults` are the values that would apply after resetting to default.

`server` fields: `max_concurrent_generations` (1–8, default 2), `generation_timeout_s` (1–3600, default 180), `auto_title` (default `false`).

### `PUT /api/settings`

Partial update. Giving `null` for a field deletes that field's stored value.

```json
{"rag": {"top_k": 4, "mode": "vector"}, "generation": {"template": "bullets"}, "server": {"max_concurrent_generations": 1}}
```

The response is the same as `GET`. Errors (422): unknown section or field, out-of-range value, `rag.model` not pulled in Ollama or is an embedding model.

### `POST /api/settings/reset`

| Body | Effect |
|---|---|
| `{}` or no body | All settings return to default. |
| `{"section": "rag"}` | Only that section. |
| `{"section": "generation", "keys": ["template"]}` | The selected fields of the section. |

### `GET /api/settings/schema`

The UI form is generated from this. Every field added to `RagOptions` appears automatically.

```json
{"sections": [{
  "name": "rag", "title": "Search", "request_field": "options",
  "fields": [
    {"name": "mode", "type": "string", "nullable": false, "default": "hybrid",
     "description": "Search mode: …", "enum": ["hybrid", "vector", "keyword"]},
    {"name": "top_k", "type": "integer", "nullable": true, "default": 6, "description": "…", "minimum": 1, "maximum": 50},
    {"name": "model", "type": "string", "nullable": true, "default": "gemma3:4b", "description": "…", "widget": "model"}
  ]
}]}
```

Field keys: `name`, `type` (`string`, `integer`, `number`, `boolean`, `array`), `nullable`, `default` (including the `.env` value), `description`; where present `enum`, `enum_labels`, `minimum`, `maximum`, `exclusive_minimum`, `min_length`, `max_length`, `format`, `items`, `widget` (`model`: chat model picker, `documents`: document picker, `textarea`). `request_field` tells which field of the request body overrides the section (`null` for `server`).

### `GET /api/settings/templates`

Built-in templates: `[{name, title, description, prompt, reminder}]`. `reminder` is the format reminder repeated right next to the question. For `custom`, `prompt` is `null`.

## Models

### `GET /api/models?kind=chat|embedding`

```json
{
  "models": [{
    "name": "gemma3:4b", "kind": "chat", "size_bytes": 3350272403, "family": "gemma3",
    "parameter_size": "3.9B", "quantization": "Q4_K_M", "context_length": 131072,
    "embedding_length": 2560, "capabilities": ["completion", "vision"], "modified_at": "…",
    "digest": "68ceab7e468a", "loaded": true, "vram_bytes": 3012345678, "vram_estimated": false,
    "loaded_context_length": 8192, "expires_at": "…", "fits_gpu": true,
    "is_default_chat": true, "is_embedding_model": false, "selectable": true
  }],
  "chat": ["gemma3:4b"],
  "embedding": ["bge-m3:latest"],
  "defaults": {"chat_model": "gemma3:4b", "chat_model_source": "env", "env_chat_model": "gemma3:4b",
               "embedding_model": "bge-m3", "embedding_dim": 1024, "embedding_locked": true,
               "embedding_locked_reason": "The embedding model cannot be changed from this endpoint. …"},
  "gpu_vram_bytes": 12884901888,
  "loaded_vram_bytes": 3676345943,
  "generation_queue": {"active": 0, "waiting": 0, "limit": 2}
}
```

- `kind`: from Ollama's capability list (`embedding` / `completion`).
- `vram_bytes`: if the model is in memory, the value reported by Ollama; otherwise 1.2 times the file size (`vram_estimated: true`). `fits_gpu` compares this with `GPU_VRAM_GB` (default 12).
- `selectable`: whether it can be selected for chat (`options.model` or the default).
- Error: 503 `{message, code: "ollama_unreachable"}`.

### `GET /api/models/default`, `PUT /api/models/default`, `DELETE /api/models/default`

`PUT` body: `{"chat_model": "gemma3:12b", "force": false}`. Selects the default chat model (the runtime setting `rag.model`). `DELETE` reverts to the `LLM_MODEL` value. All three return the `defaults` object.

| Situation | Response |
|---|---|
| `embedding_model` was given and differs from the current one | 409 `embedding_model_locked`; `message` explains the reason (the vector dimension is written into the schema, the vectors cannot be compared, re-embedding is required). |
| Model not pulled | 404 `model_not_found` |
| Model is an embedding model | 409 `not_a_chat_model` |
| Estimated VRAM is larger than the card and there is no `force` | 409 `model_too_large` |

The chat model is selected per request with `options.model`.

### `POST /api/models/pull`

Body: `{"name": "gemma3:270m"}`. NDJSON stream:

```
{"type": "progress", "status": "pulling manifest", "digest": null, "total": null, "completed": null, "percent": null}
{"type": "progress", "status": "pulling 735af2139dc6", "digest": "sha256:735af…", "total": 291549920, "completed": 46137344, "percent": 15.8}
{"type": "done", "model": "gemma3:270m", "info": {…model object…}}
```

If an error occurs, the last line is `{"type": "error", "message": "...", "code": "model_not_found" | "ollama_unreachable" | "ollama_error"}`. Progress lines are sent when the status or the whole-number percentage changes. If the connection drops, the download stops; the same request resumes from where it left off.

### `DELETE /api/models/{name}`

Response: `{"deleted": "gemma3:270m", "freed_bytes": 291554930}`. Errors: 409 `embedding_model_locked` (the embedding model cannot be deleted), 409 `default_model_in_use` (the default chat model and `LLM_MODEL`), 404 `model_not_found`, 503.

## Feedback

### `PUT /api/messages/{message_id}/feedback`

```json
{"rating": "down", "reason": "wrong_info", "comment": "14 ay olmalıydı"}
```

`rating`: `up` or `down`. `reason` (optional): `wrong_info`, `incomplete`, `wrong_source`, `irrelevant`, `other`. `comment` is at most 2000 characters. There is a single record per message; resubmitting updates it. The record is linked to the trace that produced the answer (`trace_id`).

Response: `{id, message_id, trace_id, rating, reason, comment, created_at, updated_at}`. Errors: 404 message not found, 409 user message, 422 invalid reason.

`GET /api/messages/{message_id}/feedback` returns the record (404 if there is none). `DELETE` deletes it (204). `GET /api/feedback/reasons` gives the reason values and their display labels as `[{value, label}]`: `Wrong information`, `Incomplete`, `Wrong source`, `Irrelevant`, `Other`.

### `GET /api/feedback?rating=down&reason=&limit=20&offset=0`

`rating`: `down` (default), `up` or `all`. Newest to oldest.

```json
{"items": [{
  "id": 3, "rating": "down", "reason": "wrong_info", "comment": "14 ay olmalıydı",
  "created_at": "…", "updated_at": "…", "message_id": 80, "conversation_id": "…", "trace_id": "…",
  "question": "XR-2040'ın pilleri kaç ay dayanır?", "search_query": "XR-2040'ın pilleri kaç ay dayanır?",
  "answer": "…", "model": "gemma3:4b", "options": {…}, "warnings": [],
  "chunks": [{"n": 1, "chunk_id": 49, "document_id": "…", "filename": "xr-2040-teknik-ozellikler.md",
              "page": null, "score": 0.4333, "used": true, "content": "…full text of the chunk…"}]
}], "total": 1, "limit": 20, "offset": 0}
```

`chunks` are the chunks given to the model; if a chunk has been deleted, `content` falls back to the stored snippet (first 400 characters).

### `GET /api/feedback/export?rating=down&reason=`

A JSONL file in evaluation dataset format (`Content-Disposition: attachment`). Line:

```json
{"question": "…", "expected_file": "xr-2040-teknik-ozellikler.md", "expected_file_verified": false,
 "answer": "…", "rating": "down", "reason": "wrong_info", "comment": "…",
 "retrieved_files": ["…"], "contexts": ["…"], "model": "gemma3:4b",
 "trace_id": "…", "message_id": 80, "feedback_at": "…"}
```

`question` and `expected_file` are the same keys as in `eval/questions.jsonl`. `expected_file` is an **unverified candidate**: the file of the first source the answer cited (or, if there is none, of the top chunk). For the `wrong_source` and `irrelevant` reasons it is left `null`. It must be verified by hand before being added to the dataset.

## Statistics

### `GET /api/stats?days=30&top=10`

`days` (1–365) limits the period-based sections; `counts` always counts all data.

| Field | Content |
|---|---|
| `counts` | `documents`, `documents_ready`, `chunks`, `conversations`, `conversations_archived`, `messages`, `user_messages`, `assistant_messages`, `traces`, `feedback` |
| `questions_per_day` | `[{date, questions, errors}]`, one row for each day (days with no questions are 0) |
| `latency_ms` | `{p50, p95, avg, count}` per stage. The keys come from the durations in the trace: `rewrite`, `embed`, `search`, `first_token`, `llm`, `total`, `queue`, `followups` and the stages added by the retrieval side. Traces with errors are not included. |
| `models` | `[{model, requests, errors, p50_total_ms, p95_total_ms, prompt_tokens, completion_tokens, last_used_at}]` |
| `answers` | `total`, `answered`, `errors`, `no_answer`, `llm_skipped`, `interrupted`, `with_warnings`, `with_invalid_citations`, `checked`, `error_rate`, `interrupted_rate` |
| `no_answer` | `{count, answered, rate}` |
| `feedback` | `up`, `down`, `rated`, `answers`, `rate` (share of answers that received feedback), `satisfaction` (likes / rated), `down_reasons[]` |
| `top_documents` | `[{document_id, filename, citations, retrieved, answers}]`; `citations` is the number of chunks cited in the answer, `retrieved` the number of chunks given to the model |
| `generation_queue` | `{active, waiting, limit}` |

Trace replays are not included in the usage statistics. Messages saved before source verification was added have no `used` field, so `citations` is counted as 0 for those messages.

## Traces

### `GET /api/traces`

The response format has not changed: `{items, total, limit, offset}`. Fields added to the item: `feedback` (`up`/`down`/`null`), `no_answer`, `interrupted`, `warning_count`, `replay_of`.

| Parameter | Meaning |
|---|---|
| `limit` (1–100, default 20), `offset` | Pagination |
| `conversation_id` | By conversation |
| `date_from`, `date_to` | ISO 8601 timestamp (inclusive) |
| `model` | Full model name |
| `has_error` | `true` / `false` |
| `feedback` | `up`, `down`, `any`, `none` |
| `min_total_ms`, `max_total_ms` | Total duration threshold |
| `no_answer` | `true` / `false` |
| `q` | Searches in the question text |

`GET /api/traces/models` gives the model names that appear in the traces: `[{model, count}]`.

### `GET /api/traces/{id}`

`feedback` (`{rating, reason, comment, updated_at}` or `null`) has been added to the previous fields. `extra.generation` is the record of answer generation: `options`, `context` (`num_ctx`, `available_tokens`, `context_tokens`, `hits_total`, `hits_used`, `dropped`, `truncated`, `history_messages`, `history_dropped`, `summary_used`), `used_sources`, `invalid_citations`, `warnings`, `no_answer`, `llm_skipped` (`no_hits` / `below_threshold`), `interrupted`, `error_code`, `followups`, `usage`, `answer_chars`. New durations: `queue_ms`, `followups_ms`.

### `POST /api/traces/{id}/replay`

```json
{"options": {"mode": "keyword", "top_k": 2}, "generation": {"template": "concise"}, "stream": false}
```

Re-runs the trace's question. The base is the trace's resolved options at that time (not today's settings); `options` and `generation` are written on top of them. No message is added to the conversation; a new trace is saved (`extra.replay_of`, `conversation_id: null`). The conversation history is not supplied again: for follow-up questions, the rewritten retrieval query from the trace is asked instead of the original question.

- `stream: false` (default): a single JSON: `replay_of`, `answer`, `query`, `sources` (with `used`), `trace_id`, `message_id` (`null`), `model`, `options`, `timings`, `followups`, `error` (`{message, code}` or `null`) and the fields of the `done` event.
- `stream: true`: the same NDJSON stream as chat, without the `meta` event.

### `DELETE /api/traces/{id}`

Deletes a single trace (204; 404 if it does not exist). For cleaning up replay traces that are not attached to a conversation.
