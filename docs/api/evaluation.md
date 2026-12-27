# Evaluation API

Prefix: `/api/evaluation`. Code: `app/routers/evaluation.py`, logic: `app/evaluation/`. No authentication.

Concepts:

- **Dataset** (`dataset`): a list of questions imported from JSONL.
- **Run** (`run`): measuring one dataset with one `RagOptions` configuration. It runs in the background; only one run is processed at a time (the GPU is shared), the others wait in the queue.
- **Result** (`result`): the record of a single question in a run (retrieved chunks, answer, measurements).
- **Experiment** (`experiment`): a list of configurations run one after another on the same dataset; each configuration is a run.

Error responses are in FastAPI format: `{"detail": "..."}` (for 422 validation errors `detail` can also be a list). Error messages, labels and report text are in English. Dates are ISO 8601 (UTC), durations are in milliseconds.

Rate fields have the same shape everywhere: `{"rate": 0.9, "count": 27, "total": 30}` (`null` if it could not be measured). Averages are plain numbers (`"mrr": 0.95`).

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/options` | For building forms: the `RagOptions` schema and defaults, question types, error tags |
| GET | `/datasets` | List datasets |
| POST | `/datasets/import` | Import JSONL |
| GET | `/datasets/{id}` | A dataset and its questions |
| GET | `/datasets/{id}/export` | Download the questions as JSONL |
| DELETE | `/datasets/{id}` | Delete a dataset |
| POST | `/runs` | Start a run |
| GET | `/runs` | List runs |
| GET | `/runs/{id}` | Status, progress, summary metrics |
| GET | `/runs/{id}/results` | Per-question results |
| POST | `/runs/{id}/cancel` | Cancel |
| DELETE | `/runs/{id}` | Delete |
| GET | `/runs/{id}/export?format=json\|markdown` | Export |
| GET | `/compare?base=&candidate=` | Compare two runs |
| GET | `/compare/export?base=&candidate=&format=markdown\|json` | Export the comparison |
| POST | `/experiments` | Start an experiment grid |
| GET | `/experiments` | List experiments |
| GET | `/experiments/{id}` | The experiment's summary table |
| POST | `/experiments/{id}/cancel` | Cancel the experiment's queued and running runs |
| DELETE | `/experiments/{id}` | Delete the experiment together with its runs |
| GET | `/experiments/{id}/export?format=json\|markdown` | Export |

---

## Options

### `GET /api/evaluation/options`

```json
{
  "rag_options_schema": {"type": "object", "properties": {"mode": {"enum": ["hybrid", "vector", "keyword"], "default": "hybrid"}, "top_k": {}, "rerank": {}}},
  "rag_options_defaults": {"mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b"},
  "question_types": [{"id": "same_words", "label": "same words"}, {"id": "multi_doc", "label": "multi-document"}],
  "error_tags": [{"id": "retrieval_miss", "label": "search did not return the chunk containing the answer"}],
  "run_statuses": ["queued", "running", "completed", "failed", "cancelled", "skipped"],
  "max_experiment_configs": 64
}
```

`rag_options_schema` is the JSON schema of the `app.rag.pipeline.RagOptions` class; when a new option is added to the retrieval pipeline it appears here automatically. The `options` / `configs` / `grid` fields in run and experiment requests use the field names in this schema.

---

## Datasets

For the fields of a question line (`question`, `expected_file`, `expected_files`, `expected_answer`, `type`, `lang`, `answerable`, `key_facts`, `evidence`, `id`) see [eval/README.md](../../eval/README.md).

### `POST /api/evaluation/datasets/import`

Request (exactly one of the `jsonl` or `questions` fields):

```json
{
  "name": "mavikuyu-60",
  "description": "10 belge, 60 soru",
  "jsonl": "{\"question\": \"İade süresi kaç gün?\", \"expected_file\": \"iade-politikasi.md\"}\n{...}",
  "replace": false
}
```

| Field | Type | Meaning |
|---|---|---|
| `name` | string, required | Unique name |
| `description` | string | Description |
| `jsonl` | string | The content of the file (one JSON object per line; empty lines are skipped) |
| `questions` | list of objects | Ready-made objects instead of `jsonl` |
| `replace` | boolean | If a dataset with the same name exists, replace its questions (old runs and their results remain) |

Response `201`:

```json
{
  "id": "0b0c1b0e-6f7a-4c59-9a55-2f1f6a2f7d10",
  "name": "mavikuyu-60",
  "description": "10 belge, 60 soru",
  "created_at": "2026-12-26T09:10:00.123456+00:00",
  "updated_at": "2026-12-26T09:10:00.123456+00:00",
  "question_count": 60,
  "run_count": 0,
  "type_counts": {"same_words": 7, "paraphrase": 6, "code": 8, "cross_lingual": 12, "inflected": 6, "multi_part": 5, "multi_doc": 8, "unanswerable": 8}
}
```

Errors: `409` the name already exists and `replace` was not given; `422` invalid line (the message includes the line number: `line 2: invalid JSON (...)`, ``line 5: `question` cannot be empty``), no questions, or both of `jsonl`/`questions` were given or neither was. At most 2000 questions.

### `GET /api/evaluation/datasets`

A list of the objects above, newest first (without `questions`).

### `GET /api/evaluation/datasets/{id}`

The fields above plus `questions`:

```json
{
  "id": "0b0c1b0e-...",
  "name": "mavikuyu-60",
  "question_count": 60,
  "type_counts": {"multi_doc": 8},
  "questions": [
    {
      "id": 361,
      "position": 36,
      "external_id": "q36",
      "question": "XR-2040 hangi pillerle çalışır ve kutudan çıkan piller garanti kapsamında kaç gün korunur?",
      "expected_files": ["xr-2040-teknik-ozellikler.md", "warranty-terms.md"],
      "expected_page": null,
      "expected_answer": "2 adet AA lityum pille çalışır; ...",
      "question_type": "multi_doc",
      "language": "tr",
      "answerable": true,
      "key_facts": [["aa"], ["90"]],
      "evidence": ["Cihaz 2 adet AA lityum pille çalışır", "covered for 90 days only"],
      "extra": {}
    }
  ]
}
```

`404` the dataset does not exist.

### `GET /api/evaluation/datasets/{id}/export`

`application/x-ndjson`; JSONL that can be imported again (and that the old script can also read). `404` the dataset does not exist.

### `DELETE /api/evaluation/datasets/{id}`

`204`. The dataset's runs are **not deleted** (`dataset_id` is cleared, `dataset_name` remains; the questions are stored in the result rows). `409` the dataset has a run in progress; `404` the dataset does not exist.

---

## Runs

### `POST /api/evaluation/runs`

```json
{
  "dataset_id": "0b0c1b0e-6f7a-4c59-9a55-2f1f6a2f7d10",
  "name": "hibrit + reranker",
  "options": {"mode": "hybrid", "top_k": 6, "rerank": true},
  "with_answers": true,
  "judge": true,
  "judge_model": null,
  "limit": null,
  "question_types": null,
  "scope_to_dataset": true
}
```

| Field | Default | Meaning |
|---|---|---|
| `dataset_id` | required | The dataset |
| `name` | a summary of the options | The name shown in lists |
| `options` | `{}` | `RagOptions` fields (a dictionary). Those not given fall back to the server default |
| `with_answers` | `false` | `false`: retrieval only (fast, no LLM). `true`: an answer is generated and answer quality is measured |
| `judge` | `true` | Whether the LLM judge also runs when `with_answers` is on (when off, only the rule checks) |
| `judge_model` | `LLM_MODEL` | The judge model (must be downloaded in Ollama) |
| `limit` | none | Only the first N questions |
| `question_types` | none | Only these types |
| `scope_to_dataset` | `false` | Restricts retrieval to the dataset's expected documents (`options.document_ids` is filled in). Keeps the measurement comparable when the database contains other documents |

Response `202`: the run object (below), `status: "queued"`.

Errors: `404` the dataset does not exist; `422` a field in `options` that is not in `RagOptions` (`Option not in RagOptions: x (valid fields: ...)`) or an invalid value, no question matches the selection, `scope_to_dataset` is on but none of the expected documents is uploaded.

### Run object

```json
{
  "id": "7d0e3f4a-2a55-4a31-8d0b-3d7a4a0f6c11",
  "name": "hibrit + reranker",
  "status": "running",
  "created_at": "2026-12-26T09:12:00+00:00",
  "started_at": "2026-12-26T09:12:01+00:00",
  "finished_at": null,
  "duration_ms": null,
  "dataset_id": "0b0c1b0e-...",
  "dataset_name": "mavikuyu-60",
  "experiment_id": null,
  "experiment_position": null,
  "options": {"mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b", "rerank": true, "document_ids": ["..."]},
  "requested_options": {"mode": "hybrid", "top_k": 6, "rerank": true},
  "config": {"with_answers": true, "judge": true, "judge_model": null, "limit": null, "question_types": null, "scope_to_dataset": true},
  "models": {"llm": "gemma3:4b", "embed": "bge-m3", "judge": "gemma3:4b"},
  "with_answers": true,
  "progress": {"done": 23, "total": 60, "percent": 38.3},
  "summary": null,
  "metrics": null,
  "fingerprint": null,
  "error": null,
  "cancel_requested": false,
  "worker": "0ccfd54cb516:api",
  "heartbeat_at": "2026-12-26T09:12:40+00:00"
}
```

| Field | Meaning |
|---|---|
| `status` | `queued` → `running` → `completed` \| `failed` \| `cancelled`; a configuration skipped in an experiment grid is `skipped` |
| `options` | The resolved `RagOptions` (all fields, defaults filled in) |
| `requested_options` | As given in the request |
| `models` | The models used; in a retrieval-only run `llm` and `judge` are `null` |
| `progress` | Processed / total questions. Updated after every question; followed by polling |
| `summary` | A few headline numbers for lists (below); `null` when there are no results |
| `metrics` | The full summary (below). It is `null` in the `GET /runs` list and filled in `GET /runs/{id}` |
| `fingerprint` | A hash of the retrieved chunk IDs. If it is the same in two runs, the retrieval results are identical |
| `error` | The error in the `failed` status, the reason for skipping in the `skipped` status |
| `duration_ms` | Wall-clock time from start to finish |

`summary`:

```json
{
  "questions": 60, "k": 6,
  "hit_at_1": {"rate": 0.8846, "count": 46, "total": 52},
  "hit_at_k": {"rate": 1.0, "count": 52, "total": 52},
  "mrr": 0.9359, "ndcg": 0.9412,
  "accuracy": {"rate": 0.8, "count": 48, "total": 60},
  "faithfulness": {"rate": 0.9, "count": 54, "total": 60},
  "citation_accuracy": {"rate": 0.75, "count": 39, "total": 52},
  "abstention": {"rate": 0.875, "count": 7, "total": 8},
  "retrieval_ok_answer_wrong": 5,
  "failed": 0
}
```

### `metrics` (full summary)

```json
{
  "count": 60,
  "failed": 0,
  "retrieval": {
    "count": 52, "k": 6,
    "hit_at_1": {"rate": 0.88, "count": 46, "total": 52},
    "hit_at_3": {"rate": 0.98, "count": 51, "total": 52},
    "hit_at_k": {"rate": 1.0, "count": 52, "total": 52},
    "mrr": 0.9359, "ndcg": 0.9412, "recall": 0.9712,
    "all_found": {"rate": 0.94, "count": 49, "total": 52},
    "evidence_hit": {"rate": 1.0, "count": 52, "total": 52},
    "evidence_recall": 0.97,
    "context_has_answer": {"rate": 0.94, "count": 49, "total": 52}
  },
  "answers": {
    "count": 60, "answerable": 52, "unanswerable": 8,
    "accuracy": {"rate": 0.8, "count": 48, "total": 60},
    "answerable_accuracy": {"rate": 0.79, "count": 41, "total": 52},
    "facts_accuracy": {"rate": 0.79, "count": 41, "total": 52},
    "judge_accuracy": {"rate": 0.85, "count": 44, "total": 52},
    "judge_score": 0.89,
    "faithfulness": {"rate": 0.9, "count": 54, "total": 60},
    "faithfulness_score": 0.93,
    "grounded_numbers": {"rate": 0.95, "count": 57, "total": 60},
    "citation_rate": {"rate": 0.98, "count": 51, "total": 52},
    "citation_accuracy": {"rate": 0.75, "count": 39, "total": 52},
    "citation_precision": 0.81,
    "invalid_citations": {"rate": 0.0, "count": 0, "total": 60},
    "abstention": {"rate": 0.875, "count": 7, "total": 8},
    "false_abstention": {"rate": 0.02, "count": 1, "total": 52},
    "language_match": {"rate": 0.97, "count": 56, "total": 58},
    "retrieval_ok": 49,
    "retrieval_ok_answer_wrong": 5
  },
  "latency": {
    "embed_ms": {"p50": 18.2, "p95": 41.0, "mean": 21.3, "n": 60},
    "search_ms": {"p50": 5.1, "p95": 12.4, "mean": 6.0, "n": 60},
    "llm_ms": {"p50": 820.0, "p95": 1900.0, "mean": 930.5, "n": 60},
    "total_ms": {"p50": 880.0, "p95": 1990.0, "mean": 1001.2, "n": 60},
    "judge_correctness_ms": {"p50": 400.0, "p95": 900.0, "mean": 450.0, "n": 60}
  },
  "errors": {"wrong_citation": 9, "wrong_fact": 5, "retrieval_miss": 3, "unfaithful": 3},
  "pipeline_notes": {"rerank.error: Reranker service unreachable": 60},
  "by_type": {
    "multi_doc": {"count": 8, "retrieval": {"...": "same fields as retrieval above"}, "answers": {"...": "same fields as answers above"}}
  }
}
```

(The numbers are for illustration; for measured values see [docs/evaluation-baseline.md](../evaluation-baseline.md).)

| Field | Meaning |
|---|---|
| `retrieval` | Over the questions that have an expected document. `null` if there are none. The K in `hit_at_k` is the `k` field |
| `retrieval.recall` | The average share of the expected documents found in the top K (for multi-document questions) |
| `retrieval.context_has_answer` | Chunk level: all of the question's `evidence` quotes are in the top K chunks (if there are no quotes, all expected documents) |
| `answers` | Only in `with_answers` runs; otherwise `null` |
| `answers.accuracy` | Final accuracy: the rule if there are key facts, otherwise the judge; abstaining on an unanswerable question |
| `answers.facts_accuracy` | Rule: all the numbers/codes/phrases in the reference are in the answer |
| `answers.judge_accuracy`, `judge_score` | The share the judge called `correct`; the average score (`correct`=1, `partial`=0.5) |
| `answers.faithfulness` | Judge: the answer is faithful to the retrieved context |
| `answers.grounded_numbers` | Rule: all the numbers in the answer appear in the retrieved chunks |
| `answers.citation_rate` / `citation_accuracy` / `citation_precision` | Answers that cite a source / the citation points to the chunk containing that fact / the average share of the cited chunks that contain the answer |
| `answers.abstention` | The share of unanswerable questions answered with "not in the documents" |
| `answers.false_abstention` | The share of answerable questions wrongly answered with "not in the documents" |
| `answers.language_match` | Answer language = question language (short answers whose language cannot be detected are not measured) |
| `answers.retrieval_ok_answer_wrong` / `retrieval_ok` | The number of questions where the answer was wrong even though the context contained the answer / the number of questions where the context contained the answer |
| `latency` | p50, p95, mean and the number of measurements for every timing key the pipeline writes. New stages (`rerank_ms`, `expand_ms`...) appear automatically |
| `errors` | Error tag → number of questions (the tags are in `GET /options`) |
| `pipeline_notes` | Error/skip notes the pipeline left in the trace → number of questions. If an option was requested but not applied (e.g. the reranker service is down) it shows up here |
| `by_type` | Question type → `{count, retrieval, answers}` (the same fields) |

### `GET /api/evaluation/runs`

Query: `limit` (1–200, default 20), `offset`, `dataset_id`, `experiment_id`, `status`.

```json
{"items": [{"...": "run object; metrics null, summary filled"}], "total": 14, "limit": 20, "offset": 0}
```

### `GET /api/evaluation/runs/{id}`

The run object, with `metrics` filled. To follow progress, poll this endpoint (e.g. once a second); it is finished when `status` is no longer `queued`/`running`. `404` the run does not exist.

### `GET /api/evaluation/runs/{id}/results`

Query: `only_failed=true` (only questions that have an error tag), `question_type=multi_doc`, `include_content=false` (removes the chunk texts; for the list view).

```json
{
  "run_id": "7d0e3f4a-...",
  "count": 60,
  "items": [
    {
      "position": 4,
      "created_at": "2026-12-26T09:12:07+00:00",
      "question": "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?",
      "question_type": "paraphrase",
      "question_data": {
        "external_id": "q04",
        "expected_files": ["izin-yonetmeligi.md"],
        "expected_page": null,
        "expected_answer": "16 iş günü (1 yıldan 5 yıla kadar hizmet süresi için).",
        "language": "tr",
        "answerable": true,
        "key_facts": [["16"]],
        "evidence": ["1 yıldan 5 yıla kadar (5 yıl dahil): 16 iş günü"]
      },
      "query": "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?",
      "hits": [
        {"n": 1, "chunk_id": 12, "document_id": "...", "filename": "izin-yonetmeligi.md", "page": null,
         "content": "# Mavikuyu Teknoloji Çalışan İzin Yönetmeliği ...",
         "vector_rank": 1, "keyword_rank": 2, "vector_score": 0.71, "keyword_score": 0.4, "score": 0.0325}
      ],
      "answer": "İki yıldır çalışan birinin yıllık izin hakkı 22 iş günüdür [1].",
      "timings": {"embed_ms": 45.4, "search_ms": 15.3, "first_token_ms": 709.7, "llm_ms": 907.0, "total_ms": 967.8,
                  "judge_correctness_ms": 423.6, "judge_faithfulness_ms": 1002.3},
      "extra": {"vector_store": {"requested": "pgvector", "used": "pgvector"}},
      "retrieval": {
        "rank": 1, "rr": 1.0, "hit_at_1": true, "hit_at_3": true, "hit_at_k": true,
        "ndcg": 1.0, "recall": 1.0, "all_found": true,
        "evidence_total": 1, "evidence_found": 1, "evidence_rank": 1, "evidence_recall": 1.0,
        "context_has_answer": true
      },
      "answer_metrics": {
        "answerable": true,
        "correct": false,
        "abstained": false,
        "facts": {"total": 1, "matched": 0, "missing": ["16"], "ok": false},
        "citations": {"cited": [1], "invalid": [], "has_citation": true, "precision": 1.0,
                      "fact_support": {"total": 0, "supported": 0, "uncited": 0}, "ok": true},
        "ungrounded_numbers": [],
        "answer_language": "tr",
        "language_match": true,
        "judge": {
          "correctness": {"verdict": "incorrect", "reason": "The system answer provides an incorrect number of days."},
          "faithfulness": {"verdict": "faithful", "reason": "..."}
        },
        "context_has_answer": true
      },
      "error_tags": ["wrong_fact"],
      "error": null
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `position` | The question's position in the dataset (1-based) |
| `question_data` | The question as it was at run time (it remains even if the dataset is later changed or deleted) |
| `hits` | The chunks in the order given to the model; `n` is the `[n]` citation number in the answer. All numeric fields added by the retrieval pipeline (e.g. `rerank_score`) are preserved |
| `answer` | The generated answer; `null` in a retrieval-only run |
| `extra` | The pipeline's trace data for that question (`Trace.extra`): reranker status, expanded queries, vector store... |
| `retrieval` | The question's retrieval measurements; `null` for a question with no expected document (unanswerable). `rank: null` = not found |
| `answer_metrics` | Answer measurements; `null` if no answer was generated |
| `answer_metrics.correct` | The final verdict (`true` / `false` / `null` = could not be measured) |
| `answer_metrics.facts` | The rule check; `null` for a question with no key facts or an unanswerable one. `missing`: those not found in the answer |
| `answer_metrics.citations` | `cited`: the citation numbers; `invalid`: out-of-range numbers; `precision`: the share of the cited chunks that contain the answer; `fact_support`: how many of the key facts that appear in the answer are attached to the correct chunk; `ok`: whether the citations are correct (`null` = cannot be measured) |
| `answer_metrics.ungrounded_numbers` | Numbers that are in the answer but appear in none of the retrieved chunks |
| `answer_metrics.judge` | The judge's verdicts and their one-sentence reasons. `correctness.verdict`: `correct` \| `partial` \| `incorrect` \| `abstained`; `faithfulness.verdict`: `faithful` \| `partial` \| `unfaithful`. `null` if the judge did not run; if `by_rule: true`, the verdict was reached by rule without asking the judge |
| `error_tags` | Error tags; an empty list = no problem. The first tag is the main cause |
| `error` | The error text if the question could not be run |

### `POST /api/evaluation/runs/{id}/cancel`

A queued run becomes `cancelled` immediately. A running run is stopped by interrupting the LLM call in progress; the results written up to that point and their summary (`metrics`) remain. Response: the run object (the status may still show `running` for a short while; `cancel_requested: true`). `409` the run has already finished; `404` it does not exist.

### `DELETE /api/evaluation/runs/{id}`

`204`; deletes it together with its results. `409` the run is in progress (cancel it first); `404` it does not exist.

### `GET /api/evaluation/runs/{id}/export?format=json|markdown`

- `json` (default): `{"run": <run object>, "results": [<result>...]}`, as a file (`Content-Disposition: attachment`).
- `markdown`: a readable report (`text/markdown`) with the sections `Search metrics`, `Answer quality`, `Breakdown by question type`, `Stage latencies`, `Error types` (with examples) and `Results per question`. Rates are written as `27/30 (90%)` and averages with a decimal point (`0.950`). The raw reports under `docs/evaluation-runs/` were generated before the labels became English and use Turkish labels, a decimal comma and `%90`.

---

## Comparison

### `GET /api/evaluation/compare?base={id}&candidate={id}`

`candidate` relative to `base`. Questions are matched by their text (two runs from different datasets can also be compared; only the shared questions are counted).

```json
{
  "base": {"id": "...", "name": "hibrit", "status": "completed", "dataset_name": "mavikuyu-60", "options": {}, "models": {}, "config": {}, "created_at": "...", "duration_ms": 1830.2},
  "candidate": {"id": "...", "name": "vektör", "...": "..."},
  "option_changes": {"mode": {"base": "hybrid", "candidate": "vector"}},
  "same_retrieval": false,
  "metrics": [
    {"metric": "retrieval.hit_at_1", "base": 0.9038, "candidate": 0.8846, "delta": -0.0192, "better": false},
    {"metric": "retrieval.mrr", "base": 0.9471, "candidate": 0.9359, "delta": -0.0112, "better": false},
    {"metric": "latency.search_ms.p50", "base": 6.1, "candidate": 2.4, "delta": -3.7, "better": true}
  ],
  "questions": {
    "matched": 60,
    "only_in_base": [],
    "only_in_candidate": [],
    "retrieval": {"improved": 3, "regressed": 5, "same": 44},
    "answer": {"improved": 0, "regressed": 0, "same": 0},
    "improved": [
      {"position": 19, "question": "MK-SEC-2026-014 hangi sürümde giderildi?", "question_type": "code",
       "retrieval": "improved", "answer": null,
       "base": {"rank": 2, "correct": null, "error_tags": []},
       "candidate": {"rank": 1, "correct": null, "error_tags": []}}
    ],
    "regressed": []
  }
}
```

| Field | Meaning |
|---|---|
| `option_changes` | The fields that differ in the two runs' resolved options |
| `same_retrieval` | Whether the retrieved chunks are identical (equal fingerprint) |
| `metrics[]` | Every shared metric: rates are 0–1, latencies are in ms. `delta` = candidate − base. `better`: `true` improvement, `false` regression, `null` unchanged/not measured (for latency and error counts, smaller is better) |
| `questions.retrieval` / `answer` | In how many questions the retrieval rank / answer correctness improved, regressed, stayed the same |
| `questions.improved` | Questions that improved in at least one respect and regressed in none |
| `questions.regressed` | Questions that regressed in retrieval or in the answer |
| per-question `retrieval` / `answer` | `improved` \| `regressed` \| `same` \| `null` (not measured). Retrieval: an improvement if the expected document's rank got smaller (a `null` rank = not found) |

Errors: `404` the run does not exist; `409` one of the runs has no results yet; `422` the same run was given twice.

### `GET /api/evaluation/compare/export?base=&candidate=&format=markdown|json`

The same comparison; `markdown` (default) is a readable report, `json` is the object above.

---

## Experiment grid

### `POST /api/evaluation/experiments`

```json
{
  "dataset_id": "0b0c1b0e-...",
  "name": "mod x top_k x rerank",
  "grid": {"mode": ["hybrid", "vector", "keyword"], "top_k": [3, 6, 12]},
  "configs": [{"label": "hibrit + reranker", "mode": "hybrid", "rerank": true}],
  "with_answers": false,
  "judge": true,
  "scope_to_dataset": true
}
```

| Field | Meaning |
|---|---|
| `name` | required |
| `grid` | Cartesian grid: each key is a `RagOptions` field, its value the list of values to try. The example above produces 9 configurations |
| `configs` | An explicit list of configurations; each is a `RagOptions` dictionary. The optional `label` key is the name shown in the table, not an option |
| others | The same as `POST /runs` (`with_answers`, `judge`, `judge_model`, `limit`, `question_types`, `scope_to_dataset`); applied to every configuration |

`configs` and `grid` can be given together; `configs` runs first, then the grid. At most 64 configurations. The configurations run one by one, in the order given.

If a configuration contains a field that is not in `RagOptions` or an invalid value, or if it is identical to a configuration earlier in the list, it is **not run**: it is recorded as a row with `status: "skipped"` and the reason is written to `skipped[].reason` and `rows[].note`; the others are not affected.

Response `202`: the experiment object (below). Errors: `404` the dataset does not exist; `422` no configurations at all, more than 64, an empty grid axis, no question matches the selection.

### `GET /api/evaluation/experiments/{id}`

```json
{
  "id": "2a4b134e-...",
  "created_at": "2026-12-26T09:30:00+00:00",
  "name": "mod x top_k x rerank",
  "dataset_id": "0b0c1b0e-...",
  "dataset_name": "mavikuyu-60",
  "config": {"with_answers": false, "judge": true, "grid": {"mode": ["hybrid", "vector", "keyword"], "top_k": [3, 6, 12]}, "configs": null},
  "status": "running",
  "progress": {"runs_finished": 4, "runs_total": 10, "questions_done": 250, "questions_total": 540},
  "skipped": [
    {"label": "no_such_option=1", "requested_options": {"no_such_option": 1}, "reason": "Option not in RagOptions: no_such_option (valid fields: ...)"}
  ],
  "rows": [
    {
      "run_id": "8a44e9ab-...",
      "position": 1,
      "label": "mode=\"hybrid\", top_k=3",
      "status": "completed",
      "requested_options": {"mode": "hybrid", "top_k": 3},
      "options": {"mode": "hybrid", "top_k": 3, "...": "..."},
      "progress_done": 60, "progress_total": 60,
      "k": 3,
      "hit_at_1": {"rate": 0.9, "count": 47, "total": 52},
      "hit_at_3": {"rate": 0.98, "count": 51, "total": 52},
      "hit_at_k": {"rate": 0.98, "count": 51, "total": 52},
      "mrr": 0.94, "ndcg": 0.93, "recall": 0.93,
      "context_has_answer": {"rate": 0.9, "count": 47, "total": 52},
      "accuracy": null, "faithfulness": null, "citation_accuracy": null, "abstention": null,
      "retrieval_ok_answer_wrong": null,
      "search_p50_ms": 5.2, "total_p50_ms": 24.0, "total_p95_ms": 41.0,
      "duration_ms": 1830.2,
      "note": null
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `status` | `running` (there is a queued/running run), `completed` (at least one completed), `failed`, `cancelled`, `skipped` (all were skipped) |
| `rows[]` | One row per configuration, in request order. For details, `GET /runs/{id}` with the `run_id` |
| `rows[].note` | The reason for skipping, the error, the pipeline's notes (e.g. `rerank.error: ... (60 questions)`) and a warning if the retrieval results are identical to an earlier row (`Search results identical to "<label of that row>"`; the option may have had no effect) |
| answer metrics | Filled only in `with_answers` experiments |

Progress is followed by polling this endpoint. `404` the experiment does not exist.

### `GET /api/evaluation/experiments`

Query: `limit`, `offset`.

```json
{"items": [{"id": "...", "created_at": "...", "name": "mod x top_k", "dataset_id": "...", "dataset_name": "mavikuyu-60", "run_count": 10, "completed": 9, "active": 0, "skipped": 1, "failed": 0}], "total": 1, "limit": 20, "offset": 0}
```

### `POST /api/evaluation/experiments/{id}/cancel`

Cancels all of the experiment's queued and running runs; the completed ones remain. Response: the experiment object. `404` the experiment does not exist.

### `DELETE /api/evaluation/experiments/{id}`

`204`; deletes it together with its runs and their results. `409` the experiment is in progress; `404` it does not exist.

### `GET /api/evaluation/experiments/{id}/export?format=json|markdown`

`json`: the experiment object above. `markdown`: a single table with the columns `#`, `Configuration`, `Status`, `Hit@1`, `Hit@3`, `Hit@K`, `MRR`, `nDCG`, `Recall`, `Context complete`, `Correctness`, `Faithfulness`, `Citation`, `p50 total (ms)`, `Note`.

---

## Behaviour notes

- **Queue:** runs are processed in the API process by a single worker, in creation order. If the process restarts, an unfinished run continues from where it stopped, skipping the questions already written. Runs whose process has died completely (no heartbeat for 30 minutes) are marked `failed`.
- **Command line:** runs and experiments made with `scripts/eval.py --save` are written to the same tables and are visible through these endpoints (the `worker` field is `...:cli`). They do not enter the API queue; a cancel request only sets the flag.
- **Reproducibility:** answer generation uses `temperature`; in two runs of the same configuration the answers to a few questions can differ. Retrieval is deterministic (with the same documents the `fingerprint` comes out the same).
- **Duration:** a retrieval-only run takes a few seconds for 60 questions; answer + judge takes a few seconds per question and takes longer when the GPU is shared.
