# Documentation

This folder contains the documentation of the RagLLM backend. For setup and an overview, read [../README.md](../README.md) first.

## Where to start

- To learn how the project is built and why it is built that way: [architecture.md](architecture.md)
- To see how well the system works: [evaluation-baseline.md](evaluation-baseline.md)
- To see how the retrieval defaults were chosen: [retrieval-experiments.md](retrieval-experiments.md)
- To call an endpoint: the relevant file under [api/](api/)

## Architecture and measurements

| Document | Content | When to read |
|---|---|---|
| [architecture.md](architecture.md) | Component diagram, document upload and question-answering sequences, data model, pipeline stages, design decisions and trade-offs, known limitations | Before going into the code; when looking for the reasoning behind a decision |
| [evaluation-baseline.md](evaluation-baseline.md) | Retrieval and answer quality of the default configuration on the 60-question set, mode × `top_k` comparison, breakdown by question type, error types, latencies, what was not measured | When comparing a change against the "before" numbers |
| [retrieval-experiments.md](retrieval-experiments.md) | Before/after measurements of the retrieval features: weighted RRF grid, `ts_rank_cd` and BM25, reranker (GPU/CPU, VRAM), query expansion, Qdrant; the reasoning behind each default | When asking why a retrieval setting has the value it has |
| [evaluation-runs/baseline-60.md](evaluation-runs/baseline-60.md) | Raw report of the baseline run: question-by-question results and the generated answers | When looking at why a single question came out wrong |
| [evaluation-runs/grid-mode-topk.md](evaluation-runs/grid-mode-topk.md) | Raw table of the mode × `top_k` experiment grid | When verifying the source of the table in the baseline |

The files under `evaluation-runs/` are raw historical output and are not edited. They were produced before the report labels and command-line output became English, so their headings and labels are Turkish (`İsabet@1` = Hit@1, `Doğruluk` = Correctness, `Hakem` = Judge) and their numbers use a decimal comma and `%96` style. Reports generated today have English labels, a decimal point and `96%` style.

The two measurement documents were produced with different scripts and count hits differently. `evaluation-baseline.md` (`scripts/eval.py`) accepts all of the expected documents in multi-document questions; `retrieval-experiments.md` (`scripts/bench_retrieval.py`) looks at a single expected document for each question. The default hybrid shows 50/52 in one and 44/52 in the other; this difference in counting is one of the reasons (the two measurements were taken at different times, and the difference was not fully broken down). Compare each document's tables within that document.

## API

The base address is `http://localhost:8000`. There is no authentication. On the running service the interactive schema is at `/docs`.

| Document | Endpoints |
|---|---|
| [api/ingestion.md](api/ingestion.md) | `/api/documents` (upload, URL, text, listing, re-index, retry, text, statistics), `/api/documents/{id}/chunks`, `/api/chunks/{id}`, `/api/collections` |
| [api/retrieval.md](api/retrieval.md) | `/api/search`, `/api/search/detail`, `/api/search/config`, `/api/vector-stores` (status, Qdrant sync and rebuild); the full list of retrieval options |
| [api/chat.md](api/chat.md) | `/api/chat` and the NDJSON events, `/api/conversations`, `/api/settings`, `/api/models`, `/api/messages/{id}/feedback`, `/api/feedback`, `/api/stats`, `/api/traces` |
| [api/evaluation.md](api/evaluation.md) | `/api/evaluation`: datasets, runs, comparison, experiment grid, export |

`GET /api/health` is not described in a separate document: it returns whether the models are ready (`embed_ready`, `llm_ready`) and the router modules that could not be loaded (`router_errors`).

## Documents outside this folder

| Document | Content |
|---|---|
| [../README.md](../README.md) | Setup, architecture summary, features, measurement summary, tests, troubleshooting, experiments to try, rules for adding a new feature |
| [../eval/README.md](../eval/README.md) | Evaluation set: question format, question types, `scripts/eval.py` flags, definitions of the metrics, limitations, adding questions |
| The descriptions at the top of the `scripts/*.py` files | Options and example commands of the `eval.py`, `bench_retrieval.py` and `bench_hnsw.py` scripts |

## Keeping the documentation up to date

- Only the numbers of measurements that were actually run are written into the measurement documents. A comparison that was not run is marked as "not measured".
- When a new endpoint or field is added, the relevant `api/*.md` file is updated.
- When a default changes, its reasoning is written into `retrieval-experiments.md` or `evaluation-baseline.md`, and the decision itself into `architecture.md`.
