# Retrieval experiments (wave 1)

This document describes the measured before/after result of every feature added to the retrieval pipeline and why the defaults were chosen. The measurements were taken with `scripts/bench_retrieval.py`, through the same retrieval stages as chat (`app.rag.pipeline.search`); no answers were generated.

## Measurement setup

- **Set:** `eval/docs` (10 documents, 30 chunks; 5 Turkish, 5 English). Two question sets were used:
  - **A (30 questions):** the original questions of wave 0 (`git show HEAD:eval/questions.jsonl`). The settings were chosen on this set.
  - **B (22 questions):** the questions carrying `expected_file` that the evaluation worker added in wave 1 (everything after line 31 in `eval/questions.jsonl`; mostly multi-part and comparative questions). It was **not used** in choosing the settings; it was held out to see whether the chosen setting carries over to other questions. Tables that say "52 questions" are A + B.
- **Counting note (26 December 2026):** The tables in sections 1–5 were taken with the script's old counting: for multi-document questions only `expected_file` was counted, so the hits look about 6 questions lower than the `scripts/eval.py` baseline (hybrid 44/52, 50/52 with the new counting). The script was fixed; only the store table in section 6 was re-measured with the new counting. The **differences** between configurations in sections 1–5 are valid; the absolute numbers must not be compared with the baseline.
- **Measures:** Hit@K (correct document in the top K chunks), MRR (K=6). The measurement is at document level. Some questions in set B rely on two documents at once but carry a single `expected_file`; for these questions "rank 2" usually means that the other correct document is at rank 1.
- **Hardware:** RTX 4070 Ti 12 GB, `bge-m3` (embedding), `gemma3:4b` (query expansion), `BAAI/bge-reranker-v2-m3` (reranker, GPU, float16).
- **Noise:** One question is 3.3 points in A and 1.9 points in the 52 questions. During the measurements three other workers were using the same GPU and database; latencies may vary by ±30%. Differences of 1 question are an indication of direction, not a result.

To reproduce:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.bench_retrieval --preset modes --preset rerank --preset expansion --preset stores
```

`--first 30` measures only set A, `--skip 30` only set B; `--config "ad:anahtar=değer,..."` (name:key=value,...) adds a single configuration. The options are listed at the top of the script.

## Summary

| Configuration (52 questions) | Hit@1 | Hit@3 | Hit@6 | MRR | Retrieval latency (p50) |
|---|---|---|---|---|---|
| Wave 0 hybrid (RRF k=60, 1:1) | 37/52 | 46/52 | 49/52 | 0.802 | ~15 ms |
| Vector only | 43/52 | 52/52 | 52/52 | 0.913 | ~19 ms |
| **New default hybrid** (k=2, keyword 0.3) | 44/52 | 52/52 | 52/52 | 0.920 | ~17 ms |
| New hybrid + reranker (20 candidates) | 46/52 | 52/52 | 52/52 | 0.939 | ~91 ms |

Latency: embedding + search (+ reranker), excluding answer generation. The wave 0 row is the sum of the A (23/30; 0.829) and B (14/22; 0.765) measurements.

Note: when A and B are measured separately, vector only gives 27 + 17 = 44 questions and the new hybrid 28 + 17 = 45; in the later runs where the two were measured together (this table and the reranker and query expansion tables) they give 43 and 44. In between, other workers' documents were added to the database; in that case the script restricts retrieval to the evaluation documents, yet a difference of 1 question remained and its cause could not be isolated. Compare the tables within themselves.

On set A only (the acceptance criterion): wave 0 hybrid 23/30, MRR 0.829 → new default **28/30, MRR 0.967**; vector only 27/30, MRR 0.950.

Chosen defaults: `mode=hybrid`, `rrf_k=2`, `vector_weight=1.0`, `keyword_weight=0.3`, `keyword_ranker=ts_rank_cd`, `candidates=30`, `rerank=false` (turned on with a single setting), `query_expansion=none`, `vector_store=pgvector`. The reasons are below.

## 1. Why hybrid was worse than vector

The baseline (set A, K=6), reproduced exactly with the new code:

| Mode | Hit@1 | Hit@3 | Hit@6 | MRR |
|---|---|---|---|---|
| `vector` | 27/30 | 30/30 | 30/30 | 0.950 |
| `keyword` (`ts_rank_cd`) | 19/30 | 24/30 | 24/30 | 0.700 |
| `hybrid`, RRF k=60, weights 1:1 (wave 0) | 23/30 | 26/30 | 29/30 | 0.829 |

Looking question by question (the vector, keyword and hybrid rank of each question), the same thing happens in all 7 questions that hybrid loses:

| Question | vector | keyword | hybrid (wave 0) |
|---|---|---|---|
| Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm? | 2 | 11 | 4 |
| How many days per week can office staff work from home? | 1 | none | 11 |
| Ağ geçidini fabrika ayarlarına döndürmek için düğmeye kaç saniye basmalıyım? | 1 | none | 5 |
| XR-2040 sensörüm bozulursa kaç ay boyunca ücretsiz onarım hakkım var? | 1 | 3 | 2 |
| My work laptop was stolen. How quickly do I have to tell the security team? | 1 | none | 3 |
| Yedeklerin ne kadar süreyle saklandığını öğrenebilir miyim? | 1 | 9 | 3 |
| Kendi arabamla iş seyahatine çıkarsam kilometre başına ne kadar ödenir? | 1 | 10 | 4 |

There are two causes:

1. **The keyword list is wrong for these questions.** The question does not use the same words as the document, or is in another language. The matching words are words that occur everywhere, such as "kaç" (how many), "kadar" (as much as), "iş" (work), "ay" (month), "work"; because `ts_rank_cd` does not look at whether a term is rare, it counts these at the same value as a distinctive code like `MK-DIN35` and puts irrelevant chunks on top.
2. **Equal-weight RRF with k=60 gives this wrong list the same say as vector.** With k=60 the difference between ranks is very small: a chunk that is 1st in vector and does not appear in keyword at all gets `1/61 = 0.0164`; a chunk that is 3rd in vector and 1st in keyword gets `1/63 + 1/61 = 0.0323`. That is, **every chunk that appears in both lists beats a chunk that is first in a single list**; the answer that vector found correctly drops below chunks that merely have a weak word match.

The places where hybrid wins are codes: `MK-SEC-2026-014 hangi sürümde giderildi?` and "Ekip planının aylık ücreti nedir?" are ranked 2nd in vector and 1st in keyword.

## 2. Weighted RRF

A chunk's score is now `Σ weight / (rrf_k + rank)`. Three settings were tried: `rrf_k`, `keyword_weight` (vector weight fixed at 1) and the keyword ranking formula. Hit@1 / MRR:

**Set A (30 questions), `ts_rank_cd`:**

| `rrf_k` \ `keyword_weight` | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|
| 2 | 27 / 0.950 | 27 / 0.950 | **28 / 0.967** | 28 / 0.967 | 26 / 0.925 | 24 / 0.879 |
| 5 | 27 / 0.950 | 27 / 0.950 | 28 / 0.967 | 28 / 0.958 | 26 / 0.919 | 23 / 0.847 |
| 10 | 27 / 0.950 | 27 / 0.950 | 28 / 0.961 | 27 / 0.933 | 23 / 0.859 | 23 / 0.832 |
| 20 | 27 / 0.950 | 28 / 0.961 | 27 / 0.944 | 25 / 0.889 | 23 / 0.837 | 23 / 0.832 |
| 60 | 26 / 0.933 | 26 / 0.906 | 26 / 0.896 | 24 / 0.857 | 23 / 0.837 | 23 / 0.829 |

**Set B (22 questions, not used in choosing the settings), `ts_rank_cd`:** vector only 17/22, MRR 0.886.

| `rrf_k` \ `keyword_weight` | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 1.0 |
|---|---|---|---|---|---|---|
| 2 | 17 / 0.886 | 17 / 0.879 | **17 / 0.879** | 17 / 0.879 | 15 / 0.820 | 14 / 0.788 |
| 5 | 17 / 0.886 | 17 / 0.879 | 16 / 0.856 | 16 / 0.841 | 14 / 0.784 | 14 / 0.773 |
| 10 | 17 / 0.879 | 16 / 0.852 | 16 / 0.841 | 15 / 0.804 | 14 / 0.773 | 14 / 0.765 |
| 20 | 16 / 0.852 | 16 / 0.841 | 15 / 0.803 | 15 / 0.795 | 14 / 0.773 | 14 / 0.765 |
| 60 | 16 / 0.827 | 15 / 0.795 | 15 / 0.795 | 15 / 0.795 | 14 / 0.773 | 14 / 0.765 |

Findings:

- The direction is the same in both sets: **the result improves as the keyword weight drops and as k gets smaller.** The bottom-right corner (the wave 0 setting) is the worst, the top-left region the best.
- The best region is not a point but a plateau: `rrf_k` 2–5, `keyword_weight` 0.3–0.5. In A it beats vector by 1 question (28 versus 27); in B Hit@1 is the same (17) and MRR is 0.007 lower (in one question the correct document drops from rank 2 to rank 3). On the 52 questions the new hybrid gets 44, vector 43.
- **Honest conclusion:** on this set hybrid's advantage over vector is 1 question, i.e. at noise level. The real gain is that hybrid is no longer **worse** than vector: compared with wave 0, +5 questions in A (23 → 28) and +7 on the 52 questions (37 → 44).

**Chosen: `rrf_k=2`, `keyword_weight=0.3`.** These values also have a plain meaning: a chunk that is 1st in vector gets `1/3 = 0.333`. A chunk that is 1st in keyword moves ahead with `1/4 + 0.3/3 = 0.350` if it is 2nd in vector; if it is 3rd in vector it cannot, with `1/5 + 0.1 = 0.300`. That is, keyword retrieval only **arbitrates between vector's top two candidates**; this is exactly what is needed for questions with codes, while weak matches cannot displace vector's first. `tests/unit/test_retrieval_fusion.py` tests this behavior.

For the UI and the API: `vector_weight`, `keyword_weight` and `rrf_k` can be set per request; `rrf_k=60, keyword_weight=1` gives the wave 0 behavior exactly.

## 3. Keyword ranking: `ts_rank_cd` and BM25

`keyword_ranker=bm25` computes BM25 over the same stems (inside SQL; k1=1.2, b=0.75): a rare stem gets a high weight, a stem that occurs in every chunk a low one.

| Keyword only | A: Hit@1 | A: Hit@3 | A: Hit@6 | A: MRR | B: Hit@1 | B: Hit@6 | B: MRR | Search p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `ts_rank_cd` | 19/30 | 24/30 | 24/30 | 0.700 | 12/22 | 19/22 | 0.663 | 1.9 / 3.4 ms |
| `bm25` | 17/30 | 21/30 | 26/30 | 0.662 | 14/22 | 18/22 | 0.716 | 6.0 / 11.8 ms |

- The expectation was that BM25 would win by a clear margin; **it did not.** In A it raises Hit@6 (24 → 26: it gets the correct document into the list for questions that `ts_rank_cd` could not find at all) but lowers Hit@1 (19 → 17); in B, conversely, it raises Hit@1. There is no clear winner.
- Possible cause: in a 30-chunk set the discriminating power of IDF is limited (the weight difference between the rarest stem and a stem that occurs in 15 chunks is about 4×), whereas `ts_rank_cd` rewards the proximity of the matching words to each other, and this helps more for short questions with codes. On a larger and more scattered set the result may change; not measured.
- Inside hybrid (with weight 0.3) the two formulas give the same result: both 27–28/30 in A.
- The BM25 query is about 3 times slower (it expands the stems of every matching chunk).

**Chosen: `ts_rank_cd`** (faster; the gain was not proven). BM25 remains as an option, and Qdrant's sparse vectors use the same formula.

## 4. Reranker

`BAAI/bge-reranker-v2-m3` (multilingual cross-encoder), in a separate service (`reranker`: Hugging Face text-embeddings-inference). Retrieval fetches the first `rerank_candidates` chunks, the reranker scores the question–chunk pairs, and the first `top_k` remain.

| Configuration (52 questions) | Hit@1 | Hit@3 | Hit@6 | MRR | rerank p50 / p95 | total p50 / p95 |
|---|---|---|---|---|---|---|
| `vector` | 43/52 | 52/52 | 52/52 | 0.913 | - | 18.7 / 33.4 ms |
| `vector` + rerank (20 candidates) | 46/52 | 52/52 | 52/52 | 0.939 | 71.0 / 83.8 ms | 87.7 / 103.8 ms |
| `hybrid` (new default) | 44/52 | 52/52 | 52/52 | 0.920 | - | 16.5 / 27.3 ms |
| `hybrid` + rerank (10 candidates) | 46/52 | 52/52 | 52/52 | 0.939 | 49.7 / 57.7 ms | 67.3 / 84.4 ms |
| `hybrid` + rerank (20 candidates) | 46/52 | 52/52 | 52/52 | 0.939 | 73.8 / 91.9 ms | 91.4 / 115.3 ms |
| `hybrid` + rerank (30 candidates) | 46/52 | 52/52 | 52/52 | 0.939 | 92.2 / 98.5 ms | 107.3 / 118.4 ms |
| `keyword` + rerank (20 candidates) | 41/52 | 46/52 | 46/52 | 0.833 | 51.0 / 74.6 ms | 54.0 / 78.9 ms |

"Total": embedding + search + reranker (excluding answer generation). Each question was run 2 times.

- The reranker raises Hit@1 by +2/+3 questions (44 → 46; 43 → 46 relative to vector), and it does so regardless of which retrieval it is put on top of: vector and hybrid arrive at the same point (46/52). Of the 8 questions that are not at rank 1 in hybrid without the reranker, 6 are set B questions that rely on two topics or two documents; which 6 questions remain after the reranker could not be looked at.
- **The number of candidates makes no difference on this set** (10, 20, 30 give the same result): the correct document is already in the top 3. Latency grows linearly with the candidates (10 candidates ~50 ms, 30 candidates ~92 ms). The default is 20: it leaves headroom for larger sets and stays under 100 ms.
- The reranker cannot bring back what is not in the candidate set: `keyword` + rerank stays at 46/52 on Hit@6 (the 6 questions keyword retrieval cannot find). Hit@1, however, rises from 31 to 41.
- Because answer generation takes 2–10 seconds, the extra ~75 ms of latency is not noticeable in chat.

### GPU or CPU

| | GPU (`89-1.8` image, float16) | CPU (`cpu-1.8` image) |
|---|---|---|
| 10 / 20 / 30 candidates, p50 | 55 / 74 / 97 ms | could not be measured (see below) |
| 10 / 20 / 30 candidates, p95 | 73 / 95 / 118 ms | - |
| VRAM | about 1.6 GB | 0 |
| Startup (after the model has been downloaded) | ~10 s | with the default setting, not ready after more than 10 minutes |

The GPU measurement was made directly against the service (`POST /rerank`, 5 questions × 6 repetitions). VRAM: the `nvidia-smi` total was 1565 MiB before the reranker started and 3864 MiB with the reranker and `bge-m3` (664 MiB) loaded; the difference is about 1.6 GB.

The CPU attempt failed and produced no numbers: the `cpu-1.8` image runs this model on the CPU with the Candle backend (service log: "Starting Bert model on Cpu"); with the default setting the warm-up took more than 10 minutes and did not finish, and after starting with `--max-batch-tokens 1024` a single 10-candidate request did not return within 5 minutes. During this attempt Docker Desktop's virtual machine hit its memory limit and became unresponsive (other workers' jobs were also running at the same time; its share could not be isolated). **Conclusion: on this machine a CPU reranker is not usable; the decision is GPU.**

### Why it is off by default

The reranker gives the best measured result, but `RERANK=false` was kept:

- Measured: while the query expansion experiment was running (LLM, embedding and reranker in use at the same time) the `nvidia-smi` total was 7886 MiB; about 1.5 GB of that is the desktop. So the three models together hold about 6.3 GB (reranker 1.6 + `bge-m3` 0.7 + the remaining roughly 4 GB `gemma3:4b`). Which models were loaded in Ollama at that moment could not be verified separately (other workers were using the GPU too), so the breakdown is approximate.
- According to the task definition, desktop applications use 1–6 GB of VRAM. With the desktop at 1.5 GB the total of ~7.9 GB fits comfortably; with the desktop at 6 GB, 6 + 6.3 = 12.3 GB exceeds 12 GB (without the reranker, 10.7 GB fits). When it is exceeded, Ollama moves the model partly to the CPU and answers slow down noticeably. It was not left on because the criterion "do not make a configuration that does not fit in 12 GB the default" is not met in the worst case.
- Turning it on is a single setting: `RERANK=true` in `.env` (or `options.rerank=true` per request). Turning it on is recommended if free VRAM is more than 2 GB.

When the service is down: the backend starts, `rerank=true` requests complete without the reranker, and `extra.rerank = {"applied": false, "error": "..."}` is written to the trace. After a connection is refused it is not retried for 10 seconds (so that not every request has to wait).

## 5. Query expansion

| Configuration (52 questions) | Hit@1 | Hit@3 | Hit@6 | MRR | expansion p50 |
|---|---|---|---|---|---|
| `vector` / `none` | 43/52 | 52/52 | 52/52 | 0.913 | - |
| `vector` / `multi_query` (3 extra queries) | 38/52 | 52/52 | 52/52 | 0.859 | ~600 ms |
| `vector` / `hyde` | 43/52 | 52/52 | 52/52 | 0.913 | ~1200 ms |
| `hybrid` / `none` | 44/52 | 52/52 | 52/52 | 0.920 | - |
| `hybrid` / `multi_query` | 42/52 | 52/52 | 52/52 | 0.904 | ~600 ms |
| `hybrid` / `hyde` | 44/52 | 51/52 | 52/52 | 0.918 | ~1200 ms |

LLM `gemma3:4b`, temperature 0. The HyDE rows also search with the vector of the original question (`HYDE_KEEP_ORIGINAL=True`). HyDE's p95 latency went up to 13 seconds (other jobs sharing the GPU, and model loading).

- **`multi_query` hurts on this set** (−5 questions in vector, −2 in hybrid). Questions that dropped from rank 1 in vector: "Ağ geçidini fabrika ayarlarına döndürmek...", "XR-3100 endüstriyel monitörün garanti süresi...", "My work laptop was stolen...", "XR-2040 hangi pillerle çalışır...", "Ziyaretçilere hangi renkte yaka kartı takılıyor?"; no question moved up to rank 1. Possible cause (the generated queries were not inspected one by one): the questions are already clear and close to the document's words; because the rewritten forms vote equally with the original question, three slightly more general queries can drown out one sharp query.
- **HyDE is neutral:** the total is the same, but the questions it wins and loses are different. In vector it moves four questions up to rank 1 ("Aldığım cihazdan vazgeçtim...", "MK-SEC-2026-014 hangi sürümde giderildi?", "Ekip planının aylık ücreti nedir?", "Bir çalışan şirket kredi kartını kaybederse...") and moves four questions down to rank 2 ("XR-2040'ın pilleri yaklaşık kaç ay dayanır?", "My work laptop was stolen...", "Telefonuma uyarı mesajları düşmüyor...", "What is the MK-CAL-KIT used for?"). Possible cause: when the hypothetical answer hits the right topic it resembles the answer chunk more than the question does; when it makes up a wrong detail it drifts to a neighboring document.
- Both add one LLM call per question (0.6–1.2 s).
- First attempts were made at lowering the equal weight (`expansion.VARIANT_WEIGHT`) and at searching with the hypothetical answer only (`HYDE_KEEP_ORIGINAL=False`), but during the measurement the database contained other workers' documents and Ollama crashed once; those numbers are not included here because they are not reliable. Direction: a lower weight recovers `multi_query` somewhat, while HyDE alone makes things markedly worse (which is why the original question is kept).

**Chosen: `query_expansion=none`.** On this set there is no gain, and there is a cost. The situation where expansion is expected to help is rare in this set: questions that are short, vague or far from the document's language. The feature can be turned on per request and the generated queries are written to the trace; to try it on your own documents use `--preset expansion`.

## 6. Second vector store: Qdrant

Architecture: the PostgreSQL `chunks` table is the source of truth. In Qdrant each chunk is a point (id = `chunks.id`) carrying a `dense` vector (cosine) and a BM25-weighted `sparse` vector; the text is not written to Qdrant. Synchronization is independent of the document processing code: the trigger on `chunks` sends a `NOTIFY`, the backend listens and, by comparing ids, writes the missing ones and deletes the extra ones (the embedding is not recomputed; the vector in PostgreSQL is copied).

Verified (the development instance on 8011):

- 30 chunks were synchronized at startup; `POST /api/vector-stores/qdrant/rebuild` rebuilt the 30 points in 571 ms.
- For the same question pgvector and Qdrant returned the same chunks with the same similarity score (e.g. "XR-2040 pil omru": first chunk 0.593).
- Qdrant's sparse search and the BM25 query in PostgreSQL gave the same score (for the same question, the first two chunks 7.818 and 7.094): the formula and the stems are the same on both sides.
- Qdrant's own hybrid (`native_hybrid`: dense + sparse, RRF on the server) works.

### Measurement: two stores, 52 questions (26 December 2026, lead)

Command: `bench_retrieval --preset stores --preset ef --repeat 3`. Raw output of the first measurement (old counting, before the Qdrant fix): [evaluation-runs/bench-stores-hnsw.txt](evaluation-runs/bench-stores-hnsw.txt).

The table below is the measurement after two fixes: the script now counts all expected documents for multi-document questions (the same counting as `scripts/eval.py`), and the Qdrant client does not request compression. The hits are from a single run, the times from the `--repeat 3` measurement.

| Configuration | Hit@1 | Hit@3 | MRR | Search p50 / p95 (ms) |
|---|---|---|---|---|
| pgvector / vector | 49/52 | 52/52 | 0.971 | 2.5 / 3.5 |
| qdrant / vector | 49/52 | 52/52 | 0.971 | 3.7 / 5.3 |
| pgvector / hybrid | 50/52 | 52/52 | 0.981 | 3.0 / 5.2 |
| qdrant / hybrid (RRF on the application side) | 50/52 | 52/52 | 0.981 | 4.3 / 6.1 |
| qdrant / hybrid (Qdrant's own hybrid) | 43/52 | 51/52 | 0.901 | 5.7 / 8.0 |

- **The hits are the same:** with the same embedding and the same distance measure, the two stores give the same ranking (expectation confirmed). The numbers are also the same as the `scripts/eval.py` baseline (hybrid 50/52, vector 49/52).
- **Qdrant's own hybrid is worse** (43/52 versus 50/52): the RRF on the server is unweighted; the gain of the application-side weighted RRF (keyword 0.3) is not there.
- **Qdrant was about 45 ms slower in the first measurement; the cause was found and fixed.** Qdrant writes the compressed (gzip) response in two pieces; while the client waits for the second piece, TCP delayed ACK kicks in, and every request waited about 40 ms. The server's own time was 0.6 ms; a 5-result request (which fits in a single piece) took 2 ms, a 30-result request 44 ms. The client no longer requests compression (`accept-encoding: identity`); search p50 dropped from 45.5 ms to 3.7 ms.
- `ef_search` 10 / 40 / 200 changed no result: at 30 chunks both stores effectively do a full scan.

### Measurement: HNSW parameters, 10,000 synthetic vectors

Command: `bench_hnsw` (1024 dimensions, 100 clusters, 100 queries, recall@10). Selected rows; the full set is in the raw output.

| Store | m / ef_construction | ef_search | Build (s) | recall@10 | p50 (ms) |
|---|---|---|---|---|---|
| pgvector | full scan | – | – | 1.000 | 24.1 |
| pgvector | 8 / 32 | 10 | 1.4 | 0.797 | 0.67 |
| pgvector | 8 / 32 | 40 | 1.4 | 0.969 | 0.97 |
| pgvector | 16 / 64 | 10 | 3.2 | 0.978 | 0.72 |
| pgvector | 16 / 64 | 40 | 3.2 | 1.000 | 0.93 |
| pgvector | 32 / 128 | 40 | 11.4 | 1.000 | 1.13 |
| qdrant | full scan | – | – | 1.000 | 5.3 |
| qdrant | 8 / 32 | 10 | 8.4 | 0.784 | 2.00 |
| qdrant | 16 / 64 | 40 | 8.3 | 0.999 | 2.15 |
| qdrant | 16 / 64 | 100 | 8.3 | 1.000 | 1.95 |

- At 10,000 vectors HNSW brings the pgvector full scan down from 24 ms to under 1 ms; the price is neighbors missed with low `m` and `ef_search` (m=8, ef=10: recall 0.80).
- The defaults (m=16, ef_construction=64, ef_search=40) give recall ≥ 0.999 in both stores; m=32 makes the build 3–4 times longer and brings no gain at this size.
- The data is synthetic (clustered random vectors); on real document embeddings the numbers may differ.

### pgvector retrieval: three queries instead of a single SQL

To be able to carry multiple queries and the second store, the fusion was moved from SQL to Python; hybrid retrieval is now three queries (vector candidates, keyword candidates, chunk texts; the first two concurrent). Search stage latency (p50 / p95): wave 0 single SQL 2.4 / 3.2 ms (set A) → now 3.1 / 5.8 ms (52 questions). Negligible next to embedding (12–19 ms) and answer generation.

## Defaults and their reasons

| Setting | Value | Why |
|---|---|---|
| `mode` | `hybrid` | With the new weights it is not worse than vector (A: 28 versus 27; 44 versus 43 on the 52 questions), and keyword arbitration is kept for questions containing a code or product name. |
| `rrf_k`, `keyword_weight` | 2, 0.3 | Inside the best region in both sets; its meaning can be explained (section 2). |
| `keyword_ranker` | `ts_rank_cd` | The BM25 gain was not proven; 3 times slower. |
| `candidates` | 30 | Not changed; because the set is 30 chunks its effect cannot be measured on this set. |
| `rerank` | off (`RERANK=false`) | Gives the best result (+2–3 questions, ~75 ms) but does not fit in VRAM in the worst case; turned on with a single setting. |
| `rerank_candidates` | 20 | Same result from 10 to 30; 20 leaves headroom for larger sets, <100 ms. |
| `query_expansion` | `none` | `multi_query` hurts, `hyde` is neutral; both add 0.6–1.2 s. |
| `vector_store` | `pgvector` | Source of truth, needs no extra service; the Qdrant comparison was not completed. |

## Limits of these measurements

- 52 questions and 30 chunks. The settings were chosen on set A and validated on B; still, they are the same 10 documents. On other documents the best weights may turn out different.
- Document-level hit: a wrong chunk from the correct document also counts as a hit. The real benefit of the reranker (bringing the correct chunk forward) cannot be seen with this measure.
- Answer quality was not measured (the evaluation worker's LLM judge is for that).
- Latencies were taken on a shared GPU and database, with few repetitions.
