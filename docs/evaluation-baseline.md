# Evaluation baseline

Measurement date: 26 December 2026. For definitions see [eval/README.md](../eval/README.md). Raw reports: [evaluation-runs/baseline-60.md](evaluation-runs/baseline-60.md) (per-question results and answers) and [evaluation-runs/grid-mode-topk.md](evaluation-runs/grid-mode-topk.md). The raw reports were generated before the report labels became English: their labels are Turkish and their numbers use a decimal comma and `%96` style. The tables below use the labels that the reports print today.

Environment: 10 documents, 30 chunks (`CHUNK_SIZE=1200`), embedding `bge-m3`, answer and judge model `gemma3:4b`, RTX 4070 Ti. Retrieval is restricted to the 10 evaluation documents with `--scope`. Each row is a **single run**; runs were not repeated to measure their spread, so differences of 1–2 questions should be treated as noise.

## Summary

- **The judge's correctness verdict agrees with the human label 96% of the time; its faithfulness verdict is unreliable** (kappa 0.40); details below.
- **With a larger answer model, accuracy rises from 75% to 93–95%** (`bonsai-2:9b`, `qwen3:8b`; same retrieval, single run). Details: "Answer model comparison".
- **Retrieval is strong; the bottleneck is the answer model.** The correct document is in the top 3 chunks for 52 of 52 questions; the answer is correct for 39 of the 52 answerable questions (75%).
- Questions where the context contained the answer but the answer was wrong: **10 / 49**.
- Citations are weak: 88% of the answers cite a source, but the citation points to the correct chunk in only 58%.
- Hybrid retrieval is no longer worse than vector (it was in wave 0), but the difference is only 1 question.

## Retrieval (60-question set; 52 questions with an expected document)

Default configuration: `mode=hybrid`, `top_k=6`, `rrf_k=2`, weights 1.0 / 0.3, `rerank=false`.

| Metric | Value |
|---|---|
| Hit@1 | 50/52 (96%) |
| Hit@3 | 52/52 (100%) |
| Hit@6 | 52/52 (100%) |
| MRR | 0.981 |
| nDCG@6 (document) | 0.986 |
| Recall@6 (expected documents) | 1.000 |
| **Chunk** containing the answer is in the top 6 | 49/52 (94%) |

### Mode × top_k

| Mode | top_k | Hit@1 | Hit@K | MRR | Chunk containing the answer is in the context |
|---|---|---|---|---|---|
| hybrid | 3 | 50/52 | 52/52 | 0.981 | 47/52 (90%) |
| hybrid | 6 | 50/52 | 52/52 | 0.981 | 49/52 (94%) |
| hybrid | 12 | 50/52 | 52/52 | 0.981 | 52/52 (100%) |
| vector | 3 | 49/52 | 52/52 | 0.971 | 47/52 (90%) |
| vector | 6 | 49/52 | 52/52 | 0.971 | 49/52 (94%) |
| vector | 12 | 49/52 | 52/52 | 0.971 | 52/52 (100%) |
| keyword | 3 | 35/52 | 43/52 | 0.734 | 35/52 (67%) |
| keyword | 6 | 35/52 | 44/52 | 0.739 | 40/52 (77%) |
| keyword | 12 | 35/52 | 47/52 | 0.745 | 43/52 (83%) |

Reading:

- Document-level hit is complete even at `top_k=3`; the gain from increasing `top_k` is at the **chunk** level: the chunk containing the answer makes it into the context 90% of the time at 3 and 100% at 12. The effect of this on answer accuracy was not measured (a longer context may strain the small model).
- Keyword-only retrieval fails to find the document at all for 5–9 of the 52 questions; cross-lingual questions and questions asked in different words cannot be found in this mode.

### Original 30 questions (comparison with wave 0)

| State | Mode | Hit@6 | MRR |
|---|---|---|---|
| Wave 0 | hybrid (k=60, weights 1:1) | 29/30 | 0.829 |
| Wave 0 | vector | 30/30 | 0.950 |
| Wave 0 | keyword | 24/30 | 0.700 |
| End of wave 1 | hybrid (new default) | 30/30 | 0.967 |
| End of wave 1 | vector | 30/30 | 0.950 |

The new hybrid weights were chosen by looking at these 30 questions; they are expected to do well on the same questions. For independent validation with held-out questions see [retrieval-experiments.md](retrieval-experiments.md).

## Answer quality (60 questions, default configuration)

| Metric | Value |
|---|---|
| Correctness (final; unanswerable questions included) | 45/60 (75%) |
| Correctness (answerable questions) | 39/52 (75%) |
| Judge: correct | 38/52 (73%) |
| Judge: faithful to the context | 54/60 (90%) |
| Rule: all numbers in the answer are in the context | 60/60 (100%) |
| Answers with a cited source | 46/52 (88%) |
| Citation points to the right chunk | 30/52 (58%) |
| Abstained on unanswerable questions | 6/8 (75%) |
| Unwarranted "no information" on an answerable question | 6/52 (12%) |
| Answer language = question language | 58/58 (100%) |

### By question type

| Type | Questions | Hit@1 | Accuracy | Citation correct |
|---|---|---|---|---|
| same words | 7 | 7/7 | 7/7 (100%) | 5/7 |
| different words | 6 | 5/6 | 5/6 (83%) | 4/6 |
| inflected | 6 | 6/6 | 5/6 (83%) | 3/6 |
| multi-part | 5 | 5/5 | 3/5 (60%) | 3/5 |
| multi-document | 8 | 8/8 | 5/8 (62%) | 3/8 |
| code / number | 8 | 7/8 | 4/8 (50%) | 3/8 |
| unanswerable | 8 | – | 6/8 (75%) | – |

The row for the 12 cross-lingual questions is in the raw report. The number of questions per type is small (5–12); the ratios only give a rough direction.

### Error types

| Error type | Questions |
|---|---|
| citation points to the wrong chunk or is invalid | 16 |
| said "not in the documents" although the information is in the context | 6 |
| judge: answer not supported by the context | 6 |
| context correct, reported fact wrong or missing | 3 |
| search did not return the chunk containing the answer | 3 |
| an answer was made up for an unanswerable question | 2 |
| answer incomplete (some of the facts are present) | 1 |

A question can receive more than one label. Examples:

- **Wrong information:** "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?" → the model said "22 iş günü" (22 working days; the correct answer is 16; the correct chunk was ranked 1st, the model read the wrong row of the table).
- **Fabrication:** "How much does the Enterprise (Kurumsal) cloud plan cost per month?" → "249 TL" (the document only has the price of the Team (Takım) plan).
- **Unwarranted abstention:** "MK-SEC-2026-014 hangi sürümde giderildi?" → "Bu bilgi yüklenen belgelerde bulunmuyor." ("This information is not in the uploaded documents."; the answer was in the context: 4.1.3).
- **Chunk missed:** "XR-2040'ın boyutları ve ağırlığı nedir?" → the correct document was retrieved, but the chunk containing the dimensions did not make it into the top 6; the model gave the dimensions of the XR-3100.
- **Off-topic answer:** "Babalık izni ve taşınma izni kaçar gündür?" → the model described the return conditions. The cause was not investigated.

### Latency (60 questions; on the GPU at the same time as the judge calls, so not optimistic)

| Stage | p50 | p95 |
|---|---|---|
| Question embedding | 61 ms | 1034 ms |
| Database search | 5 ms | 21 ms |
| First token | 3.9 s | 7.2 s |
| LLM (full answer) | 7.9 s | 26.0 s |
| Whole pipeline | 8.2 s | 26.1 s |

These numbers are markedly higher than the times in interactive use: during the run the answer and the judge used the same model in turn, and the graphics card was shared with other applications. In interactive use, first token on a warm model had been measured at 0.3–0.5 s (wave 0 smoke test).

## Answer model comparison

Same 60 questions, same retrieval (hybrid default, `top_k=6`, restricted to the set's documents); only the answer model changed. The judge is `gemma3:4b` in all three runs. One run per model (26 December 2026); saved runs: "taban: hibrit varsayilan" (baseline: hybrid default), "model: bonsai-2:9b", "model: qwen3:8b".

| Measure | `gemma3:4b` (default) | `bonsai-2:9b` | `qwen3:8b` |
|---|---|---|---|
| Accuracy, all questions (rule + abstention) | 45/60 (75%) | 57/60 (95%) | 56/60 (93%) |
| Correct on answerable questions | 39/52 | 49/52 | 48/52 |
| Judge: correct | 38/52 | 48/52 | 45/52 |
| Abstained on unanswerable question | 6/8 | 8/8 | 8/8 |
| Wrong abstention | 6/52 | 3/52 | 3/52 |
| Citation points to the correct chunk | 30/52 | 45/52 | 47/52 |
| Context correct, answer wrong | 10/49 | 0/49 | 1/49 |
| Model size in Ollama | 3.4 GB | 3.2 GB | 5.2 GB |

Reading:

- **The bottleneck was the answer model; a larger model closes it.** Retrieval is the same in all three runs (Hit@1 50/52). All 10 questions where the small model was wrong although the context was correct are correct with `bonsai-2:9b`: the wrong table row (leave after 2 years is 16 days, not 22), the off-topic answer (paternity and moving leave) and the made-up price (Enterprise (Kurumsal) plan) were fixed.
- **The remaining errors come from retrieval.** For both larger models, the 3 questions with a wrong abstention are the 3 questions where the chunk containing the answer did not make it into the top 6 (purple light, XR-2040 dimensions, IP ratings). Here the model behaves correctly by saying that the information is not in the documents; the place to fix is `top_k` or chunking.
- The difference between the two larger models (57 versus 56) is not meaningful at this set size.

Limits:

- Single run; with `temperature=0.2` a few questions may shift between repetitions.
- For the judge numbers see the reliability section below; this is why the faithfulness row was left out of the table.
- **Latency was not compared.** The baseline run was taken while the graphics card was shared with another project, the other two while the card was idle; the recorded times must not be read against each other. `qwen3:8b` performs a "thinking" step before answering.
- `bonsai-2:9b` and `qwen3:8b` had been downloaded on this machine for another project; `docker compose up` does not download them on its own. The default model was left as `gemma3:4b`. To try them, download the model and select it on the Settings page or with `LLM_MODEL`.

## Judge reliability

`eval/judge-calibration.jsonl`: 71 examples. 59 are the real answers of the baseline run above; 12 are corrupted answers in which the number in a correct answer was deliberately changed. Raw output: [evaluation-runs/judge-check.txt](evaluation-runs/judge-check.txt). Judge model `gemma3:4b`, single run.

| Verdict | Agreement | Cohen's kappa | Examples |
|---|---|---|---|
| Correctness (correct / not correct) | 96% | 0.92 | 71 |
| Correctness (4 classes) | 94% | 0.91 | 71 |
| Faithfulness to the context (faithful / not faithful) | 71% | 0.40 | 41 |

Reading:

- **The correctness verdict is usable.** 3 disagreements in 71 examples: the judge counted a correct answer as wrong because it "contains a source marker", counted an extra (and correct) detail added to a correct answer as an error, and counted an answer that only repeated the code from the question as correct.
- **The faithfulness verdict is not reliable** (kappa 0.40). There are two separate kinds of error:
  - It said "supported by the context" for answers whose number had been changed or that were attributed to the wrong product (5 of 16 examples; e.g. an answer stating a 24-month warranty instead of 36 months). To catch number errors, the rule-based number check should be used instead of the judge.
  - For 7 of the answers that only said "belgelerde bulunmuyor" ("not in the documents"), it said "not faithful", inventing claims that were not in the answer. In an evaluation run, purely abstaining answers are counted as faithful without asking the judge; this check skips that rule, which is why the error shows up here.
- Conclusion: the "Judge: faithful to the context 90%" row in the baseline is **unreliable**; the "Rule: all numbers in the answer are in the context" row is independent of the judge.

Limits of the labels:

- The labels were assigned not by a human but by the model running the project (lead); each answer was read against the reference answer.
- When the correctness labels were assigned, the judge's verdict on that answer was also visible; this may make the agreement look higher than it is.
- For the "faithful" labels the whole context was not read: it was checked (with a script) that the answer gives the same information as the reference and that the numbers in the answer occur in the context.
- The file was generated with `scripts/make_judge_calibration.js` (the labels are inside the script).

## Not measured

| Item | Status |
|---|---|
| Effect of the reranker, query expansion and a `top_k` change on **answer** accuracy | not measured (only retrieval metrics exist) |
| Spread of the same configuration across repeated runs | not measured |

## Reproducing

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --scope --answers --save --dataset mavikuyu-60 --name "taban"
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --scope --grid mode=hybrid,vector,keyword --grid top_k=3,6,12 --save --dataset mavikuyu-60 --name "mod x top_k"
```

The first command took about 30 minutes on this machine (1827 s).
