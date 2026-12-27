# Evaluation set

This folder contains a small test set for measuring two things about the pipeline: **does retrieval find the right chunk** and **does the model produce a correct, cited answer from that chunk**.

- `docs/`: 10 documents (5 Turkish, 5 English) belonging to the fictional company "Mavikuyu Teknoloji".
- `questions.jsonl`: 60 questions. The first 30 lines are the wave 0 questions (their texts, expected documents and order are unchanged; for comparison with the baseline).
- `judge-calibration.jsonl`: hand-labelled answers for testing the LLM judge. 71 examples; for the measured agreement, see the baseline document.

The measurement logic is under `app/evaluation/`; the command line is `scripts/eval.py`, the API is `app/routers/evaluation.py` ([docs/api/evaluation.md](../docs/api/evaluation.md)). The measured baseline: [docs/evaluation-baseline.md](../docs/evaluation-baseline.md).

## Question format

Each line is a JSON object. Only `question` is required; the old format (`question` + `expected_file`) is still valid as it is.

| Field | Meaning |
|---|---|
| `question` | Question text |
| `expected_file` | File name of the document that contains the answer. `null` for unanswerable questions. For multi-document questions, the first document (the old script reads only this) |
| `expected_files` | All the documents, for questions whose answer is in more than one document |
| `expected_page` | Optional page number (these documents have no pages; not used) |
| `expected_answer` | Short reference answer, verified by reading the document |
| `type` | Question type (table below) |
| `lang` | Language of the question (`tr` / `en`); if omitted, it is guessed from the text |
| `answerable` | `false`: the answer is not in the documents, and the expected behaviour is for the model to say so |
| `key_facts` | Numbers, codes or phrases that must appear in the answer. Each item is a list of alternatives: `[["36", "3 yıl"], ["12"]]` = (36 or "3 yıl" (3 years)) and 12. If omitted, the numbers and codes in the reference answer are extracted automatically; if `[]` is given, the rule is not applied and the decision is left to the judge |
| `evidence` | Verbatim quotes from the document that identify the chunk containing the answer. For chunk-level measurement and the citation check |
| `id` | Short name of the question (`q01`...) |

### Question types

| `type` | Meaning | Questions |
|---|---|---|
| `same_words` | Asked with the words used in the document | 7 |
| `paraphrase` | Asked with different words ("şifre" ↔ "parola", two Turkish words for "password") | 6 |
| `code` | Product code, error code, version number | 8 |
| `cross_lingual` | Turkish question–English document or the reverse | 12 |
| `inflected` | Asked with inflected / derived words ("kullanmadığım izinlerimin", "of my leave days that I have not used") | 6 |
| `multi_part` | Two separate pieces of information from the same document | 5 |
| `multi_doc` | Half of the answer is in one document, half in another | 8 |
| `unanswerable` | The answer is not in the documents (some are traps: "annelik izni" (maternity leave) is asked about, while the document only has paternity leave) | 8 |

A question can fall into more than one type (e.g. a code question asked in Turkish); the label shows the main difficulty of the question.

## Running

The commands are for PowerShell and are run from the `ragllm-api` folder. The services must be up and the 10 documents in `eval\docs` must be uploaded:

```powershell
Get-ChildItem eval\docs -File | ForEach-Object { curl.exe -s -F "files=@$($_.FullName)" http://localhost:8000/api/documents }
```

First make PowerShell send UTF-8 to Docker. Windows PowerShell 5.1 sends ASCII by default; without this setting, letters such as `ş`, `ğ`, `ı` become `?` and the measurement comes out wrong.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

### Retrieval only (fast, the LLM is not called)

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3
```

To compare with the wave 0 baseline, pass only the original 30 questions:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 -TotalCount 30 | docker compose exec -T backend python -m scripts.eval --mode vector
```

### Retrieval + answer quality (LLM and judge; a few minutes for 60 questions)

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --answers
```

### Flags

| Flag | Meaning |
|---|---|
| `--mode {hybrid,vector,keyword}` | Retrieval mode (default `hybrid`) |
| `--top-k N` | Number of chunks looked at / given to the model (default `TOP_K`) |
| `--option KEY=VALUE` | Any `RagOptions` field; repeatable. `--option rerank=true --option query_expansion=hyde` |
| `--answers` | Also generate answers and measure answer quality |
| `--no-judge` | Do not run the LLM judge; rule-based checks only |
| `--judge-model MODEL` | Judge model (default `LLM_MODEL`) |
| `--limit N`, `--types a,b` | Only the first N questions / only these types |
| `--scope` | Restrict retrieval to the expected documents in the input (so that the measurement is not distorted if the database has other documents) |
| `--grid KEY=V1,V2` | Experiment grid axis; repeatable. The product of the axes runs in sequence and is summarised in a single table |
| `--save`, `--name NAME`, `--dataset DATASET` | Save the results to the database (they can be viewed and compared from the UI and the API) |
| `--format {text,json,markdown}` | Output format |
| `--judge-check` | Measure the judge's agreement using the hand-labelled examples on stdin |

Example: comparing three modes and three `top_k` values with a single command and saving the result:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --grid mode=hybrid,vector,keyword --grid top_k=3,6,12 --save --dataset mavikuyu-60 --name "mod x top_k"
```

If an option that is not in `RagOptions` or an invalid value is requested, that configuration is **skipped**, the reason is written into the table and the others keep running.

## How to read the output

For each question the output shows the rank of the first chunk that comes from the right document (`rank 2`), `NOT FOUND` or (for questions with no expected document) `unanswerable`. With `--answers`, the second column shows whether the answer is correct (`correct`, `WRONG` or `?`), and the `<...>` at the end of the line shows the error tags. The **last four lines** of the text output are the fields of the old script: `Mode`, `Questions`, `Hit@K` (K is the `--top-k` value, e.g. `Hit@6`), `MRR`. The whole output is in English; rates are printed as `27/30 (90%)` and averages with a decimal point (`0.950`). The raw files under `docs/evaluation-runs/` predate this and still show the Turkish labels and a decimal comma.

### Retrieval metrics

Calculated over the questions that have an expected document (unanswerable questions are not included in the retrieval metrics).

| Metric | Meaning |
|---|---|
| Hit@1 / @3 / @K | Whether one of the expected documents is among the first 1 / 3 / K chunks. K is the `--top-k` value; if K < 3, Hit@3 is the same as Hit@K |
| MRR | Mean of `1 / rank` (rank 1 = 1, rank 2 = 0.5, not found = 0) |
| nDCG@K | At document level. The result list is reduced to documents (each document once, where it first appears), and the gain of the expected documents is 1. In multi-document questions it rewards having both documents at the top |
| Recall@K | How many of the expected documents are within the first K. In single-document questions it is the same as Hit@K; in `multi_doc` questions it is 0, 0.5 or 1 |
| Chunk containing the answer / context complete | At **chunk** level: whether the chunk containing the `evidence` quote is within the first K (at least one / all). If the wrong chunk comes from the right document, the document hit is counted but this is not |
| Stage timings | p50 and p95 of every `*_ms` timing written by the pipeline (`embed_ms`, `search_ms`, `rerank_ms`, `llm_ms`...). Noisy when the GPU is shared |

### Answer quality

| Measurement | How |
|---|---|
| Correctness | **Rule:** does every number/code/phrase in `key_facts` appear in the answer (`14` is not searched for inside `140`; `1.500` = `1,500` = `1500`; "üç" (three) = 3). **Judge:** the LLM compares the answer with the reference answer (`correct` / `partial` / `incorrect` / `abstained`). Final decision: the rule if there are key facts, otherwise the judge; for an unanswerable question, abstaining |
| Faithfulness to the context | **Judge:** is every claim in the answer present in the retrieved chunks. **Rule:** is there a number in the answer that appears in none of the retrieved chunks (catches the model carrying a number over wrongly) |
| Citation | Rule: are the `[n]` numbers valid; does the citation next to each key fact in the answer point to the chunk that actually contains that fact; how many of the cited chunks contain the answer (precision) |
| Abstention | Rule: in unanswerable questions, is a "not in the documents" phrase present (pattern matching for Turkish and English phrasings such as "bulunmuyor", "yer almıyor", "is not mentioned", "no information"). The same pattern together with a wrong answer in an answerable question = false abstention |
| Language | Rule: is the language of the answer (stop word count) the same as the language of the question |
| Context right, answer wrong | Number of questions where the final decision is "wrong" although the chunks containing the answer were given to the model |

Error tags (`<...>`): `retrieval_miss` (retrieval did not return the chunk containing the answer), `wrong_fact` (the context is right, the fact is wrong or missing), `incomplete` (part of a multi-part answer is missing), `false_abstention`, `hallucination` (an answer was made up for an unanswerable question), `ungrounded_number`, `unfaithful`, `no_citation`, `wrong_citation`, `wrong_language`, `generation_error`.

## Judge reliability

The judge is also a small local model; how far its decisions can be trusted is measured with `judge-calibration.jsonl`. Each line in the file is a question, a reference answer, the retrieved context, an answer and **hand-assigned** labels (`human_correct`, `human_faithful`). Besides real model answers, there are also answers whose number or claim was deliberately corrupted (otherwise, since most of the answers are correct, a judge that always says "correct" would also get high agreement).

```powershell
Get-Content eval\judge-calibration.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --judge-check
```

Output: agreement rate, Cohen's kappa, confusion table and the examples that disagree. The measured result and its interpretation: [docs/evaluation-baseline.md](../docs/evaluation-baseline.md).

## Limitations

- The set is small: with 60 questions one question is about 1.7 points, and within a type (5–12 questions) a single question is 8–20 points. Do not draw conclusions from small differences; look at the question-by-question comparison.
- `expected_file` is compared exactly against the file name; do not rename the files. Uploading the same file twice distorts the results.
- If the database has other documents, they also take part in retrieval and the measurements change. For a comparable measurement use `--scope` (`scope_to_dataset` in the API).
- The rule checks only see what is written: if the answer gives the right number in the wrong context ("16, 22 ya da 28 gün", "16, 22 or 28 days"), the rule counts it as correct. Answers with a changed unit ("3 yıl" (3 years) instead of "36 ay" (36 months)) are recognised only if they were written into `key_facts` as an alternative.
- Abstention is found by pattern matching; a negative but real answer such as "kutuda USB kablosu yer almıyor" ("the box does not include a USB cable") can also match the pattern. This is reflected only in the rate for unanswerable questions and in the `false_abstention` tag.
- Answers are generated with `temperature=0.2`; when the same run is repeated, the result of a few questions can change.
- Query rewriting does not come into play (each question is asked on its own, without history).

## Adding questions

- Verify the answer by reading the document and write it briefly as `expected_answer`.
- Put the numbers and codes in the answer into `key_facts`; for answers that contain no number, pick a distinctive phrase, or give `[]` and leave the decision to the judge.
- The `evidence` quote must appear verbatim in the document and must be found only in the chunk that contains the answer.
- The answer to a single-document question must not be repeated in another file, otherwise a correct result is counted as "wrong document".
- Add new questions at the end of the file; the order of the first 30 lines is the baseline.
