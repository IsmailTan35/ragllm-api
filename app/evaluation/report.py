"""Markdown reports: single run, comparison and experiment matrix (pure)."""

from typing import Any

from .dataset import TYPE_LABELS
from .scoring import ERROR_LABELS

RETRIEVAL_ROWS = (
    ("hit_at_1", "Hit@1"),
    ("hit_at_3", "Hit@3"),
    ("hit_at_k", "Hit@K"),
    ("mrr", "MRR"),
    ("ndcg", "nDCG@K (document)"),
    ("recall", "Recall@K (expected documents)"),
    ("all_found", "All expected documents found"),
    ("evidence_hit", "Chunk containing the answer in the top K (at least one)"),
    ("context_has_answer", "Context contains the whole answer"),
)
ANSWER_ROWS = (
    ("accuracy", "Correctness (final; unanswerable questions included)"),
    ("answerable_accuracy", "Correctness (answerable questions)"),
    ("facts_accuracy", "Rule: number/code from the reference is in the answer"),
    ("judge_accuracy", "Judge: correct"),
    ("judge_score", "Judge score (correct=1, partial=0.5)"),
    ("faithfulness", "Judge: faithful to the context"),
    ("grounded_numbers", "Rule: all numbers in the answer are in the context"),
    ("citation_rate", "Answers with a cited source"),
    ("citation_accuracy", "Citation points to the right chunk"),
    ("citation_precision", "Citation precision (mean)"),
    ("citation_support", "Judge: cited chunks support the answer"),
    ("abstention", "Abstained on unanswerable questions"),
    ("false_abstention", "Unwarranted \"no information\" on an answerable question"),
    ("language_match", "Answer language = question language"),
)
LATENCY_LABELS = {
    "rewrite_ms": "query rewrite",
    "embed_ms": "question embedding",
    "search_ms": "database search",
    "rerank_ms": "reranking",
    "first_token_ms": "first token",
    "llm_ms": "LLM (whole answer)",
    "total_ms": "whole pipeline",
    "judge_correctness_ms": "judge: correctness",
    "judge_faithfulness_ms": "judge: faithfulness",
}


def num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}"


def rate(node: Any) -> str:
    """{rate, count, total} → `27/30 (90%)`; plain number → `0.950`."""
    if node is None:
        return "–"
    if isinstance(node, dict):
        return f"{node['count']}/{node['total']} ({round(node['rate'] * 100)}%)"
    return num(node)


def cell(text: Any) -> str:
    return str(text if text is not None else "–").replace("|", "\\|").replace("\n", " ")


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return lines


def options_line(options: dict | None) -> str:
    if not options:
        return "default"
    return ", ".join(f"`{k}={v}`" for k, v in options.items() if v is not None)


def _metric_table(section: dict | None, rows: tuple[tuple[str, str], ...]) -> list[str]:
    if not section:
        return ["Not measured."]
    return table(["Metric", "Value"], [[label, rate(section.get(key))] for key, label in rows if key in section])


def type_breakdown(metrics: dict) -> list[str]:
    rows = []
    for name, section in (metrics.get("by_type") or {}).items():
        retrieval, answers = section.get("retrieval") or {}, section.get("answers") or {}
        rows.append(
            [
                TYPE_LABELS.get(name, name),
                section["count"],
                rate(retrieval.get("hit_at_1")),
                rate(retrieval.get("hit_at_k")),
                num(retrieval.get("mrr")),
                num(retrieval.get("ndcg")),
                num(retrieval.get("recall")),
                rate(answers.get("accuracy")),
                rate(answers.get("faithfulness")),
                rate(answers.get("citation_accuracy")),
            ]
        )
    headers = [
        "Type", "Questions", "Hit@1", "Hit@K", "MRR", "nDCG", "Recall", "Correctness", "Faithfulness", "Citation",
    ]  # fmt: skip
    return table(headers, rows)


def latency_table(metrics: dict) -> list[str]:
    latency = metrics.get("latency") or {}
    if not latency:
        return ["Not measured."]
    rows = [
        [LATENCY_LABELS.get(key, key), f"`{key}`", num(v["p50"], 1), num(v["p95"], 1), num(v["mean"], 1), v["n"]]
        for key, v in latency.items()
    ]
    return table(["Stage", "Key", "p50 (ms)", "p95 (ms)", "Mean (ms)", "Samples"], rows)


def error_section(metrics: dict, results: list[dict], examples: int = 3) -> list[str]:
    errors = metrics.get("errors") or {}
    if not errors:
        return ["No error tags."]
    lines = table(
        ["Error type", "Tag", "Questions"],
        [[ERROR_LABELS.get(tag, tag), f"`{tag}`", count] for tag, count in errors.items()],
    )
    for tag in errors:
        tagged = [r for r in results if tag in (r.get("error_tags") or [])][:examples]
        if not tagged:
            continue
        lines += ["", f"**{ERROR_LABELS.get(tag, tag)}** (`{tag}`), examples:", ""]
        for result in tagged:
            data = result.get("question_data") or {}
            answer_metrics = result.get("answer_metrics") or {}
            details = []
            missing = (answer_metrics.get("facts") or {}).get("missing")
            if missing:
                details.append(f"missing facts: {', '.join(missing)}")
            if answer_metrics.get("ungrounded_numbers"):
                details.append(f"numbers not in the context: {', '.join(answer_metrics['ungrounded_numbers'])}")
            if result.get("error"):
                details.append(f"error: {result['error'][:200]}")
            lines.append(f"- **Q{result['position']}** {cell(result['question'])}")
            if data.get("expected_answer"):
                lines.append(f"  - expected: {cell(data['expected_answer'])}")
            if result.get("answer"):
                lines.append(f"  - answer: {cell(result['answer'][:400])}")
            if details:
                lines.append(f"  - {'; '.join(details)}")
    return lines


def question_table(results: list[dict]) -> list[str]:
    rows = []
    for result in results:
        retrieval, answers = result.get("retrieval") or {}, result.get("answer_metrics") or {}
        correct = answers.get("correct")
        rows.append(
            [
                result["position"],
                TYPE_LABELS.get(result.get("question_type"), result.get("question_type") or "–"),
                retrieval.get("rank") or ("–" if not result.get("retrieval") else "none"),
                {True: "yes", False: "NO", None: "–"}[correct],
                ", ".join(result.get("error_tags") or []) or "–",
                result["question"],
            ]
        )
    return table(["#", "Type", "Rank", "Correct", "Error tags", "Question"], rows)


def run_header(run: dict) -> list[str]:
    models = run.get("models") or {}
    config = run.get("config") or {}
    lines = [
        f"- Dataset: {run.get('dataset_name') or '–'}",
        f"- Status: `{run.get('status')}`, questions: {run.get('progress_done')}/{run.get('progress_total')}",
        f"- Started: {run.get('started_at') or run.get('created_at') or '–'}",
        f"- Duration: {num((run['duration_ms'] or 0) / 1000, 1)} s" if run.get("duration_ms") else "- Duration: –",
        f"- Options (`RagOptions`): {options_line(run.get('options'))}",
        f"- Models: answer `{models.get('llm') or '–'}`, embedding `{models.get('embed') or '–'}`, "
        f"judge `{models.get('judge') or '–'}`",
        f"- Scope: {'search + answer quality' if config.get('with_answers') else 'search only'}",
    ]
    if run.get("error"):
        lines.append(f"- Note: {run['error']}")
    return lines


def run_report(run: dict, results: list[dict]) -> str:
    metrics = run.get("metrics") or {}
    answers = metrics.get("answers") or {}
    lines = [f"# Evaluation: {run.get('name')}", "", *run_header(run), ""]
    lines += ["## Search metrics", "", *_metric_table(metrics.get("retrieval"), RETRIEVAL_ROWS), ""]
    lines += ["## Answer quality", "", *_metric_table(metrics.get("answers"), ANSWER_ROWS), ""]
    if answers:
        lines += [
            f"Questions answered wrong although the context contained the answer: "
            f"**{answers.get('retrieval_ok_answer_wrong')}** / {answers.get('retrieval_ok')}.",
            "",
        ]
    if metrics:
        lines += ["## Breakdown by question type", "", *type_breakdown(metrics), ""]
        lines += ["## Stage latencies", "", *latency_table(metrics), ""]
        lines += ["## Error types", "", *error_section(metrics, results), ""]
    if results:
        lines += ["## Results per question", "", *question_table(results), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- experiment matrix


def experiment_rows(runs: list[dict]) -> list[dict]:
    """Rows of the experiment table (shared by the API and Markdown)."""
    rows: list[dict] = []
    first_by_fingerprint: dict[str, str] = {}
    for run in runs:
        metrics = run.get("metrics") or {}
        retrieval, answers, latency = (
            metrics.get("retrieval") or {},
            metrics.get("answers") or {},
            metrics.get("latency") or {},
        )
        note = run.get("error")
        fingerprint = run.get("fingerprint")
        if fingerprint:
            if fingerprint in first_by_fingerprint:
                same = f"Search results identical to \"{first_by_fingerprint[fingerprint]}\""
                note = f"{same}; {note}" if note else same
            else:
                first_by_fingerprint[fingerprint] = run.get("name") or str(run.get("id"))
        # Notes left by the pipeline (e.g. reranker service down): the option may be requested but not applied.
        for text, count in list((metrics.get("pipeline_notes") or {}).items())[:2]:
            extra_note = f"{text} ({count} questions)"
            note = f"{note}; {extra_note}" if note else extra_note
        rows.append(
            {
                "run_id": run.get("id"),
                "position": run.get("experiment_position"),
                "label": run.get("name"),
                "status": run.get("status"),
                "requested_options": run.get("requested_options"),
                "options": run.get("options"),
                "progress_done": run.get("progress_done"),
                "progress_total": run.get("progress_total"),
                "k": retrieval.get("k"),
                "hit_at_1": retrieval.get("hit_at_1"),
                "hit_at_3": retrieval.get("hit_at_3"),
                "hit_at_k": retrieval.get("hit_at_k"),
                "mrr": retrieval.get("mrr"),
                "ndcg": retrieval.get("ndcg"),
                "recall": retrieval.get("recall"),
                "context_has_answer": retrieval.get("context_has_answer"),
                "accuracy": answers.get("accuracy"),
                "faithfulness": answers.get("faithfulness"),
                "citation_accuracy": answers.get("citation_accuracy"),
                "abstention": answers.get("abstention"),
                "retrieval_ok_answer_wrong": answers.get("retrieval_ok_answer_wrong"),
                "search_p50_ms": (latency.get("search_ms") or {}).get("p50"),
                "total_p50_ms": (latency.get("total_ms") or {}).get("p50"),
                "total_p95_ms": (latency.get("total_ms") or {}).get("p95"),
                "duration_ms": run.get("duration_ms"),
                "note": note,
            }
        )
    return rows


def experiment_table(rows: list[dict]) -> list[str]:
    headers = [
        "#", "Configuration", "Status", "Hit@1", "Hit@3", "Hit@K", "MRR", "nDCG", "Recall",
        "Context complete", "Correctness", "Faithfulness", "Citation", "p50 total (ms)", "Note",
    ]  # fmt: skip
    body = [
        [
            row["position"],
            row["label"],
            row["status"],
            rate(row["hit_at_1"]),
            rate(row["hit_at_3"]),
            rate(row["hit_at_k"]),
            num(row["mrr"]),
            num(row["ndcg"]),
            num(row["recall"]),
            rate(row["context_has_answer"]),
            rate(row["accuracy"]),
            rate(row["faithfulness"]),
            rate(row["citation_accuracy"]),
            num(row["total_p50_ms"], 1),
            row["note"] or "–",
        ]
        for row in rows
    ]
    return table(headers, body)


def experiment_report(experiment: dict, runs: list[dict]) -> str:
    lines = [
        f"# Experiment matrix: {experiment.get('name')}",
        "",
        f"- Dataset: {experiment.get('dataset_name') or '–'}",
        f"- Created: {experiment.get('created_at')}",
        f"- Configurations: {len(runs)}",
        "",
        *experiment_table(experiment_rows(runs)),
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- comparison


def comparison_report(comparison: dict) -> str:
    base, candidate = comparison["base"], comparison["candidate"]
    lines = [
        f"# Comparison: {base.get('name')} → {candidate.get('name')}",
        "",
        f"- Baseline: {base.get('name')} ({options_line(base.get('options'))})",
        f"- Candidate: {candidate.get('name')} ({options_line(candidate.get('options'))})",
    ]
    changes = comparison.get("option_changes") or {}
    if changes:
        changed = ", ".join(f"`{k}`: {v['base']} → {v['candidate']}" for k, v in changes.items())
        lines.append(f"- Changed options: {changed}")
    if comparison.get("same_retrieval"):
        lines.append("- Search results are identical in the two runs.")
    lines += ["", "## Metric differences", ""]
    marks = {True: "improved", False: "regressed", None: ""}
    lines += table(
        ["Metric", "Baseline", "Candidate", "Difference", ""],
        [
            [f"`{m['metric']}`", num(m["base"]), num(m["candidate"]), num(m["delta"]), marks[m["better"]]]
            for m in comparison["metrics"]
        ],
    )
    questions = comparison["questions"]
    lines += [
        "",
        "## Questions",
        "",
        f"- Matched questions: {questions['matched']}",
        f"- Search: {questions['retrieval']['improved']} improved, {questions['retrieval']['regressed']} regressed",
        f"- Answer: {questions['answer']['improved']} improved, {questions['answer']['regressed']} regressed",
        "",
    ]
    for title, key in (("Regressed questions", "regressed"), ("Improved questions", "improved")):
        items = questions[key]
        lines += [f"### {title} ({len(items)})", ""]
        if not items:
            lines += ["None.", ""]
            continue
        lines += table(
            ["#", "Type", "Rank (baseline → candidate)", "Correct (baseline → candidate)", "Question"],
            [
                [
                    q["position"],
                    TYPE_LABELS.get(q["question_type"], q["question_type"] or "–"),
                    f"{q['base']['rank'] or 'none'} → {q['candidate']['rank'] or 'none'}",
                    f"{_yn(q['base']['correct'])} → {_yn(q['candidate']['correct'])}",
                    q["question"],
                ]
                for q in items
            ],
        )
        lines.append("")
    return "\n".join(lines)


def _yn(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "–"}[value]
