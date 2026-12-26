"""Comparison of two runs: metric deltas and per-question improvement/regression (pure)."""

from typing import Any

# Metrics where lower is better (the sign of the delta is interpreted accordingly).
LOWER_IS_BETTER = ("false_abstention", "invalid_citations", "retrieval_ok_answer_wrong", "failed")
# Fields that are plain counts (how many questions are answerable, in how many the search was right): an
# increase or decrease is not an improvement or regression by itself; the delta is shown without a direction.
NEUTRAL = ("answerable", "unanswerable", "retrieval_ok", "total", "questions")


def _value(node: Any) -> float | None:
    """Number from a metric node: the rate if it is {rate, count, total}; the value itself if it is a number."""
    if isinstance(node, dict):
        node = node.get("rate")
    if isinstance(node, bool) or not isinstance(node, (int, float)):
        return None
    return float(node)


def flatten_metrics(metrics: dict | None) -> dict[str, float]:
    """Flattens the summary metrics to flat keys: `retrieval.mrr`, `answers.accuracy`, `latency.llm_ms.p50`..."""
    flat: dict[str, float] = {}
    if not metrics:
        return flat
    for section in ("retrieval", "answers"):
        for key, node in (metrics.get(section) or {}).items():
            if key in ("k", "count"):
                continue
            value = _value(node)
            if value is not None:
                flat[f"{section}.{key}"] = value
    for key, node in (metrics.get("latency") or {}).items():
        for stat in ("p50", "p95"):
            if isinstance(node.get(stat), (int, float)):
                flat[f"latency.{key}.{stat}"] = float(node[stat])
    if isinstance(metrics.get("failed"), int):
        flat["failed"] = float(metrics["failed"])
    return flat


def metric_deltas(base: dict | None, candidate: dict | None) -> list[dict]:
    """For each shared metric {metric, base, candidate, delta, better}. `better`: True/False/None (unchanged)."""
    left, right = flatten_metrics(base), flatten_metrics(candidate)
    rows = []
    for name in sorted(set(left) | set(right)):
        a, b = left.get(name), right.get(name)
        delta = round(b - a, 4) if a is not None and b is not None else None
        better = None
        if delta and name.rsplit(".", 1)[-1] not in NEUTRAL:
            lower = name.startswith("latency.") or name.rsplit(".", 1)[-1] in LOWER_IS_BETTER
            better = (delta < 0) if lower else (delta > 0)
        rows.append({"metric": name, "base": a, "candidate": b, "delta": delta, "better": better})
    return rows


def _rank(result: dict) -> int | None:
    return (result.get("retrieval") or {}).get("rank")


def _correct(result: dict) -> bool | None:
    return (result.get("answer_metrics") or {}).get("correct")


def retrieval_change(base: dict, candidate: dict) -> str | None:
    """'improved' | 'regressed' | 'same'; None if search was not measured. Lower rank is better, None = not found."""
    if base.get("retrieval") is None or candidate.get("retrieval") is None:
        return None
    a, b = _rank(base), _rank(candidate)
    if a == b:
        return "same"
    if a is None:
        return "improved"
    if b is None:
        return "regressed"
    return "improved" if b < a else "regressed"


def answer_change(base: dict, candidate: dict) -> str | None:
    a, b = _correct(base), _correct(candidate)
    if a is None or b is None:
        return None
    if a == b:
        return "same"
    return "improved" if b else "regressed"


def compare_results(base: list[dict], candidate: list[dict]) -> dict:
    """Matches the questions by their text and lists the ones that changed."""
    by_question = {r["question"]: r for r in base}
    seen: set[str] = set()
    questions: list[dict] = []
    for result in candidate:
        other = by_question.get(result["question"])
        if other is None:
            continue
        seen.add(result["question"])
        questions.append(
            {
                "position": result.get("position"),
                "question": result["question"],
                "question_type": result.get("question_type"),
                "retrieval": retrieval_change(other, result),
                "answer": answer_change(other, result),
                "base": {"rank": _rank(other), "correct": _correct(other), "error_tags": other.get("error_tags")},
                "candidate": {
                    "rank": _rank(result),
                    "correct": _correct(result),
                    "error_tags": result.get("error_tags"),
                },
            }
        )

    def count(field: str) -> dict[str, int]:
        out = {"improved": 0, "regressed": 0, "same": 0}
        for item in questions:
            if item[field]:
                out[item[field]] += 1
        return out

    changed = [q for q in questions if {"improved", "regressed"} & {q["retrieval"], q["answer"]}]
    return {
        "matched": len(questions),
        "only_in_base": [r["question"] for r in base if r["question"] not in seen],
        "only_in_candidate": [r["question"] for r in candidate if r["question"] not in by_question],
        "retrieval": count("retrieval"),
        "answer": count("answer"),
        "improved": [q for q in changed if "regressed" not in (q["retrieval"], q["answer"])],
        "regressed": [q for q in changed if "regressed" in (q["retrieval"], q["answer"])],
    }


def compare_runs(base_run: dict, base_results: list[dict], cand_run: dict, cand_results: list[dict]) -> dict:
    options_a, options_b = base_run.get("options") or {}, cand_run.get("options") or {}
    return {
        "base": _run_summary(base_run),
        "candidate": _run_summary(cand_run),
        "option_changes": {
            key: {"base": options_a.get(key), "candidate": options_b.get(key)}
            for key in sorted(set(options_a) | set(options_b))
            if options_a.get(key) != options_b.get(key)
        },
        "same_retrieval": base_run.get("fingerprint") is not None
        and base_run.get("fingerprint") == cand_run.get("fingerprint"),
        "metrics": metric_deltas(base_run.get("metrics"), cand_run.get("metrics")),
        "questions": compare_results(base_results, cand_results),
    }


def _run_summary(run: dict) -> dict:
    return {
        key: run.get(key)
        for key in ("id", "name", "status", "dataset_name", "options", "models", "config", "created_at", "duration_ms")
    }
