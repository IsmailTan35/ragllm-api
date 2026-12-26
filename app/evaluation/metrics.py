"""Search metrics and the aggregate summary (pure; no database or network).

Per question (`retrieval_metrics`):
- `rank`      : 1-based rank of the first chunk from the expected documents (and page, if any)
- `hit_at_1/3/k`, `rr` (1/rank)
- `ndcg`      : document-level nDCG@K; the result list is first reduced to documents (each document once,
                at its first appearance), the gain of the expected documents is 1
- `recall`    : share of the expected documents found within the first K (for multi-document questions)
- `evidence_*`: chunk level; are the chunks containing the `evidence` quotes within the first K

Run summary (`aggregate`): overall values, breakdown by question type, stage latencies (p50/p95),
answer quality rates and error type counts.
"""

import hashlib
import math
from collections.abc import Iterable
from typing import Any

from . import checks

# Fixed cutoffs reported under the same name even when run with a small K.
FIXED_CUTOFFS = (1, 3)


def is_relevant(hit: dict, case: dict) -> bool:
    if hit.get("filename") not in (case.get("expected_files") or []):
        return False
    page = case.get("expected_page")
    return page is None or hit.get("page") == page


def first_rank(hits: list[dict], case: dict) -> int | None:
    """1-based rank of the first chunk from the expected documents; None if there is none."""
    return next((i for i, hit in enumerate(hits, start=1) if is_relevant(hit, case)), None)


def document_ranking(hits: list[dict], case: dict) -> list[tuple[str, bool]]:
    """Reduces the result list to documents: (file name, is relevant), in order of first appearance."""
    order: list[str] = []
    relevant: dict[str, bool] = {}
    for hit in hits:
        name = hit.get("filename")
        if name not in relevant:
            order.append(name)
            relevant[name] = False
        if is_relevant(hit, case):
            relevant[name] = True
    return [(name, relevant[name]) for name in order]


def dcg(gains: Iterable[float]) -> float:
    return sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))


def ndcg(hits: list[dict], case: dict, k: int) -> float | None:
    expected = case.get("expected_files") or []
    if not expected:
        return None
    ranking = document_ranking(hits[:k], case)
    ideal = dcg([1.0] * min(len(expected), k))
    return dcg(1.0 if rel else 0.0 for _, rel in ranking) / ideal if ideal else None


def recall(hits: list[dict], case: dict) -> float | None:
    expected = case.get("expected_files") or []
    if not expected:
        return None
    found = {name for name, rel in document_ranking(hits, case) if rel}
    return len(found & set(expected)) / len(expected)


def evidence_metrics(hits: list[dict], case: dict) -> dict:
    evidence = case.get("evidence") or []
    if not evidence:
        return {"evidence_total": 0, "evidence_found": None, "evidence_rank": None, "evidence_recall": None}
    ranks = [
        next((i for i, hit in enumerate(hits, start=1) if checks.has_evidence(hit.get("content") or "", e)), None)
        for e in evidence
    ]
    found = [r for r in ranks if r]
    return {
        "evidence_total": len(evidence),
        "evidence_found": len(found),
        "evidence_rank": min(found) if found else None,
        "evidence_recall": len(found) / len(evidence),
    }


def retrieval_metrics(hits: list[dict], case: dict, k: int) -> dict | None:
    """Search metrics of one question. None for questions with no expected document (e.g. unanswerable)."""
    if not case.get("expected_files"):
        return None
    hits = hits[:k]
    rank = first_rank(hits, case)
    rec = recall(hits, case)
    out: dict[str, Any] = {
        "rank": rank,
        "rr": 1 / rank if rank else 0.0,
        "hit_at_k": rank is not None,
        "ndcg": ndcg(hits, case, k),
        "recall": rec,
        "all_found": rec == 1.0,
    }
    for cutoff in FIXED_CUTOFFS:
        out[f"hit_at_{cutoff}"] = rank is not None and rank <= cutoff
    out.update(evidence_metrics(hits, case))
    # Does the context in front of the model contain the answer? Chunk level if there is a quote, else document level.
    out["context_has_answer"] = (
        out["evidence_recall"] == 1.0 if out["evidence_total"] else out["all_found"]
    )
    return out


# ---------------------------------------------------------------- aggregate summary


def percentile(values: list[float], p: float) -> float | None:
    """Percentile with linear interpolation (p: 0–100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * p / 100
    low = math.floor(position)
    high = math.ceil(position)
    return float(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


def _rate(values: Iterable[Any]) -> dict | None:
    """{rate, count, total} from a True/False list; None values count as not measured and are skipped."""
    measured = [bool(v) for v in values if v is not None]
    if not measured:
        return None
    count = sum(measured)
    return {"rate": round(count / len(measured), 4), "count": count, "total": len(measured)}


def _mean(values: Iterable[Any]) -> float | None:
    measured = [float(v) for v in values if v is not None]
    return round(sum(measured) / len(measured), 4) if measured else None


def aggregate_retrieval(results: list[dict], k: int) -> dict | None:
    items = [r["retrieval"] for r in results if r.get("retrieval")]
    if not items:
        return None
    out: dict[str, Any] = {
        "count": len(items),
        "k": k,
        "hit_at_k": _rate(i["hit_at_k"] for i in items),
        "mrr": _mean(i["rr"] for i in items),
        "ndcg": _mean(i["ndcg"] for i in items),
        "recall": _mean(i["recall"] for i in items),
        "all_found": _rate(i["all_found"] for i in items),
        "evidence_hit": _rate(
            (i["evidence_found"] > 0) if i.get("evidence_total") else None for i in items
        ),
        "evidence_recall": _mean(i.get("evidence_recall") for i in items),
        "context_has_answer": _rate(i.get("context_has_answer") for i in items),
    }
    for cutoff in FIXED_CUTOFFS:
        out[f"hit_at_{cutoff}"] = _rate(i[f"hit_at_{cutoff}"] for i in items)
    return out


JUDGE_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "abstained": 0.0}
FAITHFUL_SCORES = {"faithful": 1.0, "partial": 0.5, "unfaithful": 0.0}


def aggregate_answers(results: list[dict]) -> dict | None:
    items = [r for r in results if r.get("answer_metrics")]
    if not items:
        return None
    metrics = [r["answer_metrics"] for r in items]
    answerable = [m for m in metrics if m.get("answerable")]
    unanswerable = [m for m in metrics if not m.get("answerable")]

    def judge_verdict(m: dict, key: str) -> str | None:
        return ((m.get("judge") or {}).get(key) or {}).get("verdict")

    return {
        "count": len(metrics),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        # Final correctness: the rule if there are key facts, otherwise the judge; abstaining on unanswerable ones.
        "accuracy": _rate(m.get("correct") for m in metrics),
        "answerable_accuracy": _rate(m.get("correct") for m in answerable),
        "facts_accuracy": _rate((m.get("facts") or {}).get("ok") if m.get("facts") else None for m in answerable),
        "judge_accuracy": _rate(
            (judge_verdict(m, "correctness") == "correct") if judge_verdict(m, "correctness") else None
            for m in answerable
        ),
        "judge_score": _mean(JUDGE_SCORES.get(judge_verdict(m, "correctness")) for m in answerable),
        "faithfulness": _rate(
            (judge_verdict(m, "faithfulness") == "faithful") if judge_verdict(m, "faithfulness") else None
            for m in metrics
        ),
        "faithfulness_score": _mean(FAITHFUL_SCORES.get(judge_verdict(m, "faithfulness")) for m in metrics),
        # Judge: is the answer supported by the chunks it cites (only answers that contain a citation).
        "citation_support": _rate(
            (judge_verdict(m, "citation_support") == "faithful") if judge_verdict(m, "citation_support") else None
            for m in metrics
        ),
        "grounded_numbers": _rate(not m.get("ungrounded_numbers") for m in metrics),
        "citation_rate": _rate((m.get("citations") or {}).get("has_citation") for m in answerable),
        "citation_accuracy": _rate((m.get("citations") or {}).get("ok") for m in answerable),
        "citation_precision": _mean((m.get("citations") or {}).get("precision") for m in answerable),
        "invalid_citations": _rate(bool((m.get("citations") or {}).get("invalid")) for m in metrics),
        "abstention": _rate(m.get("abstained") for m in unanswerable),
        "false_abstention": _rate(m.get("abstained") and m.get("correct") is not True for m in answerable),
        "language_match": _rate(m.get("language_match") for m in metrics),
        # Questions where the answer is wrong even though the context contains it.
        "retrieval_ok": sum(1 for m in answerable if m.get("context_has_answer")),
        "retrieval_ok_answer_wrong": sum(
            1 for m in answerable if m.get("context_has_answer") and m.get("correct") is False
        ),
    }


def aggregate_latency(results: list[dict]) -> dict:
    """p50/p95 for each stage key (`embed_ms`, `search_ms`, `llm_ms`, newly added stages...)."""
    series: dict[str, list[float]] = {}
    for result in results:
        for key, value in (result.get("timings") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                series.setdefault(key, []).append(float(value))
    return {
        key: {
            "p50": round(percentile(values, 50), 1),
            "p95": round(percentile(values, 95), 1),
            "mean": round(sum(values) / len(values), 1),
            "n": len(values),
        }
        for key, values in sorted(series.items())
    }


def count_errors(results: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        for tag in result.get("error_tags") or []:
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


# Keys the pipeline stages leave in the trace that can mean "the option was requested but could not be applied".
_NOTE_KEYS = ("error", "skipped", "fallback", "warning", "warnings")


def _collect_notes(node: Any, path: str, out: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if key in _NOTE_KEYS and value not in (None, False, "", [], {}):
                values = value if isinstance(value, list) else [value]
                out.extend(f"{here}: {str(v)[:200]}" for v in values)
            else:
                _collect_notes(value, here, out)


def pipeline_notes(results: list[dict]) -> dict[str, int]:
    """Error/skip/fallback notes in the questions' trace data (`extra`) and how many questions they appear in.

    E.g. `{"rerank.error: Reranker servisine ulaşılamıyor": 60}`: the option is on but the stage did not run.
    """
    counts: dict[str, int] = {}
    for result in results:
        notes: list[str] = []
        _collect_notes(result.get("extra") or {}, "", notes)
        for note in set(notes):
            counts[note] = counts.get(note, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _section(results: list[dict], k: int) -> dict:
    return {
        "count": len(results),
        "retrieval": aggregate_retrieval(results, k),
        "answers": aggregate_answers(results),
    }


def aggregate(results: list[dict], k: int) -> dict:
    """All summary metrics of a run. `results`: outputs of `runner.evaluate_case`."""
    by_type: dict[str, list[dict]] = {}
    for result in results:
        by_type.setdefault(result.get("question_type") or "untyped", []).append(result)
    return {
        **_section(results, k),
        "failed": sum(1 for r in results if r.get("error")),
        "latency": aggregate_latency(results),
        "errors": count_errors(results),
        "pipeline_notes": pipeline_notes(results),
        "by_type": {name: _section(items, k) for name, items in sorted(by_type.items())},
    }


def retrieval_fingerprint(results: list[dict]) -> str:
    """Digest of the retrieved chunk ids. If it is the same in two runs, the search results are identical
    (e.g. an option in the experiment matrix that has no behaviour yet)."""
    digest = hashlib.sha256()
    for result in sorted(results, key=lambda r: r.get("position") or 0):
        ids = ",".join(str(hit.get("chunk_id")) for hit in result.get("hits") or [])
        digest.update(f"{result.get('position')}:{ids};".encode())
    return digest.hexdigest()[:16]
