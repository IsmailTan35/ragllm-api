"""Retrieval metrics: Hit@K, MRR, nDCG, recall, percentile and aggregate summary with known inputs."""

import math

import pytest

from app.evaluation import metrics


def hit(filename: str, content: str = "", page: int | None = None, chunk_id: int = 0) -> dict:
    return {"id": chunk_id, "filename": filename, "page": page, "content": content}


def case(*files: str, **extra) -> dict:
    return {"question": "s", "expected_files": list(files), **extra}


HITS = [hit("a.md"), hit("b.md", "cevap burada: 14 gün"), hit("b.md"), hit("c.md", "ikinci bilgi 90 gün")]


def test_first_rank_and_relevance():
    assert metrics.first_rank(HITS, case("b.md")) == 2
    assert metrics.first_rank(HITS, case("yok.md")) is None
    assert metrics.first_rank(HITS, case("c.md", "b.md")) == 2
    assert metrics.first_rank([], case("a.md")) is None


def test_expected_page_must_match():
    hits = [hit("b.pdf", page=1), hit("b.pdf", page=2)]
    assert metrics.first_rank(hits, case("b.pdf", expected_page=2)) == 2
    assert metrics.first_rank(hits, case("b.pdf", expected_page=9)) is None


def test_retrieval_metrics_single_document():
    result = metrics.retrieval_metrics(HITS, case("b.md"), k=6)
    assert result["rank"] == 2
    assert result["rr"] == pytest.approx(0.5)
    assert (result["hit_at_1"], result["hit_at_3"], result["hit_at_k"]) == (False, True, True)
    # Document ranking a, b, c: the relevant document is at rank 2 → DCG = 1/log2(3), ideal = 1.
    assert result["ndcg"] == pytest.approx(1 / math.log2(3))
    assert result["recall"] == 1.0
    assert result["all_found"] is True


def test_retrieval_metrics_miss():
    result = metrics.retrieval_metrics(HITS, case("yok.md"), k=6)
    assert result["rank"] is None
    assert result["rr"] == 0.0
    assert (result["hit_at_1"], result["hit_at_3"], result["hit_at_k"]) == (False, False, False)
    assert result["ndcg"] == 0.0
    assert result["recall"] == 0.0
    assert result["context_has_answer"] is False


def test_multi_document_recall_and_ndcg():
    found_one = metrics.retrieval_metrics(HITS, case("a.md", "z.md"), k=6)
    assert found_one["recall"] == 0.5
    assert found_one["all_found"] is False
    # a is at rank 1; the ideal for two documents is 1 + 1/log2(3).
    assert found_one["ndcg"] == pytest.approx(1 / (1 + 1 / math.log2(3)))

    found_both = metrics.retrieval_metrics(HITS, case("a.md", "c.md"), k=6)
    assert found_both["recall"] == 1.0
    # Document ranking a, b, c: the relevant ones are at ranks 1 and 3.
    assert found_both["ndcg"] == pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_k_cuts_the_list():
    result = metrics.retrieval_metrics(HITS, case("c.md"), k=3)
    assert result["rank"] is None
    assert metrics.retrieval_metrics(HITS, case("c.md"), k=4)["rank"] == 4


def test_unanswerable_question_has_no_retrieval_metrics():
    assert metrics.retrieval_metrics(HITS, case(), k=6) is None


def test_evidence_is_chunk_level():
    # The right document came but not the chunk containing the excerpt: a hit at document level, not at chunk level.
    wrong_chunk = [hit("b.md", "başka bir bölüm")]
    result = metrics.retrieval_metrics(wrong_chunk, case("b.md", evidence=["14 gün"]), k=6)
    assert result["hit_at_k"] is True
    assert result["evidence_found"] == 0
    assert result["context_has_answer"] is False

    result = metrics.retrieval_metrics(HITS, case("b.md", "c.md", evidence=["14 GÜN", "90 gün"]), k=6)
    assert result["evidence_rank"] == 2
    assert result["evidence_recall"] == 1.0
    assert result["context_has_answer"] is True

    partial = metrics.retrieval_metrics(HITS[:3], case("b.md", "c.md", evidence=["14 gün", "90 gün"]), k=6)
    assert partial["evidence_recall"] == 0.5
    assert partial["context_has_answer"] is False


def test_percentile_interpolates():
    values = [10, 20, 30, 40]
    assert metrics.percentile(values, 50) == pytest.approx(25)
    assert metrics.percentile(values, 95) == pytest.approx(38.5)
    assert metrics.percentile(values, 0) == 10
    assert metrics.percentile(values, 100) == 40
    assert metrics.percentile([7], 95) == 7
    assert metrics.percentile([], 50) is None


def _result(position: int, rank: int | None, qtype: str, timings: dict | None = None, **extra) -> dict:
    hits = [hit("x.md", chunk_id=position * 10 + i) for i in range(3)]
    expected = case("x.md") if rank else case("yok.md")
    if rank:
        hits = [hit("o.md")] * (rank - 1) + [hit("x.md")]
    return {
        "position": position,
        "question": f"s{position}",
        "question_type": qtype,
        "hits": [{"chunk_id": h["id"]} for h in hits],
        "retrieval": metrics.retrieval_metrics(hits, expected, k=6),
        "timings": timings or {},
        **extra,
    }


def test_aggregate_overall_and_by_type():
    results = [
        _result(1, 1, "code", {"search_ms": 2.0, "embed_ms": 10}),
        _result(2, 2, "code", {"search_ms": 4.0, "embed_ms": 30}),
        _result(3, None, "paraphrase", {"search_ms": 6.0}),
        _result(4, 4, "paraphrase", {"search_ms": 8.0}),
        # Unanswerable question: not included in the retrieval metrics.
        {"position": 5, "question": "s5", "question_type": "unanswerable", "retrieval": None, "timings": {}},
    ]
    summary = metrics.aggregate(results, k=6)
    retrieval = summary["retrieval"]
    assert summary["count"] == 5
    assert retrieval["count"] == 4
    assert retrieval["k"] == 6
    assert retrieval["hit_at_1"] == {"rate": 0.25, "count": 1, "total": 4}
    assert retrieval["hit_at_3"] == {"rate": 0.5, "count": 2, "total": 4}
    assert retrieval["hit_at_k"] == {"rate": 0.75, "count": 3, "total": 4}
    assert retrieval["mrr"] == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert summary["answers"] is None

    assert summary["by_type"]["code"]["retrieval"]["mrr"] == pytest.approx(0.75)
    assert summary["by_type"]["paraphrase"]["retrieval"]["hit_at_k"]["count"] == 1
    assert summary["by_type"]["unanswerable"]["retrieval"] is None

    assert summary["latency"]["search_ms"] == {"p50": 5.0, "p95": 7.7, "mean": 5.0, "n": 4}
    assert summary["latency"]["embed_ms"]["n"] == 2


def test_aggregate_answers_and_errors():
    def answered(correct, answerable=True, abstained=False, context=True, **more):
        return {
            "answerable": answerable,
            "correct": correct,
            "abstained": abstained,
            "context_has_answer": context,
            "facts": {"ok": correct} if answerable else None,
            "citations": {"has_citation": True, "ok": correct, "precision": 1.0, "invalid": []},
            "ungrounded_numbers": [],
            "language_match": True,
            "judge": {
                "correctness": {"verdict": "correct" if correct else "incorrect"},
                "faithfulness": {"verdict": "faithful"},
            },
            **more,
        }

    results = [
        {"position": 1, "question_type": "a", "answer_metrics": answered(True), "error_tags": []},
        {"position": 2, "question_type": "a", "answer_metrics": answered(False), "error_tags": ["wrong_fact"]},
        {
            "position": 3,
            "question_type": "a",
            "answer_metrics": answered(False, context=False),
            "error_tags": ["retrieval_miss"],
        },
        {
            "position": 4,
            "question_type": "unanswerable",
            "answer_metrics": answered(True, answerable=False, abstained=True, context=False),
            "error_tags": [],
        },
        {
            "position": 5,
            "question_type": "unanswerable",
            "answer_metrics": answered(False, answerable=False, context=False, ungrounded_numbers=["500"]),
            "error_tags": ["hallucination", "ungrounded_number"],
        },
    ]
    summary = metrics.aggregate(results, k=6)
    answers = summary["answers"]
    assert answers["accuracy"] == {"rate": 0.4, "count": 2, "total": 5}
    assert answers["answerable_accuracy"]["count"] == 1
    assert answers["abstention"] == {"rate": 0.5, "count": 1, "total": 2}
    assert answers["false_abstention"]["count"] == 0
    assert answers["judge_score"] == pytest.approx(1 / 3, abs=1e-4)
    assert answers["grounded_numbers"]["count"] == 4
    # The context contained the answer (2 questions); in one of them the answer is wrong.
    assert (answers["retrieval_ok"], answers["retrieval_ok_answer_wrong"]) == (2, 1)
    assert summary["errors"] == {"hallucination": 1, "retrieval_miss": 1, "ungrounded_number": 1, "wrong_fact": 1}


def test_fingerprint_depends_only_on_retrieved_chunks():
    a = [_result(1, 1, "code"), _result(2, 2, "code")]
    b = [_result(2, 2, "code", {"search_ms": 99}), _result(1, 1, "code")]
    assert metrics.retrieval_fingerprint(a) == metrics.retrieval_fingerprint(b)
    assert metrics.retrieval_fingerprint(a) != metrics.retrieval_fingerprint([_result(1, 1, "code")])


def test_pipeline_notes_counts_questions():
    results = [
        {"extra": {"rerank": {"error": "servis kapalı", "model": "x"}, "vector_store": {"used": "pgvector"}}},
        {"extra": {"rerank": {"error": "servis kapalı"}, "expansion": {"skipped": "mod keyword"}}},
        {"extra": {"generation": {"warnings": []}}},
        {},
    ]
    assert metrics.pipeline_notes(results) == {
        "rerank.error: servis kapalı": 2,
        "expansion.skipped: mod keyword": 1,
    }
