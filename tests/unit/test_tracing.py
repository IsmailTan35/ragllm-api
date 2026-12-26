"""Trace object: duration measurement and chunk summary."""

import json
import time
from uuid import uuid4

import pytest

from app.rag.tracing import Trace, summarize_hits, to_json


def test_span_records_milliseconds():
    trace = Trace(question="soru")
    with trace.span("search"):
        time.sleep(0.02)
    assert 15 <= trace.timings["search_ms"] < 500


def test_span_records_even_when_block_raises():
    trace = Trace(question="soru")
    with pytest.raises(RuntimeError), trace.span("embed"):
        raise RuntimeError("x")
    assert "embed_ms" in trace.timings


def test_repeated_span_accumulates():
    trace = Trace(question="soru")
    with trace.span("embed"):
        time.sleep(0.01)
    first = trace.timings["embed_ms"]
    with trace.span("embed"):
        time.sleep(0.01)
    assert trace.timings["embed_ms"] > first


def test_mark_and_finish():
    trace = Trace(question="soru")
    start = time.perf_counter()
    time.sleep(0.01)
    trace.mark("first_token", start)
    trace.finish()
    assert 5 <= trace.timings["first_token_ms"] <= trace.timings["total_ms"]


def test_each_trace_has_its_own_id_and_containers():
    a, b = Trace(question="a"), Trace(question="b")
    assert a.id != b.id
    a.extra["x"] = 1
    a.timings["y_ms"] = 1.0
    assert b.extra == {} and b.timings == {}


def test_fail_truncates_long_errors():
    trace = Trace(question="soru")
    trace.fail(ValueError("x" * 5000))
    assert len(trace.error) == 2000


def test_summarize_hits_drops_content_and_numbers_sources():
    document_id = uuid4()
    hits = [
        {"id": 5, "content": "uzun metin", "page": None, "document_id": document_id, "filename": "a.md",
         "vector_rank": 2, "keyword_rank": 1, "vector_score": 0.5, "keyword_score": 1.2, "score": 0.03},
        {"id": 9, "content": "başka", "page": 4, "document_id": document_id, "filename": "b.pdf",
         "vector_rank": None, "keyword_rank": 3, "vector_score": None, "keyword_score": 0.1, "score": 0.01,
         "rerank_score": 0.7, "used": True, "note": "metin alanı"},
    ]
    summary = summarize_hits(hits)
    assert [h["n"] for h in summary] == [1, 2]
    assert [h["chunk_id"] for h in summary] == [5, 9]
    assert all("content" not in h and "id" not in h for h in summary)
    assert summary[0]["keyword_rank"] == 1 and summary[1]["vector_rank"] is None
    # Unknown numeric fields are kept; text and bool fields are not taken.
    assert summary[1]["rerank_score"] == 0.7
    assert "used" not in summary[1] and "note" not in summary[1]
    # It can be converted to JSON even if it contains a UUID.
    assert json.loads(to_json(summary))[0]["document_id"] == str(document_id)


def test_to_json_keeps_turkish_characters():
    assert to_json({"soru": "İade süresi"}) == '{"soru": "İade süresi"}'
