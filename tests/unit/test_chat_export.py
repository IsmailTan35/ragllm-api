"""Conversation export formats and the evaluation-set row built from feedback."""

import json
from datetime import UTC, datetime

from app.routers import _export as export
from app.routers import feedback

NOW = datetime(2026, 12, 26, 9, 30, tzinfo=UTC)
CONVERSATION = {
    "id": "c1", "title": "XR-2040 pil ömrü", "created_at": NOW, "updated_at": NOW,
    "pinned": True, "archived": False, "options": {"options": {"mode": "vector"}}, "has_summary": False,
}  # fmt: skip
MESSAGES = [
    {"id": 1, "role": "user", "content": "Pil kaç ay dayanır?", "sources": [], "created_at": NOW, "meta": {},
     "feedback": None},
    {
        "id": 2, "role": "assistant", "content": "Yaklaşık 14 ay [1].", "created_at": NOW,
        "sources": [
            {"n": 1, "filename": "xr-2040.md", "page": None, "snippet": "Pil ömrü\nyaklaşık 14 aydır.", "used": True},
            {"n": 2, "filename": "kılavuz.pdf", "page": 3, "snippet": "x" * 400, "used": False},
        ],
        "meta": {"model": "gemma3:4b", "interrupted": "client_disconnected",
                 "warnings": [{"type": "unsupported_number", "value": "12", "message": "12 parçalarda geçmiyor."}]},
        "feedback": {"rating": "down", "reason": "wrong_info", "comment": "yanlış"},
    },
]  # fmt: skip


def test_markdown_has_title_messages_sources_and_warnings():
    text = export.to_markdown(CONVERSATION, MESSAGES, NOW)
    lines = text.splitlines()
    assert lines[0] == "# XR-2040 pil ömrü"
    assert "- Mesaj sayısı: 2" in lines
    assert "## Kullanıcı (2026-12-26 09:30)" in lines
    assert "## Asistan (2026-12-26 09:30, gemma3:4b)" in lines
    assert "Yaklaşık 14 ay [1]." in lines
    assert '- [1] xr-2040.md (atıf yapıldı): "Pil ömrü yaklaşık 14 aydır."' in lines
    # An uncited source is unmarked, the page number is written, a long excerpt is shortened.
    second = next(line for line in lines if line.startswith("- [2] kılavuz.pdf, sayfa 3:"))
    assert second.endswith('…"') and len(second) < 220
    assert "- 12 parçalarda geçmiyor." in lines
    assert "_Bu cevap bağlantı kesildiği için yarıda kaldı._" in lines
    assert "_Geri bildirim: beğenilmedi (wrong_info, yanlış)_" in lines
    assert text.endswith("\n") and "\n\n\n" not in text


def test_markdown_without_sources_has_no_sources_heading():
    text = export.to_markdown(CONVERSATION, MESSAGES[:1], NOW)
    assert "**Kaynaklar**" not in text and "**Uyarılar**" not in text


def test_json_export_is_serializable_and_complete():
    payload = export.to_json(CONVERSATION, MESSAGES, NOW)
    assert payload["format"] == "ragllm.conversation" and payload["version"] == 1
    assert payload["conversation"]["title"] == "XR-2040 pil ömrü"
    assert "has_summary" not in payload["conversation"]
    assert [m["role"] for m in payload["messages"]] == ["user", "assistant"]
    assistant = payload["messages"][1]
    assert set(assistant) == {"id", "role", "content", "created_at", "sources", "meta", "feedback"}
    assert assistant["sources"][0]["used"] is True
    round_trip = json.loads(json.dumps(payload, default=str, ensure_ascii=False))
    assert round_trip["messages"][1]["content"] == "Yaklaşık 14 ay [1]."


def test_download_filename_is_ascii():
    assert export.filename("XR-2040 pil ömrü: şarj & güç?", "md") == "xr-2040-pil-omru-sarj-guc.md"
    assert export.filename("???", "json") == "sohbet.json"
    assert len(export.filename("a" * 200, "md")) == 53


def _row(reason: str | None, used_second: bool = True) -> dict:
    return {
        "id": 7, "rating": "down", "reason": reason, "comment": "14 değil", "created_at": NOW, "updated_at": NOW,
        "message_id": 2, "conversation_id": "c1", "trace_id": "t1", "answer": "12 ay [2].",
        "trace_question": "Pil kaç ay dayanır?", "previous_question": "başka", "rewritten_query": "pil ömrü",
        "model": "gemma3:4b", "options": {"mode": "hybrid"}, "message_meta": {"warnings": [{"type": "x"}]},
        "sources": [{"n": 1, "snippet": "kısa", "used": False}, {"n": 2, "snippet": "kısa2", "used": used_second}],
        "hits": [
            {"n": 1, "chunk_id": 10, "document_id": "d1", "filename": "a.md", "page": None, "score": 0.5},
            {"n": 2, "chunk_id": 11, "document_id": "d2", "filename": "xr-2040.md", "page": 2, "score": 0.4},
            {"n": 3, "chunk_id": 12, "document_id": "d3", "filename": "butce-disi.md", "page": None, "score": 0.1},
        ],
    }  # fmt: skip


def test_feedback_item_joins_question_chunks_and_answer():
    item = feedback.shape_item(_row("wrong_info"), {10: "tam metin A", 11: "Pil ömrü 14 aydır."})
    assert item["question"] == "Pil kaç ay dayanır?" and item["answer"] == "12 ay [2]."
    # The 3rd chunk, not given to the model because it did not fit the context budget, is absent from the list.
    assert [c["n"] for c in item["chunks"]] == [1, 2]
    assert item["chunks"][1] == {
        "n": 2, "chunk_id": 11, "document_id": "d2", "filename": "xr-2040.md", "page": 2, "score": 0.4,
        "used": True, "content": "Pil ömrü 14 aydır.",
    }  # fmt: skip
    # If the chunk was deleted, it falls back to the source excerpt.
    assert feedback.shape_item(_row(None), {})["chunks"][0]["content"] == "kısa"


def test_eval_record_matches_question_file_keys():
    item = feedback.shape_item(_row("wrong_info"), {10: "A", 11: "B"})
    record = feedback.eval_record(item)
    assert record["question"] == "Pil kaç ay dayanır?"
    # The file of the first cited source; marked as unverified.
    assert record["expected_file"] == "xr-2040.md" and record["expected_file_verified"] is False
    assert record["retrieved_files"] == ["a.md", "xr-2040.md"] and record["contexts"] == ["A", "B"]
    assert record["reason"] == "wrong_info" and record["trace_id"] == "t1"


def test_eval_record_leaves_expected_file_empty_when_source_is_the_problem():
    record = feedback.eval_record(feedback.shape_item(_row("wrong_source"), {}))
    assert record["expected_file"] is None
    # With no citation, the top chunk is the candidate.
    record = feedback.eval_record(feedback.shape_item(_row("incomplete", used_second=False), {}))
    assert record["expected_file"] == "a.md"


def test_jsonl_is_one_json_object_per_line():
    items = [feedback.shape_item(_row("wrong_info"), {}), feedback.shape_item(_row(None), {})]
    lines = feedback.to_jsonl(items).splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["question"] == "Pil kaç ay dayanır?" for line in lines)
    assert "değil" in lines[0]
