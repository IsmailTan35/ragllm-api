"""Feedback: like/dislike on an assistant message, with an optional reason tag and comment.

Each feedback is linked to the trace (`traces`) that produced the answer; this way a disliked answer's
question, retrieved chunks and options can be examined together and exported to the evaluation set.
"""

import json
from datetime import UTC, datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .. import db

router = APIRouter(prefix="/api", tags=["feedback"])

Rating = Literal["up", "down"]
Reason = Literal["wrong_info", "incomplete", "wrong_source", "irrelevant", "other"]
REASONS: dict[str, str] = {
    "wrong_info": "Wrong information",
    "incomplete": "Incomplete",
    "wrong_source": "Wrong source",
    "irrelevant": "Irrelevant",
    "other": "Other",
}

_RATING_SQL = "CASE WHEN f.rating > 0 THEN 'up' ELSE 'down' END"
_COLUMNS = (
    f"f.id, f.message_id, f.trace_id, {_RATING_SQL} AS rating, f.reason, f.comment, f.created_at, f.updated_at"
)


class FeedbackRequest(BaseModel):
    rating: Rating
    reason: Reason | None = None
    comment: str | None = Field(default=None, max_length=2000)


async def _trace_for(message: dict) -> Any:
    """The trace that produced the message: first the message's `meta.trace_id`, else the newest trace linked to it."""
    trace_id = (message["meta"] or {}).get("trace_id")
    if trace_id:
        row = await db.fetch_one("SELECT id FROM traces WHERE id = %s", (trace_id,))
        if row:
            return row["id"]
    row = await db.fetch_one(
        "SELECT id FROM traces WHERE message_id = %s ORDER BY created_at DESC LIMIT 1", (message["id"],)
    )
    return row["id"] if row else None


@router.get("/feedback/reasons")
async def list_reasons():
    """Reason tags and the names to show for them in the UI."""
    return [{"value": value, "label": label} for value, label in REASONS.items()]


@router.put("/messages/{message_id}/feedback")
async def put_feedback(message_id: int, body: FeedbackRequest):
    """Saves or changes the feedback (one record per message)."""
    message = await db.fetch_one("SELECT id, role, meta FROM messages WHERE id = %s", (message_id,))
    if message is None:
        raise HTTPException(404, "Message not found")
    if message["role"] != "assistant":
        raise HTTPException(409, "Feedback can only be given on assistant messages")
    comment = (body.comment or "").strip() or None
    await db.execute(
        "INSERT INTO feedback (message_id, trace_id, rating, reason, comment) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (message_id) DO UPDATE SET trace_id = EXCLUDED.trace_id, rating = EXCLUDED.rating, "
        "reason = EXCLUDED.reason, comment = EXCLUDED.comment, updated_at = now()",
        (message_id, await _trace_for(message), 1 if body.rating == "up" else -1, body.reason, comment),
    )
    return await db.fetch_one(f"SELECT {_COLUMNS} FROM feedback f WHERE f.message_id = %s", (message_id,))


@router.get("/messages/{message_id}/feedback")
async def get_feedback(message_id: int):
    row = await db.fetch_one(f"SELECT {_COLUMNS} FROM feedback f WHERE f.message_id = %s", (message_id,))
    if row is None:
        raise HTTPException(404, "There is no feedback for this message")
    return row


@router.delete("/messages/{message_id}/feedback", status_code=204)
async def delete_feedback(message_id: int):
    if not await db.execute("DELETE FROM feedback WHERE message_id = %s", (message_id,)):
        raise HTTPException(404, "There is no feedback for this message")


async def _query(rating: str, reason: str | None, limit: int | None, offset: int) -> tuple[list[dict], int]:
    where, params = [], []
    if rating != "all":
        where.append("f.rating = %s")
        params.append(1 if rating == "up" else -1)
    if reason:
        where.append("f.reason = %s")
        params.append(reason)
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    total = await db.fetch_one(f"SELECT count(*) AS n FROM feedback f{clause}", params)
    page = "" if limit is None else " LIMIT %s OFFSET %s"
    rows = await db.fetch_all(
        f"""
        SELECT {_COLUMNS}, m.conversation_id, m.content AS answer, m.sources, m.meta AS message_meta,
               t.question AS trace_question, t.rewritten_query, t.model, t.options, t.hits,
               (SELECT u.content FROM messages u
                 WHERE u.conversation_id = m.conversation_id AND u.role = 'user' AND u.id < m.id
                 ORDER BY u.id DESC LIMIT 1) AS previous_question
        FROM feedback f
        JOIN messages m ON m.id = f.message_id
        LEFT JOIN traces t ON t.id = f.trace_id
        {clause}
        ORDER BY f.updated_at DESC, f.id DESC{page}
        """,
        params if limit is None else [*params, limit, offset],
    )
    # Chunk texts are not kept in the trace; they are read in bulk by id (falls back to the source snippet if deleted).
    chunk_ids = {hit["chunk_id"] for row in rows for hit in (row["hits"] or []) if hit.get("chunk_id")}
    contents: dict[int, str] = {}
    if chunk_ids:
        found = await db.fetch_all("SELECT id, content FROM chunks WHERE id = ANY(%s)", (list(chunk_ids),))
        contents = {chunk["id"]: chunk["content"] for chunk in found}
    return [shape_item(row, contents) for row in rows], total["n"]


def shape_item(row: dict, contents: dict[int, str]) -> dict[str, Any]:
    """List item: feedback + question + the chunks given to the model + answer."""
    sources = {source.get("n"): source for source in (row["sources"] or [])}
    meta = row["message_meta"] or {}
    # The model was given only the chunks that fit the context budget; the saved source list is those.
    hits = [hit for hit in (row["hits"] or []) if not sources or hit.get("n") in sources]
    if not hits:
        hits = [{"n": n, "chunk_id": s.get("chunk_id"), **s} for n, s in sources.items()]
    chunks = []
    for hit in hits:
        source = sources.get(hit.get("n"), {})
        chunks.append(
            {
                "n": hit.get("n"),
                "chunk_id": hit.get("chunk_id"),
                "document_id": hit.get("document_id"),
                "filename": hit.get("filename"),
                "page": hit.get("page"),
                "score": hit.get("score"),
                "used": bool(source.get("used")),
                "content": contents.get(hit.get("chunk_id")) or source.get("snippet") or "",
            }
        )
    return {
        "id": row["id"],
        "rating": row["rating"],
        "reason": row["reason"],
        "comment": row["comment"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "message_id": row["message_id"],
        "conversation_id": row["conversation_id"],
        "trace_id": row["trace_id"],
        "question": row["trace_question"] or row["previous_question"],
        "search_query": row["rewritten_query"],
        "answer": row["answer"],
        "model": row["model"] or meta.get("model"),
        "options": row["options"],
        "warnings": meta.get("warnings") or [],
        "chunks": chunks,
    }


def eval_record(item: dict[str, Any]) -> dict[str, Any]:
    """Evaluation set row (the same keys as `eval/questions.jsonl` + extra fields for review).

    `expected_file` is not verified by a human: it is the file of the first source the answer cites (or else of
    the top chunk) and is marked with `expected_file_verified: false`. For "wrong source" and "irrelevant"
    feedback it is left empty because the right document is not known.
    """
    chunks = item["chunks"]
    candidate = next((c for c in chunks if c["used"]), chunks[0] if chunks else None)
    unknown = item["reason"] in ("wrong_source", "irrelevant")
    return {
        "question": item["question"],
        "expected_file": None if unknown or candidate is None else candidate["filename"],
        "expected_file_verified": False,
        "answer": item["answer"],
        "rating": item["rating"],
        "reason": item["reason"],
        "comment": item["comment"],
        "retrieved_files": list(dict.fromkeys(c["filename"] for c in chunks if c["filename"])),
        "contexts": [c["content"] for c in chunks],
        "model": item["model"],
        "trace_id": str(item["trace_id"]) if item["trace_id"] else None,
        "message_id": item["message_id"],
        "feedback_at": item["updated_at"],
    }


def to_jsonl(items: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(eval_record(item), ensure_ascii=False, default=str) + "\n" for item in items)


@router.get("/feedback")
async def list_feedback(
    rating: Literal["up", "down", "all"] = "down",
    reason: Reason | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Feedback entries (default: dislikes), newest first; each item has the question, chunks and answer."""
    items, total = await _query(rating, reason, limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/feedback/export")
async def export_feedback(rating: Literal["up", "down", "all"] = "down", reason: Reason | None = None):
    """Downloads the feedback in evaluation dataset format (JSONL); see `eval_record`."""
    items, _ = await _query(rating, reason, None, 0)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    return Response(
        to_jsonl(items),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="feedback-{rating}-{stamp}.jsonl"'},
    )
