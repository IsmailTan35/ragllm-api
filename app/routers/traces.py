"""İzleme (trace) kayıtları: her sohbet isteğinin aşama süreleri ve bulunan parçalar; süzme ve yeniden çalıştırma."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .. import db
from ..rag import tracing
from ..rag.generation import GenerationOptions
from ..rag.pipeline import RagOptions
from . import _chat_service as service
from . import _settings_store as store

router = APIRouter(prefix="/api/traces", tags=["izleme"])

_FEEDBACK = "(SELECT CASE WHEN f.rating > 0 THEN 'up' ELSE 'down' END FROM feedback f WHERE f.trace_id = t.id LIMIT 1)"
# Bugünkü liste alanları + ekler (feedback, no_answer, interrupted, warning_count, replay_of).
_SUMMARY = (
    "t.id, t.created_at, t.conversation_id, t.message_id, t.question, t.rewritten_query, t.model, "
    "t.options, t.timings, jsonb_array_length(t.hits) AS hit_count, t.error, "
    f"{_FEEDBACK} AS feedback, "
    "coalesce((t.extra->'generation'->>'no_answer')::boolean, false) AS no_answer, "
    "t.extra->'generation'->>'interrupted' AS interrupted, "
    "jsonb_array_length(coalesce(t.extra->'generation'->'warnings', '[]'::jsonb)) AS warning_count, "
    "t.extra->>'replay_of' AS replay_of"
)


def build_filters(
    *,
    conversation_id: UUID | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    model: str | None = None,
    has_error: bool | None = None,
    feedback: str | None = None,
    min_total_ms: float | None = None,
    max_total_ms: float | None = None,
    no_answer: bool | None = None,
    q: str | None = None,
) -> tuple[str, list[Any]]:
    """Süzgeçlerden WHERE cümlesi ve parametreleri (saf fonksiyon)."""
    where: list[str] = []
    params: list[Any] = []

    def add(sql: str, *values: Any) -> None:
        where.append(sql)
        params.extend(values)

    if conversation_id is not None:
        add("t.conversation_id = %s", conversation_id)
    if date_from is not None:
        add("t.created_at >= %s", date_from)
    if date_to is not None:
        add("t.created_at <= %s", date_to)
    if model:
        add("t.model = %s", model)
    if has_error is not None:
        add("t.error IS NOT NULL" if has_error else "t.error IS NULL")
    if feedback in ("up", "down"):
        add(
            "EXISTS (SELECT 1 FROM feedback f WHERE f.trace_id = t.id AND f.rating = %s)",
            1 if feedback == "up" else -1,
        )
    elif feedback == "any":
        add("EXISTS (SELECT 1 FROM feedback f WHERE f.trace_id = t.id)")
    elif feedback == "none":
        add("NOT EXISTS (SELECT 1 FROM feedback f WHERE f.trace_id = t.id)")
    if min_total_ms is not None:
        add("(t.timings->>'total_ms')::float8 >= %s", min_total_ms)
    if max_total_ms is not None:
        add("(t.timings->>'total_ms')::float8 <= %s", max_total_ms)
    if no_answer is not None:
        add("coalesce((t.extra->'generation'->>'no_answer')::boolean, false) = %s", no_answer)
    if q:
        escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        add("t.question ILIKE %s", f"%{escaped}%")
    return (" WHERE " + " AND ".join(where)) if where else "", params


@router.get("")
async def list_traces(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    conversation_id: UUID | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    model: str | None = None,
    has_error: bool | None = None,
    feedback: Literal["up", "down", "any", "none"] | None = None,
    min_total_ms: float | None = Query(default=None, ge=0),
    max_total_ms: float | None = Query(default=None, ge=0),
    no_answer: bool | None = None,
    q: str | None = Query(default=None, min_length=1, max_length=200),
):
    """Yeniden eskiye bir sayfa. Liste öğelerinde parçalar yoktur (`hit_count` vardır); ayrıntı tekil uçtadır.

    Süzgeçler: tarih aralığı (`date_from`, `date_to`; ISO 8601), `model`, `has_error`, `feedback`
    (up | down | any | none), süre eşiği (`min_total_ms`, `max_total_ms`), `no_answer`, soru metni (`q`).
    """
    where, params = build_filters(
        conversation_id=conversation_id,
        date_from=date_from,
        date_to=date_to,
        model=model,
        has_error=has_error,
        feedback=feedback,
        min_total_ms=min_total_ms,
        max_total_ms=max_total_ms,
        no_answer=no_answer,
        q=q,
    )
    total = await db.fetch_one(f"SELECT count(*) AS n FROM traces t{where}", params)
    items = await db.fetch_all(
        f"SELECT {_SUMMARY} FROM traces t{where} ORDER BY t.created_at DESC, t.id LIMIT %s OFFSET %s",
        [*params, limit, offset],
    )
    return {"items": items, "total": total["n"], "limit": limit, "offset": offset}


@router.get("/models")
async def list_trace_models():
    """İzlerde geçen model adları (süzgeç listesi için)."""
    rows = await db.fetch_all(
        "SELECT model, count(*) AS count FROM traces WHERE model IS NOT NULL GROUP BY model ORDER BY count DESC"
    )
    return rows


@router.get("/{trace_id}")
async def get_trace(trace_id: UUID):
    trace = await tracing.get_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "İz bulunamadı")
    feedback = await db.fetch_one(
        "SELECT CASE WHEN rating > 0 THEN 'up' ELSE 'down' END AS rating, reason, comment, updated_at "
        "FROM feedback WHERE trace_id = %s LIMIT 1",
        (trace_id,),
    )
    trace["feedback"] = feedback
    return trace


@router.delete("/{trace_id}", status_code=204)
async def delete_trace(trace_id: UUID):
    """Tek bir izi siler (ör. yeniden çalıştırma denemeleri). Sohbetin mesajları etkilenmez."""
    if not await db.execute("DELETE FROM traces WHERE id = %s", (trace_id,)):
        raise HTTPException(404, "İz bulunamadı")


class ReplayRequest(BaseModel):
    # İzin kayıtlı seçeneklerinin üstüne yazılan alanlar; boşsa aynı seçenekler.
    options: RagOptions | None = None
    generation: GenerationOptions | None = None
    # true: `/api/chat` ile aynı NDJSON akışı (`meta` olayı olmadan); false: tek JSON cevabı.
    stream: bool = False


@router.post("/{trace_id}/replay")
async def replay_trace(trace_id: UUID, body: ReplayRequest | None = None):
    """Bir izin sorusunu aynı ya da değiştirilmiş seçeneklerle yeniden çalıştırır.

    Sohbete mesaj eklenmez; yeni bir iz kaydedilir (`extra.replay_of` özgün izi gösterir, `conversation_id`
    boştur). Taban, izin o andaki çözülmüş seçenekleridir (bugünkü ayarlar değil). Sohbet geçmişi yeniden
    verilmez: takip sorularında özgün soru yerine izdeki yeniden yazılmış arama sorgusu sorulur.
    """
    body = body or ReplayRequest()
    trace = await tracing.get_trace(trace_id)
    if trace is None:
        raise HTTPException(404, "İz bulunamadı")
    recorded_generation = ((trace["extra"] or {}).get("generation") or {}).get("options")
    effective = await store.effective(
        body.options,
        body.generation,
        base_rag=trace["options"] or {},
        base_generation=recorded_generation,
    )
    job = service.ChatJob(
        question=trace["rewritten_query"] or trace["question"],
        rag=effective.rag,
        generation=effective.generation,
        server=effective.server,
        trace_extra={"replay_of": str(trace_id)},
    )
    if body.stream:
        return StreamingResponse(service.stream(job), media_type="application/x-ndjson")
    outcome = await service.collect(job)
    return {"replay_of": trace_id, **service.outcome_json(outcome)}
