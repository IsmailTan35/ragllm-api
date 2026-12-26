"""Sohbetler: listeleme (sayfalı), arama, okuma, yeniden adlandırma, sabitleme, arşivleme, kalıcı seçenekler,
başlık üretme, dışa aktarma, cevap sürümleri ve silme. Mesaj üretimi `chat.py` içindedir."""

import json
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import db
from ..rag import generation
from ..rag.generation import GenerationOptions
from ..rag.pipeline import RagOptions
from . import _chat_service as service
from . import _export as export
from . import _settings_store as store

router = APIRouter(prefix="/api/conversations", tags=["sohbetler"])

_LIST_COLUMNS = (
    "c.id, c.title, c.created_at, c.updated_at, c.pinned, c.archived, "
    "(SELECT count(*) FROM messages m WHERE m.conversation_id = c.id) AS message_count"
)
_FEEDBACK_JSON = (
    "(SELECT jsonb_build_object('rating', CASE WHEN f.rating > 0 THEN 'up' ELSE 'down' END, "
    "'reason', f.reason, 'comment', f.comment, 'updated_at', f.updated_at) "
    "FROM feedback f WHERE f.message_id = m.id) AS feedback"
)
SNIPPET_RADIUS = 80


def like_pattern(text: str) -> str:
    """ILIKE için: kullanıcının yazdığı %, _ ve \\ karakterleri düz karakter sayılır."""
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def snippet(content: str, needle: str, radius: int = SNIPPET_RADIUS) -> str:
    """Eşleşmenin çevresinden kısa bir alıntı; eşleşme bulunamazsa metnin başı."""
    flat = " ".join(content.split())
    index = flat.lower().find(needle.lower())
    if index < 0:
        return flat[: 2 * radius] + ("…" if len(flat) > 2 * radius else "")
    start, end = max(index - radius, 0), min(index + len(needle) + radius, len(flat))
    return ("…" if start else "") + flat[start:end] + ("…" if end < len(flat) else "")


@router.get("")
async def list_conversations(
    limit: int | None = Query(default=None, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    archived: Literal["false", "true", "all"] = "false",
    pinned: bool | None = None,
    q: str | None = Query(default=None, min_length=1, max_length=200),
):
    """Sabitlenenler önce, sonra son güncellenen. Arşivlenenler varsayılan olarak gizlidir.

    `limit` verilmezse bugünkü biçim döner (düz liste); verilirse `{items, total, limit, offset}`.
    `q` başlıkta arar (mesaj metninde arama için `/api/conversations/search`).
    """
    where, params = [], []
    if archived != "all":
        where.append("c.archived = %s")
        params.append(archived == "true")
    if pinned is not None:
        where.append("c.pinned = %s")
        params.append(pinned)
    if q:
        where.append("c.title ILIKE %s")
        params.append(like_pattern(q.strip()))
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    sql = f"SELECT {_LIST_COLUMNS} FROM conversations c{clause} ORDER BY c.pinned DESC, c.updated_at DESC, c.id"
    if limit is None:
        return await db.fetch_all(sql, params)
    total = await db.fetch_one(f"SELECT count(*) AS n FROM conversations c{clause}", params)
    items = await db.fetch_all(f"{sql} LIMIT %s OFFSET %s", [*params, limit, offset])
    return {"items": items, "total": total["n"], "limit": limit, "offset": offset}


@router.get("/search")
async def search_conversations(
    q: str = Query(min_length=2, max_length=200),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    archived: Literal["false", "true", "all"] = "all",
):
    """Başlıklarda ve mesaj metinlerinde büyük/küçük harf ayırmadan arar; sohbet başına en çok 3 eşleşme döner."""
    needle = q.strip()
    params: dict[str, Any] = {"p": like_pattern(needle), "limit": limit, "offset": offset}
    filter_sql = ""
    if archived != "all":
        filter_sql = " AND c.archived = %(archived)s"
        params["archived"] = archived == "true"
    where = (
        "(c.title ILIKE %(p)s OR EXISTS (SELECT 1 FROM messages m "
        "WHERE m.conversation_id = c.id AND m.content ILIKE %(p)s))" + filter_sql
    )
    total = await db.fetch_one(f"SELECT count(*) AS n FROM conversations c WHERE {where}", params)
    rows = await db.fetch_all(
        f"""
        SELECT c.id, c.title, c.created_at, c.updated_at, c.pinned, c.archived,
               c.title ILIKE %(p)s AS title_match,
               (SELECT count(*) FROM messages m WHERE m.conversation_id = c.id AND m.content ILIKE %(p)s)
                   AS match_count,
               (SELECT coalesce(jsonb_agg(x ORDER BY x.message_id), '[]'::jsonb) FROM (
                    SELECT m.id AS message_id, m.role, m.content, m.created_at FROM messages m
                    WHERE m.conversation_id = c.id AND m.content ILIKE %(p)s ORDER BY m.id LIMIT 3
               ) x) AS matches
        FROM conversations c WHERE {where}
        ORDER BY c.updated_at DESC, c.id LIMIT %(limit)s OFFSET %(offset)s
        """,
        params,
    )
    for row in rows:
        row["matches"] = [
            {
                "message_id": match["message_id"],
                "role": match["role"],
                "snippet": snippet(match["content"], needle),
                "created_at": match["created_at"],
            }
            for match in row["matches"]
        ]
    return {"items": rows, "total": total["n"], "limit": limit, "offset": offset, "q": needle}


async def _load(conversation_id: UUID) -> tuple[dict, list[dict]]:
    conversation = await db.fetch_one(
        "SELECT id, title, created_at, updated_at, pinned, archived, options, summary IS NOT NULL AS has_summary "
        "FROM conversations WHERE id = %s",
        (conversation_id,),
    )
    if conversation is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    messages = await db.fetch_all(
        f"SELECT m.id, m.role, m.content, m.sources, m.created_at, m.meta, {_FEEDBACK_JSON} "
        "FROM messages m WHERE m.conversation_id = %s ORDER BY m.id",
        (conversation_id,),
    )
    return conversation, messages


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: UUID):
    conversation, messages = await _load(conversation_id)
    conversation["messages"] = messages
    return conversation


class ConversationOptions(BaseModel):
    """Sohbet bazında kalıcı seçenekler; o sohbetteki her istekte ayarların üstüne, isteğin altına gelir."""

    model_config = ConfigDict(extra="forbid")

    # RagOptions alanlarının bir alt kümesi (ör. {"document_ids": [...], "mode": "vector"}).
    options: dict[str, Any] | None = None
    # GenerationOptions alanlarının bir alt kümesi (ör. {"template": "bullets"}).
    generation: dict[str, Any] | None = None
    # "Yalnızca şu koleksiyonlarda ara": belge işleme çalışanının `document_ids_for_collection`
    # yardımcı fonksiyonuyla her istekte belge listesine çevrilir.
    collection_ids: list[str | int] | None = Field(default=None, max_length=50)


class ConversationPatch(ConversationOptions):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    pinned: bool | None = None
    archived: bool | None = None


def _validated(model: type[BaseModel], data: dict[str, Any], label: str) -> dict[str, Any]:
    try:
        parsed = model(**data)
    except ValidationError as exc:
        detail = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise HTTPException(422, f"{label}: {detail}") from exc
    return parsed.model_dump(mode="json", include=set(data))


@router.patch("/{conversation_id}")
async def update_conversation(conversation_id: UUID, body: ConversationPatch):
    """Yeniden adlandırma, sabitleme, arşivleme ve kalıcı seçenekler. Yalnızca verilen alanlar değişir;
    `options`, `generation` ya da `collection_ids` için `null` o seçeneği temizler."""
    current = await db.fetch_one("SELECT options FROM conversations WHERE id = %s", (conversation_id,))
    if current is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    given = body.model_fields_set
    sets, params = [], []
    if "title" in given and body.title is not None:
        title = body.title.strip()
        if not title:
            raise HTTPException(422, "Başlık boş olamaz")
        sets.append("title = %s")
        params.append(title)
    for name in ("pinned", "archived"):
        if name in given and getattr(body, name) is not None:
            sets.append(f"{name} = %s")
            params.append(getattr(body, name))
    stored = dict(current["options"] or {})
    if "options" in given:
        stored["options"] = _validated(RagOptions, body.options or {}, "options")
    if "generation" in given:
        stored["generation"] = _validated(GenerationOptions, body.generation or {}, "generation")
    if "collection_ids" in given:
        stored["collection_ids"] = body.collection_ids or []
        try:
            await store.collection_document_ids(stored["collection_ids"], strict=True)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    stored = {key: value for key, value in stored.items() if value}
    if given & {"options", "generation", "collection_ids"}:
        sets.append("options = %s::jsonb")
        params.append(json.dumps(stored, ensure_ascii=False, default=str))
    if sets:
        # Ad, sabitleme ve seçenek değişikliği sohbeti listede yukarı taşımasın diye updated_at değişmez.
        await db.execute(f"UPDATE conversations SET {', '.join(sets)} WHERE id = %s", [*params, conversation_id])
    conversation = await db.fetch_one(
        f"SELECT {_LIST_COLUMNS}, c.options FROM conversations c WHERE c.id = %s", (conversation_id,)
    )
    if stored.get("collection_ids") and await store.collection_document_ids([]) is None:
        conversation["notes"] = ["Koleksiyon desteği henüz yüklü değil; collection_ids saklandı ama uygulanmıyor."]
    return conversation


@router.post("/{conversation_id}/title")
async def generate_title(conversation_id: UUID):
    """Sohbetin ilk kullanıcı mesajından LLM ile kısa bir başlık üretir ve kaydeder."""
    conversation = await db.fetch_one("SELECT id, title FROM conversations WHERE id = %s", (conversation_id,))
    if conversation is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    first = await db.fetch_one(
        "SELECT content FROM messages WHERE conversation_id = %s AND role = 'user' ORDER BY id LIMIT 1",
        (conversation_id,),
    )
    if first is None:
        raise HTTPException(409, "Sohbette başlık üretilecek mesaj yok")
    effective = await store.effective()
    fallback = service.make_title(first["content"])
    title = await generation.generate_title(first["content"], effective.rag.model, fallback="")
    generated = bool(title)
    title = title or fallback
    await db.execute("UPDATE conversations SET title = %s WHERE id = %s", (title, conversation_id))
    # generated=false: model cevap vermedi ya da çıktısı kullanılamadı; başlık ilk mesajdan kesildi.
    return {"id": conversation_id, "title": title, "generated": generated, "model": effective.rag.model}


@router.get("/{conversation_id}/messages/{message_id}/versions")
async def list_versions(conversation_id: UUID, message_id: int):
    """Yeniden üretilen bir cevabın eski sürümleri (eskiden yeniye) ve güncel sürüm numarası."""
    message = await db.fetch_one(
        "SELECT id, meta FROM messages WHERE id = %s AND conversation_id = %s", (message_id, conversation_id)
    )
    if message is None:
        raise HTTPException(404, "Mesaj bulunamadı")
    versions = await db.fetch_all(
        "SELECT version, content, sources, meta, created_at, replaced_at FROM message_versions "
        "WHERE message_id = %s ORDER BY version",
        (message_id,),
    )
    return {"message_id": message_id, "current_version": len(versions) + 1, "versions": versions}


@router.get("/{conversation_id}/export")
async def export_conversation(
    conversation_id: UUID,
    format: Literal["markdown", "json"] = "markdown",
    download: bool = False,
):
    """Sohbeti kaynaklarıyla dışa aktarır. `download=true` ise dosya olarak indirilir."""
    conversation, messages = await _load(conversation_id)
    now = datetime.now(UTC)
    if format == "json":
        payload = json.loads(json.dumps(export.to_json(conversation, messages, now), default=str))
        response = JSONResponse(payload)
        extension = "json"
    else:
        response = PlainTextResponse(
            export.to_markdown(conversation, messages, now), media_type="text/markdown; charset=utf-8"
        )
        extension = "md"
    if download:
        name = export.filename(conversation["title"], extension)
        response.headers["Content-Disposition"] = f'attachment; filename="{name}"'
    return response


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID):
    deleted = await db.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))
    if not deleted:
        raise HTTPException(404, "Sohbet bulunamadı")
