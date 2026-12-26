"""Soru-cevap: sohbeti ve mesajları yönetir, cevabı RAG hattından NDJSON olarak akıtır.

Olaylar (sırayla): `meta{conversation_id}`, `sources{sources[], query}`, `token{text}`..., hata olursa
`error{message, code}`, en sonda `done{trace_id, ...}`. İsteğe bağlı olaylar: `queue` (üretim sırası
bekleniyorsa, ilk `token`'dan önce), `followups` ve `title` (`done`'dan önce). Tam liste: docs/api/chat.md.

Aynı akışı üç uç nokta üretir: yeni soru (`POST /api/chat`), son cevabı yeniden üretme
(`POST /api/conversations/{id}/regenerate`) ve kullanıcı mesajını düzenleyip oradan devam etme
(`POST /api/conversations/{id}/messages/{message_id}/edit`). Ortak gövde `_chat_service.py` içindedir.
"""

import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .. import db
from ..rag import pipeline
from ..rag.generation import GenerationOptions
from . import _chat_service as service
from . import _settings_store as store

# Geriye dönük uyumluluk: bu adlar eskiden bu modülde tanımlıydı.
from ._chat_service import TITLE_CHARS, encode_event, make_title  # noqa: F401

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["sohbet"])

# Modele ve sorgu yeniden yazmaya verilen önceki mesaj sayısının varsayılanı
# (çalışma zamanında `generation.history_messages` ayarıyla değişir).
HISTORY_MESSAGES = GenerationOptions.model_fields["history_messages"].default

NDJSON = "application/x-ndjson"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None
    # İsteğe bağlı arama seçenekleri; verilmeyen alanlar sohbetin kalıcı seçeneklerine, o da yoksa
    # çalışma zamanı ayarlarına (`/api/settings`) düşer.
    options: pipeline.RagOptions | None = None
    # İsteğe bağlı cevap üretimi seçenekleri (şablon, denetimler, takip soruları...); aynı katman sırası.
    generation: GenerationOptions | None = None


class RegenerateRequest(BaseModel):
    options: pipeline.RagOptions | None = None
    generation: GenerationOptions | None = None


class EditRequest(RegenerateRequest):
    message: str = Field(min_length=1, max_length=4000)


def _respond(job: service.ChatJob) -> StreamingResponse:
    return StreamingResponse(service.stream(job), media_type=NDJSON)


@router.post("/chat")
async def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Mesaj boş olamaz")

    if body.conversation_id is None:
        effective = await store.effective(body.options, body.generation)
        row = await db.fetch_one(
            "INSERT INTO conversations (title) VALUES (%s) RETURNING id", (make_title(message),)
        )
        conversation_id = row["id"]
        history: list[dict] = []
        summary = None
    else:
        conversation = await service.load_conversation(body.conversation_id)
        conversation_id = conversation["id"]
        effective = await store.effective(body.options, body.generation, conversation["options"])
        history, summary = await service.load_history(conversation, effective.generation)

    user = await db.fetch_one(
        "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s) RETURNING id",
        (conversation_id, message),
    )
    return _respond(
        service.ChatJob(
            question=message,
            rag=effective.rag,
            generation=effective.generation,
            server=effective.server,
            conversation_id=conversation_id,
            history=history,
            summary=summary,
            meta={"user_message_id": user["id"]},
            first_exchange=body.conversation_id is None,
        )
    )


@router.post("/conversations/{conversation_id}/regenerate")
async def regenerate(conversation_id: UUID, body: RegenerateRequest | None = None):
    """Son cevabı yeniden üretir (isteğe bağlı farklı seçeneklerle). Eski cevap sürüm olarak saklanır
    (`GET /api/conversations/{id}/messages/{message_id}/versions`); mesajın kimliği değişmez.

    Son mesaj kullanıcınınsa (önceki üretim hata verdiyse) yalnızca eksik cevap üretilir.
    """
    body = body or RegenerateRequest()
    conversation = await service.load_conversation(conversation_id)
    last = await db.fetch_all(
        "SELECT id, role, content FROM messages WHERE conversation_id = %s ORDER BY id DESC LIMIT 2",
        (conversation_id,),
    )
    if not last:
        raise HTTPException(409, "Sohbette yeniden üretilecek mesaj yok")
    if last[0]["role"] == "assistant":
        replace_id = last[0]["id"]
        user = await db.fetch_one(
            "SELECT id, content FROM messages WHERE conversation_id = %s AND role = 'user' AND id < %s "
            "ORDER BY id DESC LIMIT 1",
            (conversation_id, replace_id),
        )
        if user is None:
            raise HTTPException(409, "Cevabın ait olduğu kullanıcı mesajı bulunamadı")
    else:
        replace_id, user = None, last[0]

    effective = await store.effective(body.options, body.generation, conversation["options"])
    history, summary = await service.load_history(conversation, effective.generation, before_message_id=user["id"])
    return _respond(
        service.ChatJob(
            question=user["content"],
            rag=effective.rag,
            generation=effective.generation,
            server=effective.server,
            conversation_id=conversation_id,
            history=history,
            summary=summary,
            meta={"user_message_id": user["id"], "regenerated_message_id": replace_id},
            replace_message_id=replace_id,
            trace_extra={"regenerate": True},
        )
    )


@router.post("/conversations/{conversation_id}/messages/{message_id}/edit")
async def edit_message(conversation_id: UUID, message_id: int, body: EditRequest):
    """Bir kullanıcı mesajını değiştirir ve sohbeti oradan sürdürür: sonraki tüm mesajlar silinir,
    yeni metne cevap üretilir. Özgün metin mesajın `meta.original_content` alanında kalır."""
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Mesaj boş olamaz")
    conversation = await service.load_conversation(conversation_id)
    target = await db.fetch_one(
        "SELECT id, role, content, meta FROM messages WHERE id = %s AND conversation_id = %s",
        (message_id, conversation_id),
    )
    if target is None:
        raise HTTPException(404, "Mesaj bulunamadı")
    if target["role"] != "user":
        raise HTTPException(409, "Yalnızca kullanıcı mesajları düzenlenebilir")

    first = await db.fetch_one(
        "SELECT min(id) AS id FROM messages WHERE conversation_id = %s", (conversation_id,)
    )
    meta = {**(target["meta"] or {}), "edited": True}
    meta.setdefault("original_content", target["content"])
    async with db.pool.connection() as conn:
        cur = await conn.execute(
            "DELETE FROM messages WHERE conversation_id = %s AND id > %s", (conversation_id, message_id)
        )
        removed = cur.rowcount
        await conn.execute(
            "UPDATE messages SET content = %s, meta = %s::jsonb WHERE id = %s",
            (message, service.to_jsonb(meta), message_id),
        )
        # Özet silinen mesajları kapsıyorsa geçersizdir.
        await conn.execute(
            "UPDATE conversations SET summary = NULL, summary_upto = NULL "
            "WHERE id = %s AND summary_upto >= %s",
            (conversation_id, message_id),
        )
        # Başlık ilk mesajdan kendiliğinden türetilmişse yeni metne uyarlanır (elle verilen başlık kalır).
        if first["id"] == message_id and conversation["title"] == make_title(target["content"]):
            await conn.execute(
                "UPDATE conversations SET title = %s WHERE id = %s", (make_title(message), conversation_id)
            )
    if conversation.get("summary_upto") is not None and conversation["summary_upto"] >= message_id:
        conversation = {**conversation, "summary": None, "summary_upto": None}

    effective = await store.effective(body.options, body.generation, conversation["options"])
    history, summary = await service.load_history(conversation, effective.generation, before_message_id=message_id)
    return _respond(
        service.ChatJob(
            question=message,
            rag=effective.rag,
            generation=effective.generation,
            server=effective.server,
            conversation_id=conversation_id,
            history=history,
            summary=summary,
            meta={"user_message_id": message_id, "edited": True, "removed_messages": removed},
            trace_extra={"edit": True},
        )
    )
