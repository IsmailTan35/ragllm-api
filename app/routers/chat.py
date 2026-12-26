"""Soru-cevap: sohbeti ve mesajları yönetir, cevabı RAG hattından (`app.rag.pipeline`) NDJSON olarak akıtır.

Olaylar: `meta{conversation_id}`, `sources{sources[], query}`, `token{text}`..., hata olursa
`error{message}`, en sonda `done{trace_id}`.
"""

import json
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .. import db
from ..rag import pipeline, tracing

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["sohbet"])

# Modele ve sorgu yeniden yazmaya verilen önceki mesaj sayısı.
HISTORY_MESSAGES = 6
TITLE_CHARS = 60


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None
    # İsteğe bağlı arama/üretim seçenekleri; verilmezse varsayılanlar (hibrit, TOP_K, LLM_MODEL).
    options: pipeline.RagOptions | None = None


def encode_event(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str) + "\n"


def make_title(message: str) -> str:
    return message if len(message) <= TITLE_CHARS else message[: TITLE_CHARS - 3].rstrip() + "..."


async def _save_answer(conversation_id: UUID, answer: str, sources: list[dict]) -> int:
    row = await db.fetch_one(
        "INSERT INTO messages (conversation_id, role, content, sources) "
        "VALUES (%s, 'assistant', %s, %s::jsonb) RETURNING id",
        (conversation_id, answer, json.dumps(sources, ensure_ascii=False, default=str)),
    )
    await db.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))
    return row["id"]


@router.post("/chat")
async def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Mesaj boş olamaz")

    if body.conversation_id is None:
        row = await db.fetch_one(
            "INSERT INTO conversations (title) VALUES (%s) RETURNING id", (make_title(message),)
        )
        conversation_id = row["id"]
        history: list[dict] = []
    else:
        conversation_id = body.conversation_id
        if not await db.fetch_one("SELECT 1 FROM conversations WHERE id = %s", (conversation_id,)):
            raise HTTPException(404, "Sohbet bulunamadı")
        recent = await db.fetch_all(
            "SELECT role, content FROM messages WHERE conversation_id = %s ORDER BY id DESC LIMIT %s",
            (conversation_id, HISTORY_MESSAGES),
        )
        history = list(reversed(recent))

    await db.execute(
        "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s)",
        (conversation_id, message),
    )

    async def stream():
        yield encode_event({"type": "meta", "conversation_id": conversation_id})
        ctx = pipeline.new_context(message, history, body.options, conversation_id)
        async for event in pipeline.answer(ctx):
            yield encode_event(event)

        trace_id = None
        try:
            if ctx.answer:
                ctx.trace.message_id = await _save_answer(
                    conversation_id, ctx.answer, pipeline.build_sources(ctx.hits)
                )
            trace_id = await tracing.save(ctx.trace)
        except Exception:  # noqa: BLE001 - kayıt hatası akışı yarıda kesmesin; `done` yine gönderilir
            log.exception("Cevap ya da iz kaydedilemedi")
        yield encode_event({"type": "done", "trace_id": trace_id})

    return StreamingResponse(stream(), media_type="application/x-ndjson")
