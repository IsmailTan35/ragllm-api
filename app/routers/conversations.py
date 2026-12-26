"""Sohbetler: listeleme, mesajlarıyla okuma ve silme. Mesaj üretimi `chat.py` içindedir."""

from uuid import UUID

from fastapi import APIRouter, HTTPException

from .. import db

router = APIRouter(prefix="/api/conversations", tags=["sohbetler"])


@router.get("")
async def list_conversations():
    return await db.fetch_all(
        "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
    )


@router.get("/{conversation_id}")
async def get_conversation(conversation_id: UUID):
    conversation = await db.fetch_one(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE id = %s",
        (conversation_id,),
    )
    if conversation is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    conversation["messages"] = await db.fetch_all(
        "SELECT id, role, content, sources, created_at FROM messages WHERE conversation_id = %s ORDER BY id",
        (conversation_id,),
    )
    return conversation


@router.delete("/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID):
    deleted = await db.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))
    if not deleted:
        raise HTTPException(404, "Sohbet bulunamadı")
