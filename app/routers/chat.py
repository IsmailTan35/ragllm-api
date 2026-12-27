"""Question answering: manages the conversation and messages, streams the answer from the RAG pipeline as NDJSON.

Events (in order): `meta{conversation_id}`, `sources{sources[], query}`, `token{text}`..., on error
`error{message, code}`, and last `done{trace_id, ...}`. Optional events: `queue` (when waiting for a
generation slot, before the first `token`), `followups` and `title` (before `done`). Full list: docs/api/chat.md.

Three endpoints produce the same stream: a new question (`POST /api/chat`), regenerating the last answer
(`POST /api/conversations/{id}/regenerate`) and editing a user message and continuing from there
(`POST /api/conversations/{id}/messages/{message_id}/edit`). The shared body is in `_chat_service.py`.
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

# Backward compatibility: these names used to be defined in this module.
from ._chat_service import TITLE_CHARS, encode_event, make_title  # noqa: F401

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["chat"])

# Default number of previous messages given to the model and to query rewriting
# (changed at runtime by the `generation.history_messages` setting).
HISTORY_MESSAGES = GenerationOptions.model_fields["history_messages"].default

NDJSON = "application/x-ndjson"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None
    # Optional retrieval options; fields not given fall back to the conversation's saved options, and failing
    # that to the runtime settings (`/api/settings`).
    options: pipeline.RagOptions | None = None
    # Optional answer generation options (template, checks, follow-up questions...); same layer order.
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
        raise HTTPException(400, "The message cannot be empty")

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
    """Regenerates the last answer (optionally with different options). The old answer is kept as a version
    (`GET /api/conversations/{id}/messages/{message_id}/versions`); the message id does not change.

    If the last message is the user's (the previous generation failed), only the missing answer is generated.
    """
    body = body or RegenerateRequest()
    conversation = await service.load_conversation(conversation_id)
    last = await db.fetch_all(
        "SELECT id, role, content FROM messages WHERE conversation_id = %s ORDER BY id DESC LIMIT 2",
        (conversation_id,),
    )
    if not last:
        raise HTTPException(409, "The conversation has no message to regenerate")
    if last[0]["role"] == "assistant":
        replace_id = last[0]["id"]
        user = await db.fetch_one(
            "SELECT id, content FROM messages WHERE conversation_id = %s AND role = 'user' AND id < %s "
            "ORDER BY id DESC LIMIT 1",
            (conversation_id, replace_id),
        )
        if user is None:
            raise HTTPException(409, "The user message this answer belongs to was not found")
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
    """Changes a user message and continues the conversation from there: all later messages are deleted
    and an answer is generated for the new text. The original text stays in the message's `meta.original_content`."""
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "The message cannot be empty")
    conversation = await service.load_conversation(conversation_id)
    target = await db.fetch_one(
        "SELECT id, role, content, meta FROM messages WHERE id = %s AND conversation_id = %s",
        (message_id, conversation_id),
    )
    if target is None:
        raise HTTPException(404, "Message not found")
    if target["role"] != "user":
        raise HTTPException(409, "Only user messages can be edited")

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
        # The summary is invalid if it covers the deleted messages.
        await conn.execute(
            "UPDATE conversations SET summary = NULL, summary_upto = NULL "
            "WHERE id = %s AND summary_upto >= %s",
            (conversation_id, message_id),
        )
        # If the title was derived automatically from the first message it follows the new text (a manual title stays).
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
