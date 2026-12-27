"""Shared body of the chat stream: `/api/chat`, regeneration, message editing and trace replay
all run the same job (`ChatJob`).

Generation runs in a task separate from the request's stream and writes events to a queue. If the client
disconnects, the side reading the stream cancels the task; the task saves the answer so far with an
"interrupted" mark. (The save is outside the cancelled request scope, so the database calls complete.)

It is not loaded as a router because its name starts with `_`.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from fastapi import HTTPException

from .. import db
from ..rag import generation, pipeline, tracing
from ..rag.generation import GenerationOptions, GenerationRun
from ..rag.pipeline import RagOptions
from . import _settings_store as store

log = logging.getLogger(__name__)

TITLE_CHARS = 60
# The summary is updated once at least this many new messages leave the window (to avoid an LLM call per request).
SUMMARY_BATCH = 2

# Generation tasks running in the background (kept so the garbage collector does not cut them short).
_tasks: set[asyncio.Task] = set()


def encode_event(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str) + "\n"


def make_title(message: str) -> str:
    return message if len(message) <= TITLE_CHARS else message[: TITLE_CHARS - 3].rstrip() + "..."


def to_jsonb(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


@dataclass
class ChatJob:
    question: str
    rag: RagOptions
    generation: GenerationOptions
    server: store.ServerSettings
    # None: a run not tied to a conversation (trace replay); no message is saved.
    conversation_id: UUID | None = None
    history: list[dict] = field(default_factory=list)
    summary: str | None = None
    # Fields added to the `meta` event (e.g. user_message_id).
    meta: dict[str, Any] = field(default_factory=dict)
    # If given, no new message is added; this message is overwritten and the old one is kept as a version.
    replace_message_id: int | None = None
    # Things added to the trace's `extra` field (e.g. {"replay_of": ...}).
    trace_extra: dict[str, Any] = field(default_factory=dict)
    # Is this the first question of a new conversation? (for auto_title)
    first_exchange: bool = False
    # True while generating; on client disconnect the task is cancelled only in this phase (so the save completes).
    generating: bool = False


@dataclass
class ChatOutcome:
    run: GenerationRun
    message_id: int | None = None
    trace_id: UUID | None = None
    events: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- history


async def load_conversation(conversation_id: UUID) -> dict:
    row = await db.fetch_one(
        "SELECT id, title, options, summary, summary_upto FROM conversations WHERE id = %s", (conversation_id,)
    )
    if row is None:
        raise HTTPException(404, "Conversation not found")
    return row


async def load_history(
    conversation: dict, gen: GenerationOptions, before_message_id: int | None = None
) -> tuple[list[dict], str | None]:
    """Returns (the latest messages given to the model, the summary of those outside the window).

    If `before_message_id` is given, only the messages before it are taken (regeneration and editing).
    """
    params: list[Any] = [conversation["id"]]
    where = ""
    if before_message_id is not None:
        where = " AND id < %s"
        params.append(before_message_id)
    recent = await db.fetch_all(
        f"SELECT id, role, content FROM messages WHERE conversation_id = %s{where} ORDER BY id DESC LIMIT %s",
        [*params, gen.history_messages],
    )
    history = list(reversed(recent))
    summary = None
    upto = conversation.get("summary_upto")
    if gen.summarize_history and conversation.get("summary") and upto is not None:
        # The summary is used only if it covers just the messages before the first message in the window.
        if (not history or upto < history[0]["id"]) and (before_message_id is None or upto < before_message_id):
            summary = conversation["summary"]
    return [{"role": m["role"], "content": m["content"]} for m in history], summary


async def update_summary(conversation_id: UUID, gen: GenerationOptions, model: str | None) -> bool:
    """Folds the messages that left the window into the summary. Runs in the background after the answer is sent."""
    if not gen.summarize_history:
        return False
    conversation = await db.fetch_one(
        "SELECT summary, summary_upto FROM conversations WHERE id = %s", (conversation_id,)
    )
    if conversation is None:
        return False
    rows = await db.fetch_all(
        "SELECT id, role, content FROM messages WHERE conversation_id = %s ORDER BY id", (conversation_id,)
    )
    older = rows[: max(len(rows) - gen.history_messages, 0)]
    upto = conversation["summary_upto"] or 0
    pending = [m for m in older if m["id"] > upto]
    if len(pending) < SUMMARY_BATCH:
        return False
    summary = await generation.summarize_messages(conversation["summary"], pending, model)
    if not summary:
        return False
    await db.execute(
        "UPDATE conversations SET summary = %s, summary_upto = %s WHERE id = %s",
        (summary, pending[-1]["id"], conversation_id),
    )
    return True


# ---------------------------------------------------------------- persistence


async def _save_message(job: ChatJob, run: GenerationRun) -> int | None:
    answer = run.ctx.answer
    if job.conversation_id is None or not answer.strip():
        return None
    sources, meta = to_jsonb(run.saved_sources()), run.message_meta()
    async with db.pool.connection() as conn:
        if job.replace_message_id is None:
            cur = await conn.execute(
                "INSERT INTO messages (conversation_id, role, content, sources, meta) "
                "VALUES (%s, 'assistant', %s, %s::jsonb, %s::jsonb) RETURNING id",
                (job.conversation_id, answer, sources, to_jsonb(meta)),
            )
            message_id = (await cur.fetchone())["id"]
        else:
            message_id = job.replace_message_id
            cur = await conn.execute(
                "SELECT content, sources, meta, created_at FROM messages WHERE id = %s FOR UPDATE", (message_id,)
            )
            old = await cur.fetchone()
            if old is None:
                return None
            cur = await conn.execute(
                "SELECT coalesce(max(version), 0) AS n FROM message_versions WHERE message_id = %s", (message_id,)
            )
            version = (await cur.fetchone())["n"] + 1
            cur = await conn.execute(
                "DELETE FROM feedback WHERE message_id = %s RETURNING rating, reason, comment", (message_id,)
            )
            old_feedback = await cur.fetchone()
            old_meta = {**(old["meta"] or {}), **({"feedback": old_feedback} if old_feedback else {})}
            await conn.execute(
                "INSERT INTO message_versions (message_id, version, content, sources, meta, created_at) "
                "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s)",
                (message_id, version, old["content"], to_jsonb(old["sources"]), to_jsonb(old_meta), old["created_at"]),
            )
            meta["version"] = version + 1
            await conn.execute(
                "UPDATE messages SET content = %s, sources = %s::jsonb, meta = %s::jsonb, created_at = now() "
                "WHERE id = %s",
                (answer, sources, to_jsonb(meta), message_id),
            )
        await conn.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (job.conversation_id,))
    return message_id


async def _persist(job: ChatJob, outcome: ChatOutcome) -> None:
    run = outcome.run
    try:
        outcome.message_id = await _save_message(job, run)
        run.ctx.trace.message_id = outcome.message_id
        run.ctx.trace.extra.update(job.trace_extra)
        outcome.trace_id = await tracing.save(run.ctx.trace)
    except Exception:  # noqa: BLE001 - a save error must not cut the stream short; `done` is still sent
        log.exception("Could not save the answer or the trace")


# ---------------------------------------------------------------- execution


async def execute(job: ChatJob, emit: Callable[[dict], None]) -> ChatOutcome:
    """Runs the job; reports events through `emit`. If cancelled, it saves the partial answer and returns
    without raising `CancelledError` (the caller has already dropped the stream)."""
    if job.conversation_id is not None:
        emit({"type": "meta", "conversation_id": job.conversation_id, **job.meta})
    ctx = pipeline.new_context(job.question, job.history, job.rag, job.conversation_id)
    run = GenerationRun(
        ctx,
        job.generation,
        summary=job.summary,
        max_concurrent=job.server.max_concurrent_generations,
        timeout_s=job.server.generation_timeout_s,
    )
    outcome = ChatOutcome(run=run)
    cancelled = False
    job.generating = True
    try:
        async for event in run.events():
            emit(event)
        job.generating = False
    except asyncio.CancelledError:
        job.generating = False
        # The client disconnected: the task absorbs the cancel request and completes the save.
        cancelled = True
        run.interrupted = "client_disconnected"
        ctx.trace.finish()
        task = asyncio.current_task()
        if task is not None:
            task.uncancel()
    run.finalize()
    await _persist(job, outcome)
    if cancelled:
        log.info("Client disconnected; saved a partial answer of %d characters", len(ctx.answer))
        return outcome

    if job.first_exchange and job.server.auto_title and outcome.message_id and job.conversation_id:
        title = await generation.generate_title(job.question, job.rag.model, make_title(job.question))
        await db.execute("UPDATE conversations SET title = %s WHERE id = %s", (title, job.conversation_id))
        emit({"type": "title", "title": title})
    emit({"type": "done", "trace_id": outcome.trace_id, "message_id": outcome.message_id, **run.done_fields()})
    return outcome


async def _produce(job: ChatJob, queue: asyncio.Queue) -> None:
    try:
        outcome = await execute(job, queue.put_nowait)
    except Exception:  # noqa: BLE001 - an unexpected error must not leave the stream hanging
        log.exception("Chat job ended unexpectedly")
        queue.put_nowait({"type": "error", "message": "Unexpected server error", "code": "internal_error"})
        queue.put_nowait({"type": "done", "trace_id": None})
        outcome = None
    finally:
        queue.put_nowait(None)
    # After the stream ends: the summary of old messages (for the next request).
    if outcome is not None and job.conversation_id is not None and outcome.message_id is not None:
        try:
            await update_summary(job.conversation_id, job.generation, job.rag.model)
        except Exception:  # noqa: BLE001 - the summary is optional
            log.exception("Could not update the conversation summary")


async def stream(job: ChatJob) -> AsyncIterator[str]:
    """NDJSON lines. If the reader stops midway (client disconnected) the generation task is cancelled."""
    queue: asyncio.Queue = asyncio.Queue()
    task = asyncio.create_task(_produce(job, queue))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    finished = False
    try:
        while True:
            event = await queue.get()
            if event is None:
                finished = True
                break
            yield encode_event(event)
    finally:
        if not finished and not task.done() and job.generating:
            task.cancel()


async def collect(job: ChatJob) -> ChatOutcome:
    """For callers that want a single response instead of a stream: collects the events."""
    events: list[dict] = []
    outcome = await execute(job, events.append)
    outcome.events = events
    return outcome


def outcome_json(outcome: ChatOutcome) -> dict[str, Any]:
    run = outcome.run
    error = next((e for e in outcome.events if e["type"] == "error"), None)
    return {
        "answer": run.ctx.answer,
        "query": run.ctx.query,
        "sources": run.saved_sources(),
        "trace_id": outcome.trace_id,
        "message_id": outcome.message_id,
        "model": run.ctx.options.model,
        "options": run.ctx.options.model_dump(mode="json"),
        "timings": run.ctx.trace.timings,
        "followups": run.followups,
        "error": {"message": error["message"], "code": error.get("code")} if error else None,
        **run.done_fields(),
    }
