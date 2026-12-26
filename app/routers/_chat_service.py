"""Sohbet akışının ortak gövdesi: `/api/chat`, yeniden üretme, mesaj düzenleme ve iz yeniden çalıştırma
aynı işi (`ChatJob`) çalıştırır.

Üretim, isteğin akışından ayrı bir görevde yürür ve olayları bir kuyruğa yazar. İstemci bağlantıyı
keserse akışı okuyan taraf görevi iptal eder; görev o ana kadarki cevabı "yarıda kesildi" işaretiyle
kaydeder. (Kayıt, iptal edilen istek kapsamının dışında kaldığı için veritabanı çağrıları tamamlanır.)

Adı `_` ile başladığı için router olarak yüklenmez.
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
# Özet, pencerenin dışına en az bu kadar yeni mesaj çıktığında güncellenir (her istekte LLM çağırmamak için).
SUMMARY_BATCH = 2

# Arka planda süren üretim görevleri (çöp toplayıcı yarıda kesmesin diye tutulur).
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
    # None: sohbete bağlı olmayan çalıştırma (iz yeniden çalıştırma); mesaj kaydedilmez.
    conversation_id: UUID | None = None
    history: list[dict] = field(default_factory=list)
    summary: str | None = None
    # `meta` olayına eklenen alanlar (ör. user_message_id).
    meta: dict[str, Any] = field(default_factory=dict)
    # Verilirse yeni mesaj eklenmez; bu mesajın yerine yazılır ve eskisi sürüm olarak saklanır.
    replace_message_id: int | None = None
    # İzin `extra` alanına eklenenler (ör. {"replay_of": ...}).
    trace_extra: dict[str, Any] = field(default_factory=dict)
    # Yeni sohbetin ilk sorusu mu? (auto_title için)
    first_exchange: bool = False
    # Üretim sürerken True; istemci koptuğunda görev yalnızca bu aşamada iptal edilir (kayıt yarıda kalmasın).
    generating: bool = False


@dataclass
class ChatOutcome:
    run: GenerationRun
    message_id: int | None = None
    trace_id: UUID | None = None
    events: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- geçmiş


async def load_conversation(conversation_id: UUID) -> dict:
    row = await db.fetch_one(
        "SELECT id, title, options, summary, summary_upto FROM conversations WHERE id = %s", (conversation_id,)
    )
    if row is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    return row


async def load_history(
    conversation: dict, gen: GenerationOptions, before_message_id: int | None = None
) -> tuple[list[dict], str | None]:
    """(modele verilen son mesajlar, pencerenin dışında kalanların özeti) döndürür.

    `before_message_id` verilirse yalnızca ondan önceki mesajlar alınır (yeniden üretme ve düzenleme).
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
        # Özet yalnızca penceredeki ilk mesajdan önceki mesajları kapsıyorsa kullanılır.
        if (not history or upto < history[0]["id"]) and (before_message_id is None or upto < before_message_id):
            summary = conversation["summary"]
    return [{"role": m["role"], "content": m["content"]} for m in history], summary


async def update_summary(conversation_id: UUID, gen: GenerationOptions, model: str | None) -> bool:
    """Pencerenin dışına çıkan mesajları özete katar. Cevap gönderildikten sonra arka planda çalışır."""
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


# ---------------------------------------------------------------- kayıt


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
    except Exception:  # noqa: BLE001 - kayıt hatası akışı yarıda kesmesin; `done` yine gönderilir
        log.exception("Cevap ya da iz kaydedilemedi")


# ---------------------------------------------------------------- çalıştırma


async def execute(job: ChatJob, emit: Callable[[dict], None]) -> ChatOutcome:
    """İşi çalıştırır; olayları `emit` ile bildirir. İptal edilirse yarım cevabı kaydedip `CancelledError`
    fırlatmadan döner (çağıran zaten akışı bırakmıştır)."""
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
        # İstemci bağlantıyı kesti: görev iptal isteğini üstlenir ve kaydı tamamlar.
        cancelled = True
        run.interrupted = "client_disconnected"
        ctx.trace.finish()
        task = asyncio.current_task()
        if task is not None:
            task.uncancel()
    run.finalize()
    await _persist(job, outcome)
    if cancelled:
        log.info("İstemci bağlantıyı kesti; %d karakterlik yarım cevap kaydedildi", len(ctx.answer))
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
    except Exception:  # noqa: BLE001 - beklenmeyen hata akışı askıda bırakmasın
        log.exception("Sohbet işi beklenmedik biçimde sonlandı")
        queue.put_nowait({"type": "error", "message": "Beklenmeyen sunucu hatası", "code": "internal_error"})
        queue.put_nowait({"type": "done", "trace_id": None})
        outcome = None
    finally:
        queue.put_nowait(None)
    # Akış bittikten sonra: eski mesajların özeti (bir sonraki istek için).
    if outcome is not None and job.conversation_id is not None and outcome.message_id is not None:
        try:
            await update_summary(job.conversation_id, job.generation, job.rag.model)
        except Exception:  # noqa: BLE001 - özet isteğe bağlıdır
            log.exception("Sohbet özeti güncellenemedi")


async def stream(job: ChatJob) -> AsyncIterator[str]:
    """NDJSON satırları. Okuyan taraf yarıda bırakırsa (istemci koptu) üretim görevi iptal edilir."""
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
    """Akış yerine tek cevap isteyenler için: olayları toplar."""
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
