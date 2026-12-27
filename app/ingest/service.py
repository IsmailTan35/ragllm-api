"""Document processing: text extraction → chunking → embedding → writing to the database.

- Each document is processed as an asyncio task; at most `INGEST_CONCURRENCY` documents run at once,
  the others wait in the `queued` stage.
- Stage and percentage are written to the document record (`stage`, `progress`, `stage_detail`); the same
  write also refreshes `heartbeat_at`. A document whose heartbeat goes stale counts as interrupted
  (see `fail_stale`).
- On reindexing, the old chunks stay in place until the new ones are ready and are swapped in a single
  transaction: search never sees empty or mixed chunks.
"""

import asyncio
import contextlib
import logging
import time
from pathlib import Path
from uuid import UUID

from psycopg.types.json import Jsonb

from .. import db
from ..config import settings
from ..llm import ollama
from . import store
from .chunking import ChunkSettings, chunk_pages, embedding_text, full_text, normalize, page_offsets
from .parsing import extract_pages

log = logging.getLogger(__name__)

STAGES = ("queued", "extracting", "ocr", "chunking", "embedding", "writing", "done", "failed")

# How the progress percentage is split across the stages.
EXTRACT_END, CHUNK_END, EMBED_END = 30, 40, 95

FLUSH_SECONDS = 0.3
HEARTBEAT_SECONDS = 10
# A job whose heartbeat is this stale counts as interrupted.
STALE_SECONDS = 90
# Wait time for jobs started by the old code (wave 0), which wrote no stage info.
LEGACY_STALE_SECONDS = 15 * 60
SWEEP_SECONDS = 30

INTERRUPTED = "Processing was interrupted because the server restarted. Start it again with \"Retry\"."

_tasks: dict[UUID, asyncio.Task] = {}
_slots = asyncio.Semaphore(max(1, settings.ingest_concurrency))
_sweeper: asyncio.Task | None = None


class Progress:
    """In-memory processing state. Also written from the text extraction thread (simple assignments only)."""

    def __init__(self) -> None:
        self.stage = "queued"
        self.percent = 0
        self.detail: str | None = None
        self.dirty = True

    def set(self, stage: str, percent: float, detail: str | None = None) -> None:
        self.stage, self.percent, self.detail = stage, max(0, min(100, int(percent))), detail
        self.dirty = True


def default_settings() -> ChunkSettings:
    return ChunkSettings(size=settings.chunk_size, overlap=settings.chunk_overlap)


def settings_from(stored: dict | None) -> ChunkSettings:
    """The settings stored on the document; the defaults if missing (wave 0 document) or no longer valid."""
    if not stored:
        return default_settings()
    try:
        known = {key: stored[key] for key in ChunkSettings.__dataclass_fields__ if key in stored}
        return ChunkSettings(**known)
    except (TypeError, ValueError):
        return default_settings()


def is_active(document_id: UUID) -> bool:
    return document_id in _tasks


def schedule(document_id: UUID, path: Path, filename: str, chunking: ChunkSettings, *, reindex: bool = False) -> None:
    """Starts processing the document in the background (the caller must have set it to `processing` already)."""
    if document_id in _tasks:
        raise RuntimeError("The document is already being processed")
    task = asyncio.create_task(_run(document_id, path, filename, chunking, reindex))
    _tasks[document_id] = task
    task.add_done_callback(lambda _t: _tasks.pop(document_id, None))


def cancel(document_id: UUID) -> None:
    task = _tasks.get(document_id)
    if task is not None:
        task.cancel()


async def ingest_document(document_id: UUID, path: Path) -> None:
    """Processes the document with the default settings and waits for it (wave 0 compatible entry point)."""
    row = await store.get_stored(document_id)
    filename = row["filename"] if row else path.name
    await _run(document_id, path, filename, settings_from(row["chunking"] if row else None), False)


# ---------------------------------------------------------------------------- processing


async def _flush_loop(document_id: UUID, progress: Progress) -> None:
    last = 0.0
    while True:
        if progress.dirty or time.monotonic() - last >= HEARTBEAT_SECONDS:
            progress.dirty = False
            try:
                await db.execute(
                    "UPDATE documents SET stage = %s, progress = %s, stage_detail = %s, heartbeat_at = now() "
                    "WHERE id = %s AND status = 'processing'",
                    (progress.stage, progress.percent, progress.detail, document_id),
                )
                last = time.monotonic()
            except Exception:  # noqa: BLE001 - processing must not stop because progress could not be written
                log.warning("Could not write progress: %s", document_id, exc_info=True)
        await asyncio.sleep(FLUSH_SECONDS)


async def _embed(
    texts: list[str], progress: Progress, stage: str, start: int, end: int, unit: str
) -> list[list[float]]:
    """Embeds the texts in batches; updates the progress after each batch."""
    out: list[list[float]] = []
    for offset in range(0, len(texts), ollama.EMBED_BATCH):
        out.extend(await ollama.embed(texts[offset : offset + ollama.EMBED_BATCH]))
        progress.set(stage, start + (end - start) * len(out) / len(texts), f"{len(out)}/{len(texts)} {unit}")
    return out


async def _process(document_id: UUID, path: Path, filename: str, chunking: ChunkSettings, progress: Progress) -> int:
    if not path.exists():
        raise ValueError("The uploaded file was not found on disk; upload the document again.")

    progress.set("extracting", 1)

    def on_extract(stage: str, done: int, total: int) -> None:
        detail = f"OCR: page {done + 1}/{total}" if stage == "ocr" else f"Page {done}/{total}"
        progress.set(stage, 1 + (EXTRACT_END - 1) * done / max(total, 1), detail)

    # Text extraction and OCR are CPU-bound; they run in a separate thread so they do not block the server.
    raw_pages, used_ocr = await asyncio.to_thread(extract_pages, path, on_extract)
    pages = [(page, normalize(text)) for page, text in raw_pages]
    if not any(text for _page, text in pages):
        raise ValueError("No text could be extracted from the document (empty or unreadable file).")

    progress.set("chunking", EXTRACT_END)

    async def embed_sentences(texts: list[str]) -> list[list[float]]:
        return await _embed(texts, progress, "chunking", EXTRACT_END, CHUNK_END, "sentences")

    chunks = await chunk_pages(pages, chunking, embed_sentences)
    if not chunks:
        raise ValueError("No text could be extracted from the document (empty or unreadable file).")

    progress.set("embedding", CHUNK_END, f"0/{len(chunks)} chunks")
    texts = [embedding_text(chunk, filename, chunking.contextual) for chunk in chunks]
    embeddings = await _embed(texts, progress, "embedding", CHUNK_END, EMBED_END, "chunks")

    progress.set("writing", EMBED_END)
    offsets = page_offsets(pages)
    async with db.pool.connection() as conn:
        async with conn.transaction():
            cur = await conn.execute("SELECT 1 FROM documents WHERE id = %s FOR UPDATE", (document_id,))
            if await cur.fetchone() is None:
                log.info("Document was deleted while processing, result not written: %s", filename)
                return 0
            await conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
            await conn.execute("DELETE FROM document_pages WHERE document_id = %s", (document_id,))
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO document_pages (document_id, idx, page, char_start, content) "
                    "VALUES (%s, %s, %s, %s, %s)",
                    [
                        (document_id, idx, page, offset, text)
                        for idx, ((page, text), offset) in enumerate(zip(pages, offsets, strict=True))
                    ],
                )
                await cur.executemany(
                    "INSERT INTO chunks (document_id, idx, page, content, embedding, heading_path, char_start, "
                    "char_end) VALUES (%s, %s, %s, %s, %s::vector, %s, %s, %s)",
                    [
                        (
                            document_id,
                            idx,
                            chunk.page,
                            chunk.text,
                            db.vector_literal(embedding),
                            list(chunk.heading_path),
                            chunk.start,
                            chunk.end,
                        )
                        for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                    ],
                )
            await conn.execute(
                "UPDATE documents SET status = 'ready', error = NULL, reindex_error = NULL, page_count = %s, "
                "chunk_count = %s, used_ocr = %s, chunking = %s, char_count = %s, stage = 'done', progress = 100, "
                "stage_detail = NULL, processed_at = now(), updated_at = now(), heartbeat_at = now() WHERE id = %s",
                (len(pages), len(chunks), used_ocr, Jsonb(chunking.as_dict()), len(full_text(pages)), document_id),
            )
    return len(chunks)


async def _fail(document_id: UUID, message: str) -> None:
    """Writes the failure state. If the document's old chunks are still there (reindexing), it stays usable."""
    message = message[:500]
    await db.execute(
        """
        UPDATE documents d SET
            status = CASE WHEN kept.n > 0 THEN 'ready' ELSE 'failed' END,
            error = CASE WHEN kept.n > 0 THEN NULL ELSE %(message)s END,
            reindex_error = CASE WHEN kept.n > 0 THEN %(message)s ELSE NULL END,
            stage = CASE WHEN kept.n > 0 THEN 'done' ELSE 'failed' END,
            progress = CASE WHEN kept.n > 0 THEN 100 ELSE d.progress END,
            stage_detail = NULL,
            updated_at = now()
        FROM (SELECT count(*) AS n FROM chunks WHERE document_id = %(id)s) kept
        WHERE d.id = %(id)s AND d.status = 'processing'
        """,
        {"id": document_id, "message": message},
    )


async def _run(document_id: UUID, path: Path, filename: str, chunking: ChunkSettings, reindex: bool) -> None:
    progress = Progress()
    flusher = asyncio.create_task(_flush_loop(document_id, progress))
    try:
        async with _slots:
            count = await _process(document_id, path, filename, chunking, progress)
        if count:
            log.info("Document %s: %s (%d chunks, %s)", "re-indexed" if reindex else "processed", filename,
                     count, chunking.strategy)  # fmt: skip
    except asyncio.CancelledError:
        # Deletion or shutdown: the state is written by whoever cancelled (delete / shutdown).
        raise
    except Exception as exc:  # noqa: BLE001 - the error is shown to the user as the document status
        log.exception("Document could not be processed: %s", filename)
        await _fail(document_id, str(exc) or type(exc).__name__)
    finally:
        flusher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await flusher


# ---------------------------------------------------------------------------- interrupted jobs


async def fail_stale(document_ids: list[UUID] | None = None) -> int:
    """Fails `processing` documents with a stale heartbeat. If `document_ids` is given, those documents right away.

    Several processes can share the same database, so the "treat all processing documents as failed at
    startup" approach is not used: it would break a document another process is working on.
    """
    if document_ids is not None:
        if not document_ids:
            return 0
        condition, params = "d.id = ANY(%(ids)s)", {"ids": document_ids}
    else:
        condition = (
            "COALESCE(d.heartbeat_at, d.created_at) < now() - "
            "CASE WHEN d.heartbeat_at IS NULL THEN %(legacy)s ELSE %(stale)s END * interval '1 second'"
        )
        params = {"legacy": LEGACY_STALE_SECONDS, "stale": STALE_SECONDS}
    return await db.execute(
        f"""
        UPDATE documents d SET
            status = CASE WHEN kept.n > 0 THEN 'ready' ELSE 'failed' END,
            error = CASE WHEN kept.n > 0 THEN NULL ELSE %(message)s END,
            reindex_error = CASE WHEN kept.n > 0 THEN %(message)s ELSE NULL END,
            stage = CASE WHEN kept.n > 0 THEN 'done' ELSE 'failed' END,
            progress = CASE WHEN kept.n > 0 THEN 100 ELSE d.progress END,
            stage_detail = NULL,
            updated_at = now()
        FROM documents o
        CROSS JOIN LATERAL (SELECT count(*) AS n FROM chunks WHERE document_id = o.id) kept
        WHERE d.id = o.id AND d.status = 'processing' AND {condition}
        """,
        params | {"message": INTERRUPTED},
    )


async def fail_interrupted() -> int:
    """Called at startup so interrupted jobs (stale heartbeat) do not show as "processing" forever."""
    return await fail_stale()


async def backfill_hashes(limit: int = 500) -> int:
    """Fills in the content hash and type of documents uploaded in wave 0 (so duplicate detection sees them too)."""
    rows = await db.fetch_all(
        "SELECT id, stored_path FROM documents WHERE content_hash IS NULL ORDER BY created_at LIMIT %s", (limit,)
    )
    done = 0
    for row in rows:
        path = Path(row["stored_path"])
        if not path.exists():
            continue
        digest = await asyncio.to_thread(store.sha256_file, path)
        done += await db.execute(
            "UPDATE documents SET content_hash = %s, file_type = COALESCE(file_type, %s) "
            "WHERE id = %s AND content_hash IS NULL",
            (digest, path.suffix.lower().lstrip("."), row["id"]),
        )
    return done


async def _sweep_loop() -> None:
    while True:
        await asyncio.sleep(SWEEP_SECONDS)
        try:
            failed = await fail_stale()
            if failed:
                log.warning("%d documents marked as interrupted (stale heartbeat)", failed)
        except Exception:  # noqa: BLE001 - the sweeper must not stop on any error
            log.warning("Could not scan for interrupted jobs", exc_info=True)


async def startup() -> None:
    global _sweeper
    await fail_stale()
    await backfill_hashes()
    _sweeper = asyncio.create_task(_sweep_loop())


async def shutdown() -> None:
    """At shutdown, fails this process's unfinished jobs immediately (without waiting for the sweeper)."""
    global _sweeper
    if _sweeper is not None:
        _sweeper.cancel()
        _sweeper = None
    pending = dict(_tasks)
    for task in pending.values():
        task.cancel()
    if pending:
        await asyncio.gather(*pending.values(), return_exceptions=True)
        await fail_stale(list(pending))


# ---------------------------------------------------------------------------- extracted text


async def load_pages(document: dict) -> list[dict]:
    """The document's stored page texts. Wave 0 documents have none: it is extracted from the file and stored."""
    document_id = document["id"]
    sql = "SELECT idx, page, char_start, content FROM document_pages WHERE document_id = %s ORDER BY idx"
    rows = await db.fetch_all(sql, (document_id,))
    if rows or document["status"] != "ready":
        return rows
    stored = await store.get_stored(document_id)
    path = Path(stored["stored_path"])
    if not path.exists():
        return []
    raw_pages, _used_ocr = await asyncio.to_thread(extract_pages, path)
    pages = [(page, normalize(text)) for page, text in raw_pages]
    async with db.pool.connection() as conn:
        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.executemany(
                    "INSERT INTO document_pages (document_id, idx, page, char_start, content) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    [
                        (document_id, idx, page, offset, text)
                        for idx, ((page, text), offset) in enumerate(zip(pages, page_offsets(pages), strict=True))
                    ],
                )
            await conn.execute(
                "UPDATE documents SET char_count = %s WHERE id = %s AND char_count IS NULL",
                (len(full_text(pages)), document_id),
            )
    return await db.fetch_all(sql, (document_id,))
