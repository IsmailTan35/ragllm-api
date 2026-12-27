"""PostgreSQL → Qdrant sync.

The source of truth is the `chunks` table. The document processing code knows nothing about Qdrant; sync works so:

1. The triggers in `0010_vector_sync.sql` send a NOTIFY on the `chunks_changed` channel whenever `chunks`
   changes, and write the ids of rows updated in place to the `vector_sync_dirty` table.
2. `run()` (a background task started at API startup) listens on this channel and calls `reconcile()` on every
   notification. Even if a notification is missed (a change made while the backend is down), it compares
   again at startup and every `POLL_SECONDS`.
3. `reconcile()` compares ids: chunks that are in PostgreSQL but not in Qdrant (and those marked "dirty")
   are written, those in Qdrant but not in PostgreSQL are deleted. The embedding is not recomputed;
   the vector in PostgreSQL is copied.

There can be several backend instances on the same database; a PostgreSQL advisory lock is used so that
only one syncs at a time. If Qdrant is down the task waits quietly and the API is not affected.
"""

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import psycopg

from .. import db
from ..config import settings
from . import sparse
from .base import VectorStoreError
from .qdrant import QdrantStore

log = logging.getLogger(__name__)

CHANNEL = "chunks_changed"
ADVISORY_LOCK_KEY = 7310010
POLL_SECONDS = 60
RETRY_SECONDS = 15
# Short wait to collect the back-to-back notifications of a document upload into a single sync.
DEBOUNCE_SECONDS = 0.3
READ_BATCH = 200

_ROWS_SQL = """
SELECT c.id, c.document_id, c.embedding::text AS embedding, length(c.tsv) AS length,
       (SELECT json_agg(json_build_array(t.lexeme, cardinality(t.positions))) FROM unnest(c.tsv) AS t) AS terms
FROM chunks c
WHERE c.id = ANY(%s)
"""


@dataclass
class SyncState:
    state: str = "idle"  # idle | syncing | ok | error | unavailable
    last_sync_at: str | None = None
    last_duration_ms: float | None = None
    last_upserted: int = 0
    last_deleted: int = 0
    total_upserted: int = 0
    total_deleted: int = 0
    runs: int = 0
    error: str | None = None
    listening: bool = False


state = SyncState()
_lock = asyncio.Lock()


def plan(pg_ids: set[int], store_ids: set[int], dirty_ids: set[int]) -> tuple[list[int], list[int]]:
    """Id comparison: (to upsert, to delete), both sorted."""
    upsert = (pg_ids - store_ids) | (dirty_ids & pg_ids)
    delete = store_ids - pg_ids
    return sorted(upsert), sorted(delete)


def row_to_point(row: dict) -> dict:
    """Converts a `_ROWS_SQL` row into a Qdrant point."""
    from .qdrant import build_point

    terms = [(lexeme, tf) for lexeme, tf in (row["terms"] or [])]
    vector = sparse.document_vector(terms, row["length"])
    return build_point(row["id"], row["document_id"], json.loads(row["embedding"]), vector)


async def reconcile(store: QdrantStore | None = None, *, rebuild: bool = False) -> dict:
    """Syncs Qdrant with PostgreSQL; with `rebuild` it drops the collection and builds it from scratch.

    Returns `{"skipped": True}` if another instance is syncing right now. If Qdrant cannot be reached
    it raises `VectorStoreError` (the status is also written into `state`).
    """
    store = store or QdrantStore()
    async with _lock:
        started = time.perf_counter()
        async with db.pool.connection() as conn:
            await conn.set_autocommit(True)
            try:
                cur = await conn.execute("SELECT pg_try_advisory_lock(%s) AS ok", (ADVISORY_LOCK_KEY,))
                if not (await cur.fetchone())["ok"]:
                    return {"skipped": True, "reason": "another instance is syncing"}
                try:
                    state.state = "syncing"
                    result = await _reconcile_locked(conn, store, rebuild)
                finally:
                    await conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
            except VectorStoreError as exc:
                state.state, state.error = "unavailable", str(exc)
                raise
            except Exception as exc:
                state.state, state.error = "error", f"{type(exc).__name__}: {exc}"
                raise
            finally:
                await conn.set_autocommit(False)
        duration = round((time.perf_counter() - started) * 1000, 1)
        state.state, state.error = "ok", None
        state.last_sync_at = datetime.now(UTC).isoformat(timespec="seconds")
        state.last_duration_ms = duration
        state.last_upserted, state.last_deleted = result["upserted"], result["deleted"]
        state.total_upserted += result["upserted"]
        state.total_deleted += result["deleted"]
        state.runs += 1
        if result["upserted"] or result["deleted"] or rebuild:
            log.info(
                "Qdrant synced: %d written, %d deleted (%.0f ms)", result["upserted"], result["deleted"], duration
            )
        return {**result, "duration_ms": duration}


async def _reconcile_locked(conn, store: QdrantStore, rebuild: bool) -> dict:
    if rebuild and await store.collection_info() is not None:
        await store.drop_collection()
    created = await store.ensure_collection()

    pg_ids = {row["id"] for row in await (await conn.execute("SELECT id FROM chunks")).fetchall()}
    dirty = {row["chunk_id"] for row in await (await conn.execute("SELECT chunk_id FROM vector_sync_dirty")).fetchall()}
    store_ids = set() if created else await store.list_ids()
    upsert_ids, delete_ids = plan(pg_ids, store_ids, dirty)

    upserted = 0
    for start in range(0, len(upsert_ids), READ_BATCH):
        batch = upsert_ids[start : start + READ_BATCH]
        rows = await (await conn.execute(_ROWS_SQL, (batch,))).fetchall()
        await store.upsert([row_to_point(row) for row in rows])
        upserted += len(rows)
    await store.delete(delete_ids)
    if dirty:
        await conn.execute("DELETE FROM vector_sync_dirty WHERE chunk_id = ANY(%s)", (sorted(dirty),))
    return {
        "upserted": upserted,
        "deleted": len(delete_ids),
        "postgres_count": len(pg_ids),
        "rebuilt": rebuild,
        "collection_created": created,
    }


async def pending() -> dict:
    """Number of changes waiting to be synced (the id difference between PostgreSQL and Qdrant)."""
    store = QdrantStore()
    pg_ids = {row["id"] for row in await db.fetch_all("SELECT id FROM chunks")}
    dirty = {row["chunk_id"] for row in await db.fetch_all("SELECT chunk_id FROM vector_sync_dirty")}
    store_ids = await store.list_ids() if await store.collection_info() is not None else set()
    upsert_ids, delete_ids = plan(pg_ids, store_ids, dirty)
    return {"missing": len(upsert_ids), "stale": len(delete_ids), "postgres_count": len(pg_ids)}


def snapshot() -> dict:
    return asdict(state)


async def _safe_reconcile() -> bool:
    try:
        await reconcile()
        return True
    except VectorStoreError as exc:
        # Qdrant is optional; do not log on every attempt while it is down.
        log.debug("Could not sync Qdrant: %s", exc)
    except Exception:  # noqa: BLE001 - the background task must not die on any error
        log.exception("Qdrant sync failed")
    return False


async def run() -> None:
    """Background task: syncs at startup, then listens for `chunks_changed` notifications."""
    announced = False
    while True:
        try:
            ok = await _safe_reconcile()
            if not ok and not announced:
                log.info(
                    "Cannot reach Qdrant (%s); search continues with pgvector, sync will be retried in the background.",
                    settings.qdrant_url,
                )
                announced = True
            if ok:
                announced = False
            async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
                await conn.execute(f"LISTEN {CHANNEL}")
                state.listening = True
                while True:
                    # Try right away on a notification; otherwise at the POLL interval when ok, RETRY on error.
                    timeout = POLL_SECONDS if ok else RETRY_SECONDS
                    got = [n async for n in conn.notifies(timeout=timeout, stop_after=1)]
                    if got:
                        await asyncio.sleep(DEBOUNCE_SECONDS)
                        async for _ in conn.notifies(timeout=0, stop_after=1000):
                            pass
                    ok = await _safe_reconcile()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - reconnect if the database connection dropped
            log.warning("The sync listener disconnected; it will reconnect", exc_info=True)
        finally:
            state.listening = False
        await asyncio.sleep(RETRY_SECONDS)
