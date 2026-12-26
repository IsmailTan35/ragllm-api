"""Tracing: the stage durations, retrieved chunks and outcome of a chat request.

Usage (when writing a stage):

    with ctx.trace.span("rerank"):          # writes timings["rerank_ms"]
        ...
    ctx.trace.extra["rerank"] = {...}       # free-form extra data (must be JSON-serializable)

`timings` and `extra` are JSONB columns; adding a new key needs no migration. If a real column that must
be queried or listed is needed, add a new migration and update `save`/`_COLUMNS`.
"""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from .. import db

# Fields stored in a trace's chunk record (the chunk text is not stored; it is found by chunk_id).
HIT_FIELDS = (
    "document_id",
    "filename",
    "page",
    "vector_rank",
    "keyword_rank",
    "vector_score",
    "keyword_score",
    "score",
)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def summarize_hits(hits: list[dict]) -> list[dict]:
    """Reduces the search results to the form written to the trace; `n` is the source number given to the model.

    Extra numeric fields outside HIT_FIELDS (e.g. a `rerank_score` added later) are kept as well.
    """
    out = []
    for n, hit in enumerate(hits, start=1):
        item: dict[str, Any] = {"n": n, "chunk_id": hit.get("id")}
        for key in HIT_FIELDS:
            item[key] = hit.get(key)
        for key, value in hit.items():
            if key not in item and key != "id" and isinstance(value, (int, float)) and not isinstance(value, bool):
                item[key] = value
        out.append(item)
    return out


@dataclass
class Trace:
    question: str
    id: UUID = field(default_factory=uuid4)
    conversation_id: UUID | None = None
    message_id: int | None = None
    rewritten_query: str | None = None
    model: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    _started: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def span(self, name: str) -> Iterator[None]:
        """Writes the block's duration as `timings["<name>_ms"]` (even on error; repeated calls add up)."""
        start = time.perf_counter()
        try:
            yield
        finally:
            key = f"{name}_ms"
            self.timings[key] = round(self.timings.get(key, 0.0) + _ms(time.perf_counter() - start), 1)

    def mark(self, name: str, since: float) -> None:
        """Writes the time elapsed from `since` (perf_counter) until now as `timings["<name>_ms"]`."""
        self.timings[f"{name}_ms"] = _ms(time.perf_counter() - since)

    def finish(self) -> None:
        self.timings["total_ms"] = _ms(time.perf_counter() - self._started)

    def set_hits(self, hits: list[dict]) -> None:
        self.hits = summarize_hits(hits)

    def fail(self, exc: BaseException | str) -> None:
        self.error = str(exc)[:2000]


async def save(trace: Trace) -> UUID:
    await db.execute(
        "INSERT INTO traces (id, conversation_id, message_id, question, rewritten_query, model, "
        "options, timings, hits, extra, error) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s)",
        (
            trace.id,
            trace.conversation_id,
            trace.message_id,
            trace.question,
            trace.rewritten_query,
            trace.model,
            to_json(trace.options),
            to_json(trace.timings),
            to_json(trace.hits),
            to_json(trace.extra),
            trace.error,
        ),
    )
    return trace.id


_SUMMARY_COLUMNS = (
    "id, created_at, conversation_id, message_id, question, rewritten_query, model, "
    "options, timings, jsonb_array_length(hits) AS hit_count, error"
)
_COLUMNS = (
    "id, created_at, conversation_id, message_id, question, rewritten_query, model, "
    "options, timings, hits, extra, error"
)


async def list_traces(limit: int, offset: int, conversation_id: UUID | None = None) -> tuple[list[dict], int]:
    """One page of traces, newest first (without the chunk list), and the total count."""
    where, params = "", []
    if conversation_id is not None:
        where, params = " WHERE conversation_id = %s", [conversation_id]
    total = await db.fetch_one(f"SELECT count(*) AS n FROM traces{where}", params)
    items = await db.fetch_all(
        f"SELECT {_SUMMARY_COLUMNS} FROM traces{where} ORDER BY created_at DESC, id LIMIT %s OFFSET %s",
        [*params, limit, offset],
    )
    return items, total["n"]


async def get_trace(trace_id: UUID) -> dict | None:
    return await db.fetch_one(f"SELECT {_COLUMNS} FROM traces WHERE id = %s", (trace_id,))
