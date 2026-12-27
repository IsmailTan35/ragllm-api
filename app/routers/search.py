"""Search (without an LLM answer): for the search page, debugging and evaluation.

Also the search configuration (`GET /api/search/config`), the status of the vector stores and Qdrant
sync (`/api/vector-stores`). Details: docs/api/retrieval.md.
"""

import asyncio
import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import vectorstores
from ..config import settings
from ..llm import ollama
from ..rag import expansion, pipeline, rerank, retrieval
from ..rag.expansion import ExpansionMode
from ..rag.retrieval import KeywordRanker, SearchMode
from ..vectorstores import StoreName, VectorStoreError, sync
from ..vectorstores import qdrant as qdrant_store

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["search"])

_sync_task: asyncio.Task | None = None


async def startup() -> None:
    """Starts the Qdrant sync task. If Qdrant is down the task waits in the background; the API is not affected."""
    global _sync_task
    _sync_task = asyncio.create_task(sync.run(), name="qdrant-sync")


async def shutdown() -> None:
    if _sync_task is not None:
        _sync_task.cancel()
        try:
            await _sync_task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - a task error at shutdown does not matter
            pass
    await qdrant_store.client.aclose()
    await rerank.client.aclose()


class SearchRequest(BaseModel):
    """The fields other than `query` are the same as `RagOptions`; those not given fall back to the defaults."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    mode: SearchMode = "hybrid"
    candidates: int = Field(default=retrieval.CANDIDATES, ge=1, le=500)
    document_ids: list[UUID] | None = None
    vector_weight: float | None = Field(default=None, ge=0, le=10)
    keyword_weight: float | None = Field(default=None, ge=0, le=10)
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    keyword_ranker: KeywordRanker | None = None
    code_boost: bool | None = None
    rerank: bool | None = None
    rerank_candidates: int | None = Field(default=None, ge=1, le=200)
    query_expansion: ExpansionMode | None = None
    expansion_queries: int | None = Field(default=None, ge=1, le=6)
    vector_store: StoreName | None = None
    native_hybrid: bool | None = None
    ef_search: int | None = Field(default=None, ge=1, le=10000)
    # The LLM used for query expansion; LLM_MODEL if not given.
    model: str | None = Field(default=None, min_length=1, max_length=200)

    def options(self) -> pipeline.RagOptions:
        return pipeline.RagOptions(**self.model_dump(exclude={"query"}, exclude_none=True))


async def _run(body: SearchRequest) -> pipeline.RagContext:
    try:
        return await pipeline.search(body.query, body.options())
    except ollama.OllamaError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/search")
async def search(body: SearchRequest):
    """The best chunks (list only). For stage durations and the generated queries use `/api/search/detail`."""
    return (await _run(body)).hits


@router.post("/search/detail")
async def search_detail(body: SearchRequest):
    """The same search with trace info: resolved options, queries, stage durations, reranker and store status."""
    ctx = await _run(body)
    return {
        "query": ctx.query,
        "queries": [{"kind": q.kind, "text": q.text, "vector": q.vector, "keyword": q.keyword} for q in ctx.queries],
        "options": ctx.trace.options,
        "timings": ctx.trace.timings,
        "extra": ctx.trace.extra,
        "hits": ctx.hits,
    }


@router.get("/search/config")
async def search_config():
    """For the UI's settings screen: selectable values, defaults and the status of the optional services."""
    defaults = pipeline.RagOptions().resolved().model_dump(mode="json")
    fields = pipeline.RagOptions.model_fields
    reranker_status, qdrant_status = await asyncio.gather(rerank.status(), vectorstores.get("qdrant").status())

    def limits(name: str) -> dict:
        out = {}
        for meta in fields[name].metadata:
            for key in ("ge", "le"):
                if getattr(meta, key, None) is not None:
                    out["min" if key == "ge" else "max"] = getattr(meta, key)
        return out

    return {
        "defaults": defaults,
        "modes": list(retrieval.MODES),
        "keyword_rankers": list(retrieval.KEYWORD_RANKERS),
        "query_expansions": list(expansion.MODES),
        "vector_stores": [
            {
                "name": name,
                "default": name == defaults["vector_store"],
                "available": True if name == vectorstores.FALLBACK else qdrant_status["available"],
                "supports_native_hybrid": vectorstores.get(name).supports_native_hybrid,
            }
            for name in vectorstores.NAMES
        ],
        "reranker": {**reranker_status, "enabled_by_default": settings.rerank},
        "limits": {
            name: limits(name)
            for name in (
                "top_k", "candidates", "vector_weight", "keyword_weight", "rrf_k",
                "rerank_candidates", "expansion_queries", "ef_search",
            )
        },
        "embed_model": settings.embed_model,
        "embed_dim": settings.embed_dim,
    }


@router.get("/vector-stores")
async def vector_stores():
    """Each store's record count, index parameters and sync status."""
    pg, qd = await asyncio.gather(vectorstores.get("pgvector").status(), vectorstores.get("qdrant").status())
    qd["sync"] = sync.snapshot()
    if qd["available"]:
        try:
            qd["sync"]["pending"] = await sync.pending()
            qd["sync"]["in_sync"] = not (qd["sync"]["pending"]["missing"] or qd["sync"]["pending"]["stale"])
        except VectorStoreError as exc:
            qd["sync"]["error"] = str(exc)
    return {"default": pipeline.RagOptions().resolved().vector_store, "stores": [pg, qd]}


async def _reconcile(rebuild: bool) -> dict:
    try:
        return await sync.reconcile(rebuild=rebuild)
    except VectorStoreError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/vector-stores/qdrant/sync")
async def qdrant_sync():
    """Syncs Qdrant now (writes what is missing, deletes what is extra). Normally not needed; it happens on its own."""
    return await _reconcile(rebuild=False)


@router.post("/vector-stores/qdrant/rebuild")
async def qdrant_rebuild():
    """Drops the Qdrant collection and rebuilds it from all the chunks in PostgreSQL."""
    return await _reconcile(rebuild=True)
