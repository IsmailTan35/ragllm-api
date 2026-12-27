"""RAG pipeline: query rewriting → query expansion → embedding → search → reranker → LLM.

Entry points:
- `answer(ctx)`: the single entry used by the chat endpoint; emits the `sources`, `token`, `error` events.
- `search(query, options)`: only the search stages, without the LLM (`POST /api/search` and `scripts/eval.py`).

Adding a stage in between (e.g. query expansion, reranker):
1. Write a function with the signature `async def stage(ctx: RagContext) -> None` (preferably in its own
   file under `app/rag/`). It reads and modifies the fields on `ctx`: `query`, `embedding`, `hits`...
2. The stage checks its own option and returns without doing anything when it is off
   (`if not ctx.options.rerank: return`).
3. Measure the duration with `with ctx.trace.span("rerank"):`; write extra data into `ctx.trace.extra["rerank"]`.
4. Add the function to the `RETRIEVAL_STAGES` list at the right position. Because the list runs in chat as
   well as in `/api/search` and the `eval` script, the new stage can be measured directly, like `--mode`.
If a new option is needed, add a field to `RagOptions` whose default keeps the old behaviour; the field is
automatically accepted in `options` in the `POST /api/chat` body and written to the trace.
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from .. import vectorstores
from ..config import settings
from ..llm import ollama
from ..vectorstores import StoreName
from . import expansion, prompts, retrieval
from . import rerank as reranker
from .expansion import ExpansionMode, expand_query
from .rerank import rerank
from .retrieval import KeywordRanker, SearchMode, SearchQuery
from .tracing import Trace

log = logging.getLogger(__name__)

SNIPPET_CHARS = 400


class RagOptions(BaseModel):
    """Search and generation options of a request. Fields that are not given fall back to the `.env` settings."""

    model_config = ConfigDict(extra="forbid")

    mode: SearchMode = "hybrid"
    # Number of chunks given to the model; if None, the TOP_K setting.
    top_k: int | None = Field(default=None, ge=1, le=50)
    # Number of candidates taken from each of the vector and keyword searches.
    candidates: int = Field(default=retrieval.CANDIDATES, ge=1, le=500)
    temperature: float = Field(default=0.2, ge=0, le=2)
    # Answer model; if None, the LLM_MODEL setting.
    model: str | None = Field(default=None, min_length=1, max_length=200)
    # If given, the search runs only in these documents.
    document_ids: list[UUID] | None = None
    # Hybrid fusion (weighted RRF): chunk score = Σ weight / (rrf_k + rank in the list).
    vector_weight: float = Field(default=retrieval.VECTOR_WEIGHT, ge=0, le=10)
    keyword_weight: float = Field(default=retrieval.KEYWORD_WEIGHT, ge=0, le=10)
    rrf_k: int = Field(default=retrieval.RRF_K, ge=1, le=1000)
    # Ranking of the keyword candidates: ts_rank_cd (PostgreSQL) or bm25 (a rare term is worth more).
    keyword_ranker: KeywordRanker = retrieval.KEYWORD_RANKER
    # For short, code-like queries ("RMA-4471") favour the keyword list (see retrieval.is_code_query).
    code_boost: bool = True
    # Reranking with a cross-encoder; if None, the RERANK setting. Skipped if the service is down (traced).
    rerank: bool | None = None
    # Number of candidates given to the reranker (first N search results); if smaller than top_k, top_k is used.
    rerank_candidates: int = Field(default=reranker.CANDIDATES, ge=1, le=200)
    # Query expansion: none, multi_query (LLM rewrites the question), hyde (LLM writes a hypothetical answer).
    query_expansion: ExpansionMode = "none"
    # Number of extra queries produced in multi_query.
    expansion_queries: int = Field(default=expansion.QUERIES, ge=1, le=6)
    # Vector store: pgvector or qdrant; if None, the VECTOR_STORE setting. Falls back to pgvector if it is down.
    vector_store: StoreName | None = None
    # With mode=hybrid, let the store do the fusion itself (Qdrant: dense + sparse BM25 vector, RRF on the server).
    native_hybrid: bool = False
    # HNSW search width (pgvector hnsw.ef_search, Qdrant hnsw_ef); if None, the store's default.
    ef_search: int | None = Field(default=None, ge=1, le=10000)

    def resolved(self) -> "RagOptions":
        """Fills the fields left as None from the settings."""
        store = self.vector_store or settings.vector_store
        return self.model_copy(
            update={
                "top_k": self.top_k or settings.top_k,
                "model": self.model or settings.llm_model,
                "rerank": settings.rerank if self.rerank is None else self.rerank,
                "vector_store": store if store in vectorstores.NAMES else vectorstores.FALLBACK,
            }
        )


@dataclass
class RagContext:
    """State carried between the stages. Each stage keeps the fields it reads and writes here."""

    question: str
    options: RagOptions
    trace: Trace
    history: list[dict] = field(default_factory=list)
    # Query used in the search (the rewritten form for follow-up questions).
    query: str = ""
    # All queries used in the search: the first is `query`, the rest are produced by query expansion.
    queries: list[SearchQuery] = field(default_factory=list)
    # Embedding of the first query (backward compatibility; all vectors are in `queries`).
    embedding: list[float] | None = None
    # Search results, in the order they are given to the model.
    hits: list[dict] = field(default_factory=list)
    answer: str = ""


Stage = Callable[[RagContext], Awaitable[None]]


def new_context(
    question: str,
    history: list[dict] | None = None,
    options: RagOptions | None = None,
    conversation_id: UUID | None = None,
) -> RagContext:
    resolved = (options or RagOptions()).resolved()
    trace = Trace(
        question=question,
        conversation_id=conversation_id,
        model=resolved.model,
        options=resolved.model_dump(mode="json"),
    )
    return RagContext(question=question, options=resolved, trace=trace, history=history or [], query=question)


# ---------------------------------------------------------------- stages


async def rewrite_query(ctx: RagContext) -> None:
    """Turns follow-up questions ("peki ya o?") into a standalone query that works for search."""
    ctx.query = ctx.question
    if ctx.history:
        with ctx.trace.span("rewrite"):
            try:
                rewritten = await ollama.chat(
                    prompts.build_rewrite_messages(ctx.history, ctx.question), model=ctx.options.model
                )
                ctx.query = prompts.clean_rewritten(rewritten, ctx.question)
            except ollama.OllamaError:
                log.warning("Query rewrite failed, using the original question", exc_info=True)
    ctx.trace.rewritten_query = ctx.query


async def embed_query(ctx: RagContext) -> None:
    """Embeds all queries that go into the vector search in a single call."""
    if not ctx.queries:
        ctx.queries = [SearchQuery(ctx.query)]
    if not retrieval.uses_embedding(ctx.options.mode):
        return
    targets = [q for q in ctx.queries if q.vector]
    with ctx.trace.span("embed"):
        vectors = await ollama.embed([q.text for q in targets])
    for query, vector in zip(targets, vectors, strict=True):
        query.embedding = vector
    ctx.embedding = ctx.queries[0].embedding


def retrieval_limit(options: RagOptions) -> int:
    """Number of chunks requested from the search: the reranker's candidate count if it is on, otherwise top_k."""
    return max(options.top_k, options.rerank_candidates) if options.rerank else options.top_k


async def retrieve(ctx: RagContext) -> None:
    options = ctx.options
    info: dict = {}
    with ctx.trace.span("search"):
        ctx.hits = await retrieval.search(
            ctx.queries or [SearchQuery(ctx.query, embedding=ctx.embedding)],
            top_k=retrieval_limit(options),
            mode=options.mode,
            candidates=options.candidates,
            document_ids=options.document_ids,
            vector_weight=options.vector_weight,
            keyword_weight=options.keyword_weight,
            rrf_k=options.rrf_k,
            keyword_ranker=options.keyword_ranker,
            code_boost=options.code_boost,
            vector_store=options.vector_store,
            native_hybrid=options.native_hybrid,
            ef_search=options.ef_search,
            info=info,
        )
    if info:
        ctx.trace.extra["vector_store"] = info


# Stages that run in order before the LLM. New stages are added here (see the module docstring).
RETRIEVAL_STAGES: list[Stage] = [rewrite_query, expand_query, embed_query, retrieve, rerank]


async def run_retrieval(ctx: RagContext) -> None:
    try:
        for stage in RETRIEVAL_STAGES:
            await stage(ctx)
    finally:
        ctx.trace.set_hits(ctx.hits)


async def generate(ctx: RagContext) -> AsyncIterator[str]:
    """Generates the answer token by token. `first_token_ms` and `llm_ms` are measured from the LLM request start."""
    messages = prompts.build_messages(ctx.history, ctx.question, ctx.hits)
    start = time.perf_counter()
    try:
        async for token in ollama.chat_stream(messages, ctx.options.temperature, ctx.options.model):
            if not ctx.answer:
                ctx.trace.mark("first_token", start)
            ctx.answer += token
            yield token
    finally:
        ctx.trace.mark("llm", start)


# ---------------------------------------------------------------- entry points


def build_sources(hits: list[dict]) -> list[dict]:
    """Source list sent to the UI; `n` is the number of the [n] citations in the answer."""
    return [
        {
            "n": n,
            "document_id": hit["document_id"],
            "filename": hit["filename"],
            "page": hit["page"],
            "snippet": hit["content"][:SNIPPET_CHARS],
            "score": round(hit["score"], 4),
            "chunk_id": hit.get("id"),
        }
        for n, hit in enumerate(hits, start=1)
    ]


async def search(query: str, options: RagOptions | None = None) -> RagContext:
    """Runs only the search stages (there is no history, so the query is not rewritten)."""
    ctx = new_context(query, options=options)
    await run_retrieval(ctx)
    ctx.trace.finish()
    return ctx


async def answer(ctx: RagContext) -> AsyncIterator[dict]:
    """Answers the question and emits the stream events: `sources`, then the `token`s; `error` on failure.

    Does not raise: the error is passed on as an `error` event and written into `ctx.trace.error`. When it
    finishes, `ctx.answer`, `ctx.hits` and `ctx.trace` are filled; saving the answer and trace is up to the caller.
    """
    try:
        await run_retrieval(ctx)
        yield {"type": "sources", "sources": build_sources(ctx.hits), "query": ctx.query}
        async for token in generate(ctx):
            yield {"type": "token", "text": token}
    except Exception as exc:  # noqa: BLE001 - the error is passed to the user inside the stream
        log.exception("Could not generate the answer")
        ctx.trace.fail(exc)
        yield {"type": "error", "message": str(exc)}
    finally:
        ctx.trace.finish()
