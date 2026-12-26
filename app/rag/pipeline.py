"""RAG hattı: sorgu yeniden yazma → embedding → arama → LLM.

Giriş noktaları:
- `answer(ctx)`: sohbet uç noktasının kullandığı tek giriş; `sources`, `token`, `error` olaylarını üretir.
- `search(query, options)`: LLM olmadan yalnızca arama aşamaları (`POST /api/search` ve `scripts/eval.py`).

Araya aşama eklemek (ör. sorgu genişletme, reranker):
1. `async def stage(ctx: RagContext) -> None` imzalı bir fonksiyon yazın (tercihen `app/rag/` altında
   kendi dosyasında). `ctx` üzerindeki alanları okuyup değiştirir: `query`, `embedding`, `hits`...
2. Aşama kendi seçeneğine bakıp kapalıysa hiçbir şey yapmadan döner (`if not ctx.options.rerank: return`).
3. Süreyi `with ctx.trace.span("rerank"):` ile ölçün; ek veriyi `ctx.trace.extra["rerank"]` içine yazın.
4. Fonksiyonu `RETRIEVAL_STAGES` listesinde doğru sıraya ekleyin. Liste hem sohbette hem `/api/search`
   ve `eval` betiğinde çalıştığı için yeni aşama `--mode` gibi doğrudan ölçülebilir.
Yeni bir seçenek gerekiyorsa `RagOptions`'a varsayılanı eski davranışı koruyan bir alan ekleyin; alan
kendiliğinden `POST /api/chat` gövdesindeki `options` içinde kabul edilir ve ize yazılır.
"""

import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from ..config import settings
from ..llm import ollama
from . import prompts, retrieval
from .retrieval import SearchMode
from .tracing import Trace

log = logging.getLogger(__name__)

SNIPPET_CHARS = 400


class RagOptions(BaseModel):
    """Bir isteğin arama ve üretim seçenekleri. Verilmeyen alanlar `.env` ayarlarına düşer."""

    model_config = ConfigDict(extra="forbid")

    mode: SearchMode = "hybrid"
    # Modele verilen parça sayısı; None ise TOP_K ayarı.
    top_k: int | None = Field(default=None, ge=1, le=50)
    # Vektör ve anahtar kelime aramalarının her birinden alınan aday sayısı.
    candidates: int = Field(default=retrieval.CANDIDATES, ge=1, le=500)
    temperature: float = Field(default=0.2, ge=0, le=2)
    # Cevap modeli; None ise LLM_MODEL ayarı.
    model: str | None = Field(default=None, min_length=1, max_length=200)
    # Verilirse arama yalnızca bu belgelerde yapılır.
    document_ids: list[UUID] | None = None
    # Aşağıdaki ikisi şimdilik yalnızca alan olarak var (ize yazılır); davranışı sonraki dalga ekleyecek.
    rerank: bool = False
    query_expansion: str = Field(default="none", max_length=50)

    def resolved(self) -> "RagOptions":
        """None bırakılan alanları ayarlardan doldurur."""
        return self.model_copy(
            update={
                "top_k": self.top_k or settings.top_k,
                "model": self.model or settings.llm_model,
            }
        )


@dataclass
class RagContext:
    """Aşamalar arasında taşınan durum. Her aşama okuduğu ve yazdığı alanları burada tutar."""

    question: str
    options: RagOptions
    trace: Trace
    history: list[dict] = field(default_factory=list)
    # Aramada kullanılan sorgu (takip sorularında yeniden yazılmış hali).
    query: str = ""
    embedding: list[float] | None = None
    # Arama sonuçları, modele verilecek sırayla.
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


# ---------------------------------------------------------------- aşamalar


async def rewrite_query(ctx: RagContext) -> None:
    """Takip sorularını ("peki ya o?") aramada işe yarayacak bağımsız bir sorguya çevirir."""
    ctx.query = ctx.question
    if ctx.history:
        with ctx.trace.span("rewrite"):
            try:
                rewritten = await ollama.chat(
                    prompts.build_rewrite_messages(ctx.history, ctx.question), model=ctx.options.model
                )
                ctx.query = prompts.clean_rewritten(rewritten, ctx.question)
            except ollama.OllamaError:
                log.warning("Sorgu yeniden yazılamadı, özgün soru kullanılıyor", exc_info=True)
    ctx.trace.rewritten_query = ctx.query


async def embed_query(ctx: RagContext) -> None:
    if not retrieval.uses_embedding(ctx.options.mode):
        return
    with ctx.trace.span("embed"):
        [ctx.embedding] = await ollama.embed([ctx.query])


async def retrieve(ctx: RagContext) -> None:
    with ctx.trace.span("search"):
        ctx.hits = await retrieval.search(
            ctx.query,
            ctx.embedding,
            top_k=ctx.options.top_k,
            mode=ctx.options.mode,
            candidates=ctx.options.candidates,
            document_ids=ctx.options.document_ids,
        )


# LLM'den önce sırayla çalışan aşamalar. Yeni aşamalar buraya eklenir (bkz. modül açıklaması).
RETRIEVAL_STAGES: list[Stage] = [rewrite_query, embed_query, retrieve]


async def run_retrieval(ctx: RagContext) -> None:
    try:
        for stage in RETRIEVAL_STAGES:
            await stage(ctx)
    finally:
        ctx.trace.set_hits(ctx.hits)


async def generate(ctx: RagContext) -> AsyncIterator[str]:
    """Cevabı parça parça üretir. `first_token_ms` ve `llm_ms`, LLM isteğinin başından ölçülür."""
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


# ---------------------------------------------------------------- giriş noktaları


def build_sources(hits: list[dict]) -> list[dict]:
    """Arayüze giden kaynak listesi; `n`, cevaptaki [n] atıflarının numarasıdır."""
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
    """Yalnızca arama aşamalarını çalıştırır (geçmiş olmadığı için sorgu yeniden yazılmaz)."""
    ctx = new_context(query, options=options)
    await run_retrieval(ctx)
    ctx.trace.finish()
    return ctx


async def answer(ctx: RagContext) -> AsyncIterator[dict]:
    """Soruyu cevaplar ve akış olaylarını üretir: `sources`, ardından `token`'lar; hata olursa `error`.

    Hata fırlatmaz: hata `error` olayı olarak iletilir ve `ctx.trace.error` içine yazılır. Bittiğinde
    `ctx.answer`, `ctx.hits` ve `ctx.trace` doludur; cevabı ve izi kaydetmek çağıranın işidir.
    """
    try:
        await run_retrieval(ctx)
        yield {"type": "sources", "sources": build_sources(ctx.hits), "query": ctx.query}
        async for token in generate(ctx):
            yield {"type": "token", "text": token}
    except Exception as exc:  # noqa: BLE001 - hata akışın içinde kullanıcıya iletilir
        log.exception("Cevap üretilemedi")
        ctx.trace.fail(exc)
        yield {"type": "error", "message": str(exc)}
    finally:
        ctx.trace.finish()
