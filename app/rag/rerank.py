"""Reranker aşaması: ilk adayları bir cross-encoder ile yeniden sıralar.

Model ayrı bir serviste çalışır (compose'da `reranker`: Hugging Face text-embeddings-inference,
`BAAI/bge-reranker-v2-m3`). Embedding araması soru ve parçayı ayrı ayrı vektöre çevirip karşılaştırır;
cross-encoder ikisini birlikte okur, bu yüzden daha isabetli ama parça başına bir model çalıştırması
kadar pahalıdır. O yüzden yalnızca aramanın getirdiği ilk `rerank_candidates` parçaya uygulanır.

Servis kapalıysa ya da hata verirse arama reranker'sız devam eder; durum ize `extra["rerank"]` olarak yazılır.
"""

import logging
import time
from typing import TYPE_CHECKING

import httpx

from ..config import settings

if TYPE_CHECKING:
    from .pipeline import RagContext

log = logging.getLogger(__name__)

# Yeniden sıralanacak aday sayısı (RagOptions.rerank_candidates varsayılanı).
CANDIDATES = 20
# text-embeddings-inference tek istekte en fazla 32 metin kabul eder (--max-client-batch-size).
BATCH = 32
# Servise ulaşılamadığında her istekte bağlantı beklememek için bu kadar saniye yeniden denenmez.
RETRY_AFTER_SECONDS = 10

client = httpx.AsyncClient(base_url=settings.reranker_url, timeout=httpx.Timeout(60, connect=1.5))

_down_until = 0.0


class RerankerError(RuntimeError):
    pass


async def score(query: str, texts: list[str]) -> list[float]:
    """Her metin için soruyla ilgililik puanı (0–1, sigmoid), girdi sırasıyla."""
    global _down_until
    if time.monotonic() < _down_until:
        raise RerankerError("Reranker servisine ulaşılamıyor (yakın zamanda denendi)")
    scores: list[float] = [0.0] * len(texts)
    for start in range(0, len(texts), BATCH):
        batch = texts[start : start + BATCH]
        try:
            r = await client.post("/rerank", json={"query": query, "texts": batch, "truncate": True})
        except httpx.HTTPError as exc:
            if isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                _down_until = time.monotonic() + RETRY_AFTER_SECONDS
            raise RerankerError(
                f"Reranker servisine ulaşılamıyor ({settings.reranker_url}): {str(exc) or type(exc).__name__}"
            ) from exc
        if r.status_code != 200:
            raise RerankerError(f"Reranker {r.status_code}: {r.text[:300]}")
        items = r.json()
        if len(items) != len(batch):
            raise RerankerError("Reranker puan sayısı gönderilen metin sayısıyla eşleşmiyor")
        for item in items:
            scores[start + item["index"]] = float(item["score"])
    return scores


def apply_scores(hits: list[dict], scores: list[float], top_k: int) -> list[dict]:
    """Parçaları reranker puanına göre sıralar, `rerank_score` ve `rerank_rank` ekler, ilk `top_k`'yı bırakır.

    Eşit puanda aramanın sırası korunur.
    """
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    out = []
    for rank, i in enumerate(order[:top_k], start=1):
        out.append({**hits[i], "rerank_score": round(scores[i], 6), "rerank_rank": rank})
    return out


async def status() -> dict:
    """Reranker servisi ayakta mı, hangi modeli çalıştırıyor? Hata fırlatmaz."""
    try:
        r = await client.get("/info", timeout=httpx.Timeout(3, connect=1.5))
        r.raise_for_status()
        info = r.json()
    except (httpx.HTTPError, ValueError) as exc:
        return {"available": False, "url": settings.reranker_url, "error": str(exc) or type(exc).__name__}
    return {
        "available": True,
        "url": settings.reranker_url,
        "model": info.get("model_id"),
        "dtype": info.get("model_dtype"),
        "max_input_length": info.get("max_input_length"),
        "max_batch": info.get("max_client_batch_size"),
    }


async def rerank(ctx: "RagContext") -> None:
    """Aşama: `options.rerank` açıksa `ctx.hits`'i yeniden sıralar ve `top_k`'ya indirir."""
    for hit in ctx.hits:
        hit.setdefault("rerank_score", None)
        hit.setdefault("rerank_rank", None)
    if not ctx.options.rerank:
        return
    top_k = ctx.options.top_k
    report: dict = {"applied": False, "candidates": len(ctx.hits)}
    ctx.trace.extra["rerank"] = report
    if not ctx.hits:
        return
    with ctx.trace.span("rerank"):
        try:
            scores = await score(ctx.query, [hit["content"] for hit in ctx.hits])
        except RerankerError as exc:
            # Reranker isteğe bağlıdır: aramanın kendi sırasıyla devam et.
            log.warning("Reranker atlandı: %s", exc)
            report["error"] = str(exc)
            ctx.hits = ctx.hits[:top_k]
            return
    before = [hit["id"] for hit in ctx.hits[:top_k]]
    ctx.hits = apply_scores(ctx.hits, scores, top_k)
    report["applied"] = True
    # Reranker'ın ilk top_k içinde değiştirdiği sıra sayısı (etkisini izde görmek için).
    report["changed"] = sum(1 for old, hit in zip(before, ctx.hits, strict=False) if old != hit["id"])
