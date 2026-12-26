"""Model yönetimi: Ollama'daki modelleri listeleme, indirme (ilerleme akışıyla), silme ve varsayılan
sohbet modelini seçme.

Embedding modeli buradan değiştirilemez: vektör boyutu tablo şemasına yazılıdır ve farklı modellerin
vektörleri birbiriyle karşılaştırılamaz (bkz. README "Model değiştirme").
"""

import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import settings as env
from ..llm import ollama
from . import _settings_store as store
from ._chat_service import encode_event

router = APIRouter(prefix="/api/models", tags=["modeller"])

MODEL_NAME = r"^[A-Za-z0-9][A-Za-z0-9._/:\-]{0,199}$"

EMBEDDING_LOCKED = (
    "Embedding modeli bu uç noktadan değiştirilemez. Vektör boyutu (EMBED_DIM={dim}) tablo şemasına "
    "yazılıdır ve farklı modellerin vektörleri birbiriyle karşılaştırılamaz; model değişirse kayıtlı tüm "
    "parçaların yeniden embedding'i gerekir. Değiştirmek için .env içinde EMBED_MODEL ve EMBED_DIM "
    "değerlerini güncelleyin, veritabanını sıfırlayın ve belgeleri yeniden yükleyin (README: Model değiştirme)."
)


def _unavailable(exc: ollama.OllamaError) -> HTTPException:
    status = 404 if isinstance(exc, ollama.ModelNotFound) else 503
    return HTTPException(status, {"message": str(exc), "code": exc.code})


async def _defaults() -> dict:
    overrides = await store.load_overrides()
    chat_model = overrides["rag"].get("model") or env.llm_model
    return {
        "chat_model": chat_model,
        # settings: /api/settings ya da PUT /api/models/default ile seçildi; env: LLM_MODEL ortam değişkeni.
        "chat_model_source": "settings" if overrides["rag"].get("model") else "env",
        "env_chat_model": env.llm_model,
        "embedding_model": env.embed_model,
        "embedding_dim": env.embed_dim,
        "embedding_locked": True,
        "embedding_locked_reason": EMBEDDING_LOCKED.format(dim=env.embed_dim),
    }


def _annotate(model: dict, defaults: dict) -> dict:
    return {
        **model,
        "is_default_chat": ollama.same_model(model["name"], defaults["chat_model"]),
        "is_embedding_model": ollama.same_model(model["name"], defaults["embedding_model"]),
        # Sohbet için istek bazında (`options.model`) ve varsayılan olarak seçilebilir mi?
        "selectable": model["kind"] == "chat",
    }


@router.get("")
async def list_models(kind: Literal["chat", "embedding"] | None = None):
    """İndirilmiş modeller: boyut, aile, bağlam penceresi, bellekte mi, yaklaşık VRAM; sohbet ve embedding ayrımı."""
    try:
        models = await ollama.list_models()
    except ollama.OllamaError as exc:
        raise _unavailable(exc) from exc
    defaults = await _defaults()
    annotated = [_annotate(m, defaults) for m in models]
    return {
        "models": [m for m in annotated if kind is None or m["kind"] == kind],
        "chat": [m["name"] for m in annotated if m["kind"] == "chat"],
        "embedding": [m["name"] for m in annotated if m["kind"] == "embedding"],
        "defaults": defaults,
        "gpu_vram_bytes": int(ollama.GPU_VRAM_GB * 1024**3),
        "loaded_vram_bytes": sum(m["vram_bytes"] or 0 for m in annotated if m["loaded"]),
        "generation_queue": ollama.limiter.snapshot(),
    }


@router.get("/default")
async def get_default():
    return await _defaults()


class DefaultRequest(BaseModel):
    chat_model: str | None = Field(default=None, pattern=MODEL_NAME)
    embedding_model: str | None = None
    # Ekran kartına sığmayacağı tahmin edilen modeli yine de varsayılan yap.
    force: bool = False


@router.put("/default")
async def set_default(body: DefaultRequest):
    """Varsayılan sohbet modelini seçer (çalışma zamanı ayarı `rag.model`). Embedding modeli değiştirilemez."""
    if body.embedding_model and not ollama.same_model(body.embedding_model, env.embed_model):
        raise HTTPException(
            409, {"message": EMBEDDING_LOCKED.format(dim=env.embed_dim), "code": "embedding_model_locked"}
        )
    if not body.chat_model:
        return await _defaults()
    try:
        model = await ollama.find_model(body.chat_model)
    except ollama.OllamaError as exc:
        raise _unavailable(exc) from exc
    if model is None:
        raise HTTPException(
            404,
            {
                "message": f'"{body.chat_model}" modeli indirilmemiş. Önce POST /api/models/pull ile indirin.',
                "code": "model_not_found",
            },
        )
    if model["kind"] != "chat":
        raise HTTPException(
            409, {"message": f'"{model["name"]}" bir embedding modelidir; cevap üretemez.', "code": "not_a_chat_model"}
        )
    if not model["fits_gpu"] and not body.force:
        gb = (model["vram_bytes"] or 0) / 1024**3
        raise HTTPException(
            409,
            {
                "message": f'"{model["name"]}" yaklaşık {gb:.1f} GB VRAM ister; {ollama.GPU_VRAM_GB:g} GB karta '
                "sığmayabilir ve CPU'ya taşarak çok yavaşlar. Yine de seçmek için force=true gönderin.",
                "code": "model_too_large",
            },
        )
    overrides = await store.load_overrides()
    await store.save_overrides("rag", {**overrides["rag"], "model": model["name"]})
    return await _defaults()


@router.delete("/default")
async def reset_default():
    """Varsayılan sohbet modelini LLM_MODEL ortam değişkenine döndürür."""
    overrides = await store.load_overrides()
    await store.save_overrides("rag", {k: v for k, v in overrides["rag"].items() if k != "model"})
    return await _defaults()


class PullRequest(BaseModel):
    name: str = Field(pattern=MODEL_NAME)


@router.post("/pull")
async def pull_model(body: PullRequest):
    """Modeli Ollama kütüphanesinden indirir; ilerlemeyi NDJSON olarak akıtır:
    `progress{status, digest, total, completed, percent}`..., sonda `done{model}` ya da `error{message, code}`.
    İstemci bağlantıyı keserse indirme durur; aynı istek kaldığı yerden sürdürür."""

    async def stream():
        last: tuple | None = None
        try:
            async for item in ollama.pull_stream(body.name):
                total, completed = item.get("total"), item.get("completed")
                percent = round(100 * completed / total, 1) if total and completed is not None else None
                # Ollama saniyede onlarca satır gönderir; yalnızca durum ya da tam yüzde değişince ilet.
                key = (item.get("status"), item.get("digest"), int(percent) if percent is not None else None)
                if key == last:
                    continue
                last = key
                yield encode_event(
                    {
                        "type": "progress",
                        "status": item.get("status"),
                        "digest": item.get("digest"),
                        "total": total,
                        "completed": completed,
                        "percent": percent,
                    }
                )
            model = await ollama.find_model(body.name)
            yield encode_event({"type": "done", "model": model["name"] if model else body.name, "info": model})
        except ollama.OllamaError as exc:
            yield encode_event({"type": "error", "message": str(exc), "code": exc.code})

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@router.delete("/{name:path}")
async def delete_model(name: str):
    """Modeli Ollama'dan siler. Embedding modeli ve varsayılan sohbet modeli silinemez."""
    if not re.match(MODEL_NAME, name):
        raise HTTPException(422, "Geçersiz model adı")
    defaults = await _defaults()
    if ollama.same_model(name, defaults["embedding_model"]):
        raise HTTPException(
            409,
            {
                "message": "Embedding modeli silinemez: kayıtlı tüm parçaların vektörleri bu modelle üretildi; "
                "silinirse arama ve belge yükleme çalışmaz.",
                "code": "embedding_model_locked",
            },
        )
    if ollama.same_model(name, defaults["chat_model"]) or ollama.same_model(name, defaults["env_chat_model"]):
        raise HTTPException(
            409,
            {
                "message": "Varsayılan sohbet modeli silinemez. Önce başka bir modeli varsayılan yapın "
                "(PUT /api/models/default); LLM_MODEL ortam değişkenindeki model de korunur.",
                "code": "default_model_in_use",
            },
        )
    try:
        model = await ollama.find_model(name)
        if model is None:
            raise HTTPException(404, {"message": f'"{name}" modeli indirilmemiş.', "code": "model_not_found"})
        await ollama.delete_model(model["name"])
    except ollama.OllamaError as exc:
        raise _unavailable(exc) from exc
    return {"deleted": model["name"], "freed_bytes": model["size_bytes"]}
