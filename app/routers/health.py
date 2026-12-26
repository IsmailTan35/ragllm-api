"""Durum: modeller hazır mı, yüklenemeyen router var mı?"""

from fastapi import APIRouter, Request

from ..config import settings
from ..llm import ollama

router = APIRouter(prefix="/api", tags=["durum"])


@router.get("/health")
async def health(request: Request):
    models = await ollama.model_status()
    return {
        "status": "ok",
        "embed_model": settings.embed_model,
        "llm_model": settings.llm_model,
        **models,
        # {modül adı: hata}; boş değilse o modülün uç noktaları yüklenmemiştir (bkz. app/main.py).
        "router_errors": getattr(request.app.state, "router_errors", {}),
    }
