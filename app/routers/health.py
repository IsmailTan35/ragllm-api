"""Health: are the models ready, is there a router that failed to load?"""

from fastapi import APIRouter, Request

from ..config import settings
from ..llm import ollama

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
async def health(request: Request):
    models = await ollama.model_status()
    return {
        "status": "ok",
        "embed_model": settings.embed_model,
        "llm_model": settings.llm_model,
        **models,
        # {module name: error}; if not empty, that module's endpoints were not loaded (see app/main.py).
        "router_errors": getattr(request.app.state, "router_errors", {}),
    }
