"""Model management: listing the models in Ollama, pulling (with a progress stream), deleting, and choosing
the default chat model.

The embedding model cannot be changed from here: the vector dimension is written into the table schema and
vectors from different models cannot be compared with each other (see the README section on changing models).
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

router = APIRouter(prefix="/api/models", tags=["models"])

MODEL_NAME = r"^[A-Za-z0-9][A-Za-z0-9._/:\-]{0,199}$"

EMBEDDING_LOCKED = (
    "The embedding model cannot be changed from this endpoint. The vector size (EMBED_DIM={dim}) is part of "
    "the table schema and vectors from different models cannot be compared; if the model changes, every "
    "stored chunk must be embedded again. To change it, update EMBED_MODEL and EMBED_DIM in .env, "
    "reset the database and upload the documents again (README: Changing models)."
)


def _unavailable(exc: ollama.OllamaError) -> HTTPException:
    status = 404 if isinstance(exc, ollama.ModelNotFound) else 503
    return HTTPException(status, {"message": str(exc), "code": exc.code})


async def _defaults() -> dict:
    overrides = await store.load_overrides()
    chat_model = overrides["rag"].get("model") or env.llm_model
    return {
        "chat_model": chat_model,
        # settings: chosen via /api/settings or PUT /api/models/default; env: the LLM_MODEL environment variable.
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
        # Can it be selected for chat per request (`options.model`) and as the default?
        "selectable": model["kind"] == "chat",
    }


@router.get("")
async def list_models(kind: Literal["chat", "embedding"] | None = None):
    """Pulled models: size, family, context window, loaded or not, approximate VRAM; split into chat and embedding."""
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
    # Make the model the default even though it is estimated not to fit on the GPU.
    force: bool = False


@router.put("/default")
async def set_default(body: DefaultRequest):
    """Chooses the default chat model (the runtime setting `rag.model`). The embedding model cannot be changed."""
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
                "message": f'Model "{body.chat_model}" is not downloaded. Pull it first with POST /api/models/pull.',
                "code": "model_not_found",
            },
        )
    if model["kind"] != "chat":
        raise HTTPException(
            409,
            {"message": f'"{model["name"]}" is an embedding model; it cannot answer.', "code": "not_a_chat_model"},
        )
    if not model["fits_gpu"] and not body.force:
        gb = (model["vram_bytes"] or 0) / 1024**3
        raise HTTPException(
            409,
            {
                "message": f'"{model["name"]}" needs about {gb:.1f} GB of VRAM; it may not fit a '
                f"{ollama.GPU_VRAM_GB:g} GB card and becomes very slow when it spills over to the CPU. "
                "Send force=true to select it anyway.",
                "code": "model_too_large",
            },
        )
    overrides = await store.load_overrides()
    await store.save_overrides("rag", {**overrides["rag"], "model": model["name"]})
    return await _defaults()


@router.delete("/default")
async def reset_default():
    """Resets the default chat model to the LLM_MODEL environment variable."""
    overrides = await store.load_overrides()
    await store.save_overrides("rag", {k: v for k, v in overrides["rag"].items() if k != "model"})
    return await _defaults()


class PullRequest(BaseModel):
    name: str = Field(pattern=MODEL_NAME)


@router.post("/pull")
async def pull_model(body: PullRequest):
    """Pulls the model from the Ollama library; streams the progress as NDJSON:
    `progress{status, digest, total, completed, percent}`..., and at the end `done{model}` or `error{message, code}`.
    If the client disconnects the pull stops; the same request resumes where it left off."""

    async def stream():
        last: tuple | None = None
        try:
            async for item in ollama.pull_stream(body.name):
                total, completed = item.get("total"), item.get("completed")
                percent = round(100 * completed / total, 1) if total and completed is not None else None
                # Ollama sends dozens of lines per second; forward only when the status or the whole percent changes.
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
    """Deletes the model from Ollama. The embedding model and the default chat model cannot be deleted."""
    if not re.match(MODEL_NAME, name):
        raise HTTPException(422, "Invalid model name")
    defaults = await _defaults()
    if ollama.same_model(name, defaults["embedding_model"]):
        raise HTTPException(
            409,
            {
                "message": "The embedding model cannot be deleted: every stored chunk's vector was made with it; "
                "without it, search and document upload stop working.",
                "code": "embedding_model_locked",
            },
        )
    if ollama.same_model(name, defaults["chat_model"]) or ollama.same_model(name, defaults["env_chat_model"]):
        raise HTTPException(
            409,
            {
                "message": "The default chat model cannot be deleted. Make another model the default first "
                "(PUT /api/models/default); the model in the LLM_MODEL environment variable is protected too.",
                "code": "default_model_in_use",
            },
        )
    try:
        model = await ollama.find_model(name)
        if model is None:
            raise HTTPException(404, {"message": f'Model "{name}" is not downloaded.', "code": "model_not_found"})
        await ollama.delete_model(model["name"])
    except ollama.OllamaError as exc:
        raise _unavailable(exc) from exc
    return {"deleted": model["name"], "freed_bytes": model["size_bytes"]}
