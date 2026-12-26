"""Runtime settings: the default retrieval/generation options live in the database and change without a restart.

See `_settings_store.py` (layer order) and `docs/api/chat.md`.
"""

from typing import Any

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel, ValidationError

from .. import db
from ..llm import ollama
from ..rag import prompts
from . import _settings_store as store

router = APIRouter(prefix="/api/settings", tags=["ayarlar"])


async def _current() -> dict[str, Any]:
    overrides = await store.load_overrides()
    updated = await db.fetch_one("SELECT max(updated_at) AS at FROM app_settings")
    values, defaults = {}, {}
    for name, model in store.SECTIONS.items():
        base = store.env_defaults(name)
        defaults[name] = store.merge_layers(model, base, None).model_dump(mode="json")
        values[name] = store.merge_layers(model, base, overrides[name], None).model_dump(mode="json")
    return {
        # Effective values (default + .env + stored setting).
        **values,
        # Only the fields stored in the database that differ from the default.
        "overrides": overrides,
        # The values that would apply after a reset to defaults.
        "defaults": defaults,
        "updated_at": updated["at"] if updated else None,
    }


@router.get("")
async def get_settings():
    return await _current()


@router.get("/schema")
async def get_schema():
    """Setting fields: name, type, allowed values, limits, default, description. The UI form is built from this."""
    return store.describe_schema()


@router.get("/templates")
async def get_templates():
    """Built-in system prompt templates (a custom template can be written by editing one of these)."""
    return [{"name": name, "reminder": None, **template} for name, template in prompts.TEMPLATES.items()] + [
        {
            "name": prompts.CUSTOM_TEMPLATE,
            "title": "Kullanıcı tanımlı",
            "description": "generation.custom_system_prompt alanındaki metin kullanılır.",
            "prompt": None,
            "reminder": None,
        }
    ]


async def check_chat_model(name: str) -> dict | None:
    """Is the chat model being made the default pulled, and a chat model? Not checked if Ollama is unreachable."""
    try:
        model = await ollama.find_model(name)
    except ollama.OllamaError:
        return None
    if model is None:
        raise HTTPException(422, f'"{name}" modeli Ollama\'da indirilmemiş. Önce POST /api/models/pull ile indirin.')
    if model["kind"] != "chat":
        raise HTTPException(422, f'"{name}" bir embedding modelidir; cevap modeli olarak kullanılamaz.')
    return model


@router.put("")
async def put_settings(body: dict[str, dict[str, Any]] = Body(...)):
    """Partial update: `{"rag": {...}, "generation": {...}, "server": {...}}`.

    Only the given fields change. Setting a field to `null` deletes its stored value (it returns to the default).
    """
    unknown = set(body) - set(store.SECTIONS)
    if unknown:
        valid = ", ".join(store.SECTIONS)
        raise HTTPException(422, f"Bilinmeyen bölüm: {', '.join(sorted(unknown))} (geçerli: {valid})")
    overrides = await store.load_overrides()
    updated: dict[str, dict[str, Any]] = {}
    for section, patch in body.items():
        model: type[BaseModel] = store.SECTIONS[section]
        extra = set(patch) - set(model.model_fields)
        if extra:
            raise HTTPException(422, f"{section}: bilinmeyen alan: {', '.join(sorted(extra))}")
        merged = {**overrides[section], **patch}
        merged = {key: value for key, value in merged.items() if value is not None}
        try:
            validated = model(**merged)
        except ValidationError as exc:
            detail = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
            raise HTTPException(422, f"{section}: {detail}") from exc
        if section == "rag" and patch.get("model"):
            await check_chat_model(patch["model"])
        updated[section] = validated.model_dump(mode="json", include=set(merged))
    for section, values in updated.items():
        await store.save_overrides(section, values)
    return await _current()


class ResetRequest(BaseModel):
    # All sections if empty.
    section: str | None = None
    # All fields of the section if empty.
    keys: list[str] | None = None


@router.post("/reset")
async def reset_settings(body: ResetRequest | None = None):
    """Resets to defaults: all settings, a single section, or selected fields of a section."""
    body = body or ResetRequest()
    if body.section is None:
        if body.keys:
            raise HTTPException(422, "keys verildiğinde section da verilmelidir")
        await db.execute("DELETE FROM app_settings")
        return await _current()
    if body.section not in store.SECTIONS:
        raise HTTPException(422, f"Bilinmeyen bölüm: {body.section}")
    if body.keys:
        overrides = await store.load_overrides()
        remaining = {k: v for k, v in overrides[body.section].items() if k not in set(body.keys)}
        await store.save_overrides(body.section, remaining)
    else:
        await db.execute("DELETE FROM app_settings WHERE key = %s", (body.section,))
    return await _current()
