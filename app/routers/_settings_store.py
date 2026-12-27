"""Runtime settings: the `app_settings` table in the database, merging of the layers and the settings schema.

There are three sections; each is a pydantic model and only its fields that differ from the default are stored:
- `rag`: the `RagOptions` defaults (fields added by the retrieval worker show up automatically).
- `generation`: `GenerationOptions` (prompt template, context budget, checks).
- `server`: process-wide settings (concurrent generation limit, timeout); cannot be changed per request.

The effective value for a request is determined in this order (later overrides earlier):
model default → `.env` (TOP_K, LLM_MODEL, LLM_NUM_CTX) → database setting → the conversation's saved options → request.

It is not loaded as a router because its name starts with `_`; `settings.py`, `chat.py` and others read from here.
"""

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import db
from ..config import settings as env
from ..rag import prompts
from ..rag.generation import GenerationOptions
from ..rag.pipeline import RagOptions

log = logging.getLogger(__name__)


class ServerSettings(BaseModel):
    """Process-wide settings. Cannot be changed per request or per conversation."""

    model_config = ConfigDict(extra="forbid")

    max_concurrent_generations: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Number of answers generated at the same time; the rest wait in a queue and get a `queue` event.",
    )
    generation_timeout_s: int = Field(
        default=180,
        ge=1,
        le=3600,
        description="Longest time for generating one answer (seconds); when exceeded, the partial answer is saved.",
    )
    auto_title: bool = Field(
        default=False,
        description="In a new conversation the LLM sets the title after the first answer (`title` event, extra call).",
    )


SECTIONS: dict[str, type[BaseModel]] = {"rag": RagOptions, "generation": GenerationOptions, "server": ServerSettings}
SECTION_TITLES = {"rag": "Search", "generation": "Answer generation", "server": "Server"}

# RagOptions lives in the retrieval worker's file and its fields have no description; descriptions for
# the known fields are kept here. If a field has its own `description` that one is used; an unknown
# field shows up with an empty description.
RAG_DESCRIPTIONS = {
    "mode": "Search mode: hybrid (vector + keyword, RRF), vector or keyword.",
    "top_k": "Number of chunks given to the model. If empty, the TOP_K environment variable.",
    "candidates": "Number of candidates taken from each of the vector and keyword searches.",
    "temperature": "Answer generation temperature; a lower value gives more consistent answers.",
    "model": "Answer model (must be downloaded in Ollama). If empty, the LLM_MODEL environment variable.",
    "document_ids": "If given, only these documents are searched.",
    "rerank": "Re-rank the search results with a cross-encoder.",
    "query_expansion": "Query expansion method.",
}
# Fields for which the UI must use a special widget.
WIDGETS = {
    ("rag", "model"): "model",
    ("rag", "document_ids"): "documents",
    ("generation", "custom_system_prompt"): "textarea",
    ("generation", "no_answer_text"): "textarea",
}


def env_defaults(section: str) -> dict[str, Any]:
    """The `.env` values layered on top of the model default."""
    if section == "rag":
        return {"top_k": env.top_k, "model": env.llm_model}
    if section == "generation":
        return {"num_ctx": env.llm_num_ctx}
    return {}


def clean_layer(model: type[BaseModel], data: dict[str, Any] | None) -> dict[str, Any]:
    """Drops fields the model does not know or that are invalid from a layer (so old records cannot break a request)."""
    layer = {k: v for k, v in (data or {}).items() if k in model.model_fields}
    for _ in range(len(layer) + 1):
        try:
            model(**layer)
            return layer
        except ValidationError as exc:
            bad = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
            if not bad & set(layer):
                return {}
            log.warning("Ignored invalid setting fields (%s): %s", model.__name__, ", ".join(sorted(bad)))
            layer = {k: v for k, v in layer.items() if k not in bad}
    return layer


def merge_layers(model: type[BaseModel], *layers: dict[str, Any] | None) -> BaseModel:
    """Stacks the layers in order (later overrides earlier) and builds the model.

    The last layer (the request) must already be validated by the caller; the earlier ones go through `clean_layer`.
    """
    merged: dict[str, Any] = {}
    for index, layer in enumerate(layers):
        if not layer:
            continue
        merged.update(layer if index == len(layers) - 1 else clean_layer(model, layer))
    return model(**merged)


def explicit(options: BaseModel | None) -> dict[str, Any]:
    """Fields given explicitly in the request (the rest come from the lower layer)."""
    return options.model_dump(exclude_unset=True) if options is not None else {}


async def load_overrides() -> dict[str, dict[str, Any]]:
    rows = await db.fetch_all("SELECT key, value FROM app_settings")
    stored = {row["key"]: row["value"] for row in rows}
    return {name: clean_layer(model, stored.get(name)) for name, model in SECTIONS.items()}


async def save_overrides(section: str, values: dict[str, Any]) -> None:
    await db.execute(
        "INSERT INTO app_settings (key, value) VALUES (%s, %s::jsonb) "
        "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
        (section, json.dumps(values, ensure_ascii=False, default=str)),
    )


async def collection_document_ids(collection_ids: list[Any], strict: bool = False) -> list[str] | None:
    """Document ids of the collections; None if the ingestion worker's helper function is missing.

    Expects `app.ingest.collections.document_ids_for_collection(collection_id)` (sync or async).
    `strict`: raises ValueError on an invalid id (when saving); otherwise that collection counts as empty.
    """
    try:
        from ..ingest import collections as collections_module
    except ImportError:
        return None
    helper = getattr(collections_module, "document_ids_for_collection", None)
    if helper is None:
        return None
    out: list[str] = []
    for collection_id in collection_ids:
        try:
            result = helper(collection_id)
            if inspect.isawaitable(result):
                result = await result
        except (ValueError, TypeError) as exc:
            # Invalid id (e.g. not a UUID): this collection counts as empty, so the filter narrows, never widens.
            if strict:
                raise ValueError(f"Invalid collection id: {collection_id}") from exc
            log.warning("Ignored invalid collection id: %r", collection_id)
            continue
        out += [str(document_id) for document_id in result or []]
    return list(dict.fromkeys(out))


@dataclass
class Effective:
    rag: RagOptions
    generation: GenerationOptions
    server: ServerSettings
    # Warning text if the conversation's collection filter could not be resolved (no helper function).
    notes: list[str]


async def effective(
    request_rag: RagOptions | None = None,
    request_generation: GenerationOptions | None = None,
    conversation_options: dict[str, Any] | None = None,
    base_rag: dict[str, Any] | None = None,
    base_generation: dict[str, Any] | None = None,
) -> Effective:
    """Effective options for a request. `base_*` (trace replay): the base used in place of the settings."""
    overrides = await load_overrides()
    conversation = conversation_options or {}
    notes: list[str] = []

    conversation_rag = dict(conversation.get("options") or {})
    collection_ids = conversation.get("collection_ids") or []
    if collection_ids:
        ids = await collection_document_ids(collection_ids)
        if ids is None:
            notes.append("Collection filter not applied: collection support is not installed in this version.")
        else:
            conversation_rag["document_ids"] = list(
                dict.fromkeys([*(str(d) for d in conversation_rag.get("document_ids") or []), *ids])
            )

    request_layer = explicit(request_rag)
    rag = merge_layers(
        RagOptions,
        env_defaults("rag"),
        overrides["rag"] if base_rag is None else base_rag,
        conversation_rag,
        request_layer or None,
    )
    generation = merge_layers(
        GenerationOptions,
        env_defaults("generation"),
        overrides["generation"] if base_generation is None else base_generation,
        conversation.get("generation"),
        explicit(request_generation) or None,
    )
    server = merge_layers(ServerSettings, overrides["server"], None)
    return Effective(rag=rag.resolved(), generation=generation, server=server, notes=notes)


# ---------------------------------------------------------------- schema


def _resolve(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    return defs.get(ref.rsplit("/", 1)[-1], {}) if ref else node


def describe_fields(section: str, model: type[BaseModel]) -> list[dict[str, Any]]:
    """Turns the model's fields into a flat list the UI form can render (from the pydantic JSON schema)."""
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})
    defaults = {**model().model_dump(mode="json"), **env_defaults(section)}
    fields = []
    for name, prop in schema.get("properties", {}).items():
        variants = [_resolve(v, defs) for v in prop.get("anyOf", [])] or [_resolve(prop, defs)]
        core = next((v for v in variants if v.get("type") != "null"), {})
        items = _resolve(core.get("items", {}), defs) if core.get("type") == "array" else {}
        field: dict[str, Any] = {
            "name": name,
            "type": core.get("type", "string"),
            "nullable": any(v.get("type") == "null" for v in variants),
            "default": defaults.get(name),
            "description": prop.get("description") or (RAG_DESCRIPTIONS.get(name, "") if section == "rag" else ""),
        }
        for source, target in (
            ("enum", "enum"),
            ("minimum", "minimum"),
            ("maximum", "maximum"),
            ("exclusiveMinimum", "exclusive_minimum"),
            ("exclusiveMaximum", "exclusive_maximum"),
            ("minLength", "min_length"),
            ("maxLength", "max_length"),
            ("format", "format"),
        ):
            if source in core:
                field[target] = core[source]
        if items:
            field["items"] = {k: items[k] for k in ("type", "format", "enum") if k in items}
        if (section, name) in WIDGETS:
            field["widget"] = WIDGETS[(section, name)]
        if section == "generation" and name == "template":
            field["enum_labels"] = {
                **{key: value["title"] for key, value in prompts.TEMPLATES.items()},
                prompts.CUSTOM_TEMPLATE: "Custom",
            }
        fields.append(field)
    return fields


def describe_schema() -> dict[str, Any]:
    return {
        "sections": [
            {
                "name": name,
                "title": SECTION_TITLES[name],
                # Which request body field overrides it (the server section cannot be overridden).
                "request_field": {"rag": "options", "generation": "generation"}.get(name),
                "fields": describe_fields(name, model),
            }
            for name, model in SECTIONS.items()
        ]
    }
