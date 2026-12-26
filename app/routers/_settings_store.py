"""Çalışma zamanı ayarları: veritabanındaki `app_settings` tablosu, katmanların birleştirilmesi ve ayar şeması.

Üç bölüm vardır; her biri bir pydantic modelidir ve veritabanında yalnızca varsayılandan farklı alanları saklanır:
- `rag`: `RagOptions` varsayılanları (arama çalışanının eklediği alanlar kendiliğinden görünür).
- `generation`: `GenerationOptions` (istem şablonu, bağlam bütçesi, denetimler).
- `server`: süreç genelindeki ayarlar (eşzamanlı üretim sınırı, zaman aşımı); istekle değiştirilemez.

Bir istekte geçerli değer şu sırayla belirlenir (sonraki öncekini ezer):
model varsayılanı → `.env` (TOP_K, LLM_MODEL, LLM_NUM_CTX) → veritabanı ayarı → sohbetin kalıcı seçenekleri → istek.

Adı `_` ile başladığı için router olarak yüklenmez; `settings.py`, `chat.py` ve diğerleri buradan okur.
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
    """Süreç genelindeki ayarlar. İstek ya da sohbet bazında değiştirilemez."""

    model_config = ConfigDict(extra="forbid")

    max_concurrent_generations: int = Field(
        default=2,
        ge=1,
        le=8,
        description="Aynı anda çalışan cevap üretimi sayısı; fazlası sıraya girer ve akışta `queue` olayı alır.",
    )
    generation_timeout_s: int = Field(
        default=180,
        ge=1,
        le=3600,
        description="Bir cevabın üretimi için en uzun süre (saniye); aşılırsa yarım cevap kaydedilir.",
    )
    auto_title: bool = Field(
        default=False,
        description="Yeni sohbette ilk cevaptan sonra başlık LLM ile üretilir (akışta `title` olayı; ek LLM çağrısı).",
    )


SECTIONS: dict[str, type[BaseModel]] = {"rag": RagOptions, "generation": GenerationOptions, "server": ServerSettings}
SECTION_TITLES = {"rag": "Arama", "generation": "Cevap üretimi", "server": "Sunucu"}

# RagOptions arama çalışanının dosyasındadır ve alanlarında açıklama yoktur; bilinen alanlar için
# açıklama burada tutulur. Alanın kendi `description` değeri varsa o kullanılır; bilinmeyen alan boş
# açıklamayla görünür.
RAG_DESCRIPTIONS = {
    "mode": "Arama modu: hybrid (vektör + anahtar kelime, RRF), vector ya da keyword.",
    "top_k": "Modele verilen parça sayısı. Boşsa TOP_K ortam değişkeni.",
    "candidates": "Vektör ve anahtar kelime aramalarının her birinden alınan aday sayısı.",
    "temperature": "Cevap üretim sıcaklığı; düşük değer daha tutarlı cevap verir.",
    "model": "Cevap modeli (Ollama'da indirilmiş olmalı). Boşsa LLM_MODEL ortam değişkeni.",
    "document_ids": "Verilirse arama yalnızca bu belgelerde yapılır.",
    "rerank": "Arama sonuçlarını cross-encoder ile yeniden sırala.",
    "query_expansion": "Sorgu genişletme yöntemi.",
}
# Arayüzün özel bileşen kullanması gereken alanlar.
WIDGETS = {
    ("rag", "model"): "model",
    ("rag", "document_ids"): "documents",
    ("generation", "custom_system_prompt"): "textarea",
    ("generation", "no_answer_text"): "textarea",
}


def env_defaults(section: str) -> dict[str, Any]:
    """Model varsayılanının üstüne gelen `.env` değerleri."""
    if section == "rag":
        return {"top_k": env.top_k, "model": env.llm_model}
    if section == "generation":
        return {"num_ctx": env.llm_num_ctx}
    return {}


def clean_layer(model: type[BaseModel], data: dict[str, Any] | None) -> dict[str, Any]:
    """Bir katmandan modelin tanımadığı ya da geçersiz alanları atar (eski kayıtlar isteği bozmasın)."""
    layer = {k: v for k, v in (data or {}).items() if k in model.model_fields}
    for _ in range(len(layer) + 1):
        try:
            model(**layer)
            return layer
        except ValidationError as exc:
            bad = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
            if not bad & set(layer):
                return {}
            log.warning("Geçersiz ayar alanları yok sayıldı (%s): %s", model.__name__, ", ".join(sorted(bad)))
            layer = {k: v for k, v in layer.items() if k not in bad}
    return layer


def merge_layers(model: type[BaseModel], *layers: dict[str, Any] | None) -> BaseModel:
    """Katmanları sırayla üst üste koyar (sonraki öncekini ezer) ve modeli kurar.

    Son katman (istek) çağıran tarafından doğrulanmış olmalıdır; öncekiler `clean_layer`'dan geçer.
    """
    merged: dict[str, Any] = {}
    for index, layer in enumerate(layers):
        if not layer:
            continue
        merged.update(layer if index == len(layers) - 1 else clean_layer(model, layer))
    return model(**merged)


def explicit(options: BaseModel | None) -> dict[str, Any]:
    """İstekte açıkça verilen alanlar (verilmeyenler alt katmandan gelir)."""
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
    """Koleksiyonların belge kimlikleri; belge işleme çalışanının yardımcı fonksiyonu yoksa None.

    `app.ingest.collections.document_ids_for_collection(collection_id)` (eşzamanlı ya da async) beklenir.
    `strict`: geçersiz kimlikte ValueError fırlatır (kaydederken); değilse o koleksiyon boş sayılır.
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
            # Geçersiz kimlik (ör. UUID değil): bu koleksiyon boş sayılır, yani filtre daralır, genişlemez.
            if strict:
                raise ValueError(f"Geçersiz koleksiyon kimliği: {collection_id}") from exc
            log.warning("Geçersiz koleksiyon kimliği yok sayıldı: %r", collection_id)
            continue
        out += [str(document_id) for document_id in result or []]
    return list(dict.fromkeys(out))


@dataclass
class Effective:
    rag: RagOptions
    generation: GenerationOptions
    server: ServerSettings
    # Sohbetin koleksiyon filtresi çözülemediyse (yardımcı fonksiyon yok) uyarı metni.
    notes: list[str]


async def effective(
    request_rag: RagOptions | None = None,
    request_generation: GenerationOptions | None = None,
    conversation_options: dict[str, Any] | None = None,
    base_rag: dict[str, Any] | None = None,
    base_generation: dict[str, Any] | None = None,
) -> Effective:
    """Bir isteğin geçerli seçenekleri. `base_*` (iz yeniden çalıştırma): ayarların yerine kullanılan taban."""
    overrides = await load_overrides()
    conversation = conversation_options or {}
    notes: list[str] = []

    conversation_rag = dict(conversation.get("options") or {})
    collection_ids = conversation.get("collection_ids") or []
    if collection_ids:
        ids = await collection_document_ids(collection_ids)
        if ids is None:
            notes.append("Koleksiyon filtresi uygulanamadı: koleksiyon desteği bu sürümde yüklü değil.")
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


# ---------------------------------------------------------------- şema


def _resolve(node: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    ref = node.get("$ref")
    return defs.get(ref.rsplit("/", 1)[-1], {}) if ref else node


def describe_fields(section: str, model: type[BaseModel]) -> list[dict[str, Any]]:
    """Modelin alanlarını arayüz formunun üretebileceği düz bir listeye çevirir (pydantic JSON şemasından)."""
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
                prompts.CUSTOM_TEMPLATE: "Kullanıcı tanımlı",
            }
        fields.append(field)
    return fields


def describe_schema() -> dict[str, Any]:
    return {
        "sections": [
            {
                "name": name,
                "title": SECTION_TITLES[name],
                # İstek gövdesinde hangi alanla ezilir (server bölümü ezilemez).
                "request_field": {"rag": "options", "generation": "generation"}.get(name),
                "fields": describe_fields(name, model),
            }
            for name, model in SECTIONS.items()
        ]
    }
