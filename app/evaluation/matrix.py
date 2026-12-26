"""Deney matrisi: yapılandırma listesini açar ve `RagOptions`'a karşı doğrular (saf).

Yapılandırmalar sözlüktür; alan adları burada sabit yazılmaz. Böylece arama hattına sonradan eklenen
bir seçenek (ör. `rerank`, `query_expansion`, `vector_store`) kod değişmeden matrise girebilir, henüz
var olmayan bir seçenek ise yapılandırmayı düşürmeden "atlandı" olarak kaydedilir.
"""

import itertools
import json
from typing import Any

from pydantic import ValidationError

from ..rag.pipeline import RagOptions

MAX_CONFIGS = 64
LABEL_KEY = "label"


def expand_grid(grid: dict[str, list[Any]]) -> list[dict]:
    """{"mode": ["hybrid", "vector"], "top_k": [3, 6]} → 4 yapılandırma (anahtar sırası korunur)."""
    if not grid:
        return []
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"`grid.{key}` boş olmayan bir liste olmalı")
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(grid[k] for k in keys))]


def describe(options: dict) -> str:
    """Tablolarda görünen kısa ad: `mode=vector, top_k=3`. Seçenek verilmemişse `varsayılan`."""
    if not options:
        return "varsayılan"
    return ", ".join(f"{key}={json.dumps(value, ensure_ascii=False, default=str)}" for key, value in options.items())


def validate_options(options: dict) -> tuple[RagOptions | None, str | None]:
    """(çözülmüş seçenekler, None) ya da (None, atlama nedeni)."""
    if not isinstance(options, dict):
        return None, "Yapılandırma bir JSON nesnesi olmalı"
    known = RagOptions.model_fields
    unknown = [key for key in options if key not in known]
    if unknown:
        return None, (
            f"RagOptions içinde olmayan seçenek: {', '.join(unknown)} "
            f"(geçerli alanlar: {', '.join(sorted(known))})"
        )
    try:
        return RagOptions(**options).resolved(), None
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors()
        )
        return None, f"Geçersiz seçenek değeri: {problems}"


def plan(configs: list[dict] | None = None, grid: dict[str, list[Any]] | None = None) -> list[dict]:
    """Çalıştırılacak yapılandırmalar: [{"label", "requested", "options", "skip_reason"}].

    `configs` (açık liste) ve `grid` (çarpım) birlikte verilebilir; önce `configs` gelir. Bir yapılandırmadaki
    `label` anahtarı seçenek değil, tablo adıdır. Aynı yapılandırma ikinci kez gelirse atlanır.
    """
    requested = [dict(c) if isinstance(c, dict) else c for c in (configs or [])] + expand_grid(grid or {})
    if not requested:
        raise ValueError("En az bir yapılandırma gerekli (`configs` ya da `grid`)")
    if len(requested) > MAX_CONFIGS:
        raise ValueError(f"En fazla {MAX_CONFIGS} yapılandırma çalıştırılabilir (istenen: {len(requested)})")

    entries: list[dict] = []
    seen: dict[str, str] = {}
    for raw in requested:
        label = None
        if isinstance(raw, dict):
            label = raw.pop(LABEL_KEY, None)
        options, reason = validate_options(raw)
        label = str(label) if label else (describe(raw) if isinstance(raw, dict) else str(raw))
        resolved = options.model_dump(mode="json") if options else None
        if resolved is not None:
            key = json.dumps(resolved, sort_keys=True, default=str)
            if key in seen:
                resolved, reason = None, f"Aynı yapılandırma listede daha önce var: {seen[key]}"
            else:
                seen[key] = label
        entries.append(
            {
                "label": label,
                "requested": raw if isinstance(raw, dict) else {},
                "options": resolved,
                "skip_reason": reason,
            }
        )
    return entries
