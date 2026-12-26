"""Experiment matrix: expands the configuration list and validates it against `RagOptions` (pure).

Configurations are dicts; field names are not hard-coded here. That way an option added to the search
pipeline later (e.g. `rerank`, `query_expansion`, `vector_store`) can enter the matrix without a code
change, while an option that does not exist yet is recorded as "skipped" without failing the run.
"""

import itertools
import json
from typing import Any

from pydantic import ValidationError

from ..rag.pipeline import RagOptions

MAX_CONFIGS = 64
LABEL_KEY = "label"


def expand_grid(grid: dict[str, list[Any]]) -> list[dict]:
    """{"mode": ["hybrid", "vector"], "top_k": [3, 6]} → 4 configurations (key order is kept)."""
    if not grid:
        return []
    for key, values in grid.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"`grid.{key}` boş olmayan bir liste olmalı")
    keys = list(grid)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*(grid[k] for k in keys))]


def describe(options: dict) -> str:
    """Short name shown in tables: `mode=vector, top_k=3`. `varsayılan` if no option is given."""
    if not options:
        return "varsayılan"
    return ", ".join(f"{key}={json.dumps(value, ensure_ascii=False, default=str)}" for key, value in options.items())


def validate_options(options: dict) -> tuple[RagOptions | None, str | None]:
    """(resolved options, None) or (None, skip reason)."""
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
    """Configurations to run: [{"label", "requested", "options", "skip_reason"}].

    `configs` (explicit list) and `grid` (product) can be given together; `configs` comes first. The `label`
    key in a configuration is not an option but the table name. A configuration seen a second time is skipped.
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
