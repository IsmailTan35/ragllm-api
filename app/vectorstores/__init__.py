"""Vektör depoları. Yeni depo: `VectorStore`'u uygulayın ve `STORES` sözlüğüne ekleyin."""

from typing import Literal, get_args

from .base import NativeHybridResult, SparseVector, VectorHit, VectorStore, VectorStoreError
from .pgvector import PgVectorStore
from .qdrant import QdrantStore

StoreName = Literal["pgvector", "qdrant"]
NAMES: tuple[str, ...] = get_args(StoreName)
# Her şeyin kaynağı olan ve her zaman kullanılabilen depo; diğerleri hata verirse buna dönülür.
FALLBACK = "pgvector"

STORES: dict[str, VectorStore] = {"pgvector": PgVectorStore(), "qdrant": QdrantStore()}


def get(name: str) -> VectorStore:
    try:
        return STORES[name]
    except KeyError:
        raise ValueError(f"Geçersiz vektör deposu: {name!r} (geçerli: {', '.join(NAMES)})") from None


__all__ = [
    "FALLBACK",
    "NAMES",
    "STORES",
    "NativeHybridResult",
    "SparseVector",
    "StoreName",
    "VectorHit",
    "VectorStore",
    "VectorStoreError",
    "get",
]
