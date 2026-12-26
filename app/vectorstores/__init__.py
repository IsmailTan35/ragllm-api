"""Vector stores. New store: implement `VectorStore` and add it to the `STORES` dict."""

from typing import Literal, get_args

from .base import NativeHybridResult, SparseVector, VectorHit, VectorStore, VectorStoreError
from .pgvector import PgVectorStore
from .qdrant import QdrantStore

StoreName = Literal["pgvector", "qdrant"]
NAMES: tuple[str, ...] = get_args(StoreName)
# The store that is the source of everything and always available; if the others fail we fall back to it.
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
