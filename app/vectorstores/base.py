"""Vector store interface.

A store only answers the question "the chunk ids closest to this vector"; chunk text and document
info are always read from the `chunks` table in PostgreSQL (it is the source of truth). So to add a new
store it is enough to implement this class and add it to the dict in `app/vectorstores/__init__.py`;
the rest of the search pipeline does not change.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID


class VectorStoreError(RuntimeError):
    """The store could not be reached, or the store returned an error."""


@dataclass(frozen=True)
class VectorHit:
    """A candidate chunk: `chunks.id` and the store's raw score (higher is better)."""

    id: int
    score: float


@dataclass(frozen=True)
class SparseVector:
    """Sparse vector: term indices and weights (for Qdrant's native hybrid search)."""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class NativeHybridResult:
    """Hybrid result fused by the store itself; `dense` and `sparse` are only there to show the ranks."""

    fused: list[VectorHit]
    dense: list[VectorHit]
    sparse: list[VectorHit]


class VectorStore(ABC):
    name: str
    # Can the store fuse dense + sparse vectors internally?
    supports_native_hybrid: bool = False

    @abstractmethod
    async def search(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
        ef_search: int | None = None,
    ) -> list[VectorHit]:
        """The `limit` closest chunks by cosine similarity, best to worst.

        If `document_ids` is None all documents are searched. `ef_search` is the HNSW search width (None: default).
        """

    async def native_hybrid(
        self,
        embedding: Sequence[float],
        sparse: SparseVector,
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
        ef_search: int | None = None,
    ) -> NativeHybridResult:
        raise VectorStoreError(f"The {self.name} store does not support its own hybrid search")

    @abstractmethod
    async def status(self) -> dict:
        """Status summary: `available`, `count`, `index` (parameters), `error` if any. Does not raise."""
