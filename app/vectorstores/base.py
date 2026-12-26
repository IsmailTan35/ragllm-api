"""Vektör deposu arayüzü.

Bir depo yalnızca "bu vektöre en yakın parça kimlikleri" sorusunu cevaplar; parça metni ve belge
bilgisi her zaman PostgreSQL'deki `chunks` tablosundan okunur (doğruluk kaynağı odur). Böylece yeni
bir depo eklemek için bu sınıfı uygulamak ve `app/vectorstores/__init__.py` içindeki sözlüğe eklemek
yeterlidir; arama hattının geri kalanı değişmez.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID


class VectorStoreError(RuntimeError):
    """Depoya ulaşılamadı ya da depo hata döndürdü."""


@dataclass(frozen=True)
class VectorHit:
    """Bir aday parça: `chunks.id` ve deponun ham puanı (büyük olan daha iyi)."""

    id: int
    score: float


@dataclass(frozen=True)
class SparseVector:
    """Seyrek vektör: terim indeksleri ve ağırlıkları (Qdrant'ın kendi hibrit araması için)."""

    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class NativeHybridResult:
    """Deponun kendi birleştirdiği hibrit sonuç; `dense` ve `sparse` yalnızca sıraları göstermek içindir."""

    fused: list[VectorHit]
    dense: list[VectorHit]
    sparse: list[VectorHit]


class VectorStore(ABC):
    name: str
    # Depo yoğun + seyrek vektörü kendi içinde birleştirebiliyor mu?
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
        """Kosinüs benzerliğine göre en yakın `limit` parça, en iyiden kötüye.

        `document_ids` None ise tüm belgelerde aranır. `ef_search` HNSW arama genişliğidir (None: varsayılan).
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
        raise VectorStoreError(f"{self.name} deposu kendi hibrit aramasını desteklemiyor")

    @abstractmethod
    async def status(self) -> dict:
        """Durum özeti: `available`, `count`, `index` (parametreler), varsa `error`. Hata fırlatmaz."""
