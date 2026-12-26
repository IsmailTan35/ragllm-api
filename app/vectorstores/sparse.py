"""Seyrek (BM25) vektörler: Qdrant'ın kendi hibrit araması için.

Terimler PostgreSQL'in `chunks.tsv` sütunundaki köklerdir (Türkçe + İngilizce); yani iki depo aynı
kelime dağarcığını kullanır, fark yalnızca sıralama formülündedir (PostgreSQL `ts_rank_cd`, Qdrant BM25).
BM25'in belge tarafı (terim sıklığı doygunluğu ve uzunluk düzeltmesi) burada hesaplanır; IDF kısmını
Qdrant koleksiyondaki güncel belge sayılarından kendisi uygular (`modifier: idf`).
"""

import zlib
from collections.abc import Iterable

from .base import SparseVector

BM25_K1 = 1.2
BM25_B = 0.75
# Uzunluk düzeltmesindeki ortalama parça uzunluğu (kök sayısı). Sabit tutulur: gerçek ortalama her
# yüklemede değişir ve o zaman tüm noktaların yeniden yazılması gerekirdi. 1200 karakterlik parçalar
# için ölçülen ortalama bu civardadır (değerlendirme kümesinde 147).
AVG_LENGTH = 150.0


def term_index(lexeme: str) -> int:
    """Kökün seyrek vektördeki indeksi (32 bit, kararlı). Çakışma olasılığı bu ölçekte önemsizdir."""
    return zlib.crc32(lexeme.encode("utf-8"))


def _vector(weights: dict[int, float]) -> SparseVector:
    indices = sorted(weights)
    return SparseVector(indices, [round(weights[i], 6) for i in indices])


def document_vector(terms: Iterable[tuple[str, int]], length: int | None = None) -> SparseVector:
    """(kök, parçada geçme sayısı) çiftlerinden BM25 belge vektörü. `length`: parçadaki toplam kök sayısı."""
    terms = [(lexeme, tf) for lexeme, tf in terms if tf > 0]
    if length is None:
        length = len(terms)
    norm = BM25_K1 * (1 - BM25_B + BM25_B * length / AVG_LENGTH)
    weights: dict[int, float] = {}
    for lexeme, tf in terms:
        index = term_index(lexeme)
        weights[index] = weights.get(index, 0.0) + tf * (BM25_K1 + 1) / (tf + norm)
    return _vector(weights)


def query_vector(lexemes: Iterable[str]) -> SparseVector:
    """Sorgu kökleri için vektör: her kök 1 ağırlığında (IDF'yi Qdrant uygular)."""
    return _vector({term_index(lexeme): 1.0 for lexeme in lexemes})
