"""Sparse (BM25) vectors: for Qdrant's native hybrid search.

The terms are the stems in PostgreSQL's `chunks.tsv` column (Turkish + English); so both stores use the
same vocabulary, and the only difference is the ranking formula (PostgreSQL `ts_rank_cd`, Qdrant BM25).
The document side of BM25 (term frequency saturation and length normalization) is computed here; Qdrant
applies the IDF part itself from the current document counts in the collection (`modifier: idf`).
"""

import zlib
from collections.abc import Iterable

from .base import SparseVector

BM25_K1 = 1.2
BM25_B = 0.75
# Average chunk length (number of stems) in the length normalization. Kept constant: the real average
# changes with every upload, and then all points would have to be rewritten. For 1200-character chunks
# the measured average is around this value (147 on the evaluation set).
AVG_LENGTH = 150.0


def term_index(lexeme: str) -> int:
    """The stem's index in the sparse vector (32 bit, stable). Collisions are negligible at this scale."""
    return zlib.crc32(lexeme.encode("utf-8"))


def _vector(weights: dict[int, float]) -> SparseVector:
    indices = sorted(weights)
    return SparseVector(indices, [round(weights[i], 6) for i in indices])


def document_vector(terms: Iterable[tuple[str, int]], length: int | None = None) -> SparseVector:
    """BM25 document vector from (stem, count in the chunk) pairs. `length`: total number of stems in the chunk."""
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
    """Vector for the query stems: each stem has weight 1 (Qdrant applies the IDF)."""
    return _vector({term_index(lexeme): 1.0 for lexeme in lexemes})
