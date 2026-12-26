"""Parça araması: vektör benzerliği, anahtar kelime araması ya da ikisinin RRF ile birleşimi (hibrit).

Bu modül yalnızca veritabanı sorgusunu kurar ve çalıştırır; soru embedding'ini çağıran taraf verir
(bkz. `app.rag.pipeline`). Böylece embedding süresi ile arama süresi ayrı ölçülebilir.
"""

from collections.abc import Sequence
from typing import Literal, get_args
from uuid import UUID

from .. import db

SearchMode = Literal["hybrid", "vector", "keyword"]
MODES: tuple[str, ...] = get_args(SearchMode)

# Her iki aramadan da bu kadar aday alınır, sonra birleştirilip en iyi TOP_K seçilir.
CANDIDATES = 30
RRF_K = 60

# Belge filtresi: `document_ids` verildiğinde aday alt sorgularına eklenir.
_FILTER = "c.document_id = ANY(%(document_ids)s::uuid[])"

_QUERY_CTE = """q AS (
    -- Sorudaki kelimeleri VEYA ile bağla: doğal dildeki bir soruda tüm kelimelerin
    -- aynı parçada geçmesini beklemek fazla katı olur.
    -- Kelimeler tek tek işlenir ve iki dilden birinde durak kelime olan atılır: yoksa
    -- "ne", "bir", "ve" gibi Türkçe durak kelimeler İngilizce sözlükte sıradan kelime
    -- sayılır ("the", "and" de Türkçe sözlükte) ve neredeyse her parçayla eşleşip
    -- anahtar kelime sıralamasını bozar. Hiç kelime kalmazsa tsq NULL olur, eşleşme çıkmaz.
    SELECT string_agg(
        replace((plainto_tsquery('turkish', w) || plainto_tsquery('english', w))::text, '&', '|'),
        ' | '
    )::tsquery AS tsq
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(query)s))) AS w
    WHERE numnode(plainto_tsquery('turkish', w)) > 0
      AND numnode(plainto_tsquery('english', w)) > 0
)"""

_VECTOR_CTE = """vec AS (
    -- score: kosinüs benzerliği (1 - uzaklık).
    SELECT id, ROW_NUMBER() OVER (ORDER BY dist) AS rank, 1 - dist AS score
    FROM (
        SELECT c.id, c.embedding <=> %(embedding)s::vector AS dist
        FROM chunks c{where}
        ORDER BY dist
        LIMIT %(candidates)s
    ) nearest
)"""

_KEYWORD_CTE = """kw AS (
    -- score: ts_rank_cd.
    SELECT id, ROW_NUMBER() OVER (ORDER BY score DESC) AS rank, score
    FROM (
        SELECT c.id, ts_rank_cd(c.tsv, q.tsq) AS score
        FROM chunks c, q
        WHERE c.tsv @@ q.tsq{and_filter}
        ORDER BY score DESC
        LIMIT %(candidates)s
    ) matched
)"""

# Kapalı olan aramanın yerine geçen boş liste: son SELECT her modda aynı kalır.
_EMPTY_CTE = "{name} AS (SELECT NULL::bigint AS id, NULL::bigint AS rank, NULL::float8 AS score WHERE false)"

_SELECT = """
SELECT
    c.id,
    c.content,
    c.page,
    d.id AS document_id,
    d.filename,
    vec.rank AS vector_rank,
    kw.rank AS keyword_rank,
    vec.score AS vector_score,
    kw.score AS keyword_score,
    -- RRF: tek liste açıkken puan o listedeki sıraya indirgenir (1 / (rrf_k + sıra)).
    COALESCE(1.0 / (%(rrf_k)s + vec.rank), 0) + COALESCE(1.0 / (%(rrf_k)s + kw.rank), 0) AS score
FROM (SELECT id FROM vec UNION SELECT id FROM kw) hits
JOIN chunks c ON c.id = hits.id
JOIN documents d ON d.id = c.document_id
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN kw ON kw.id = c.id
ORDER BY score DESC, c.id
LIMIT %(top_k)s
"""


def uses_embedding(mode: str) -> bool:
    """Bu modda soru embedding'i gerekir mi? (`keyword` modunda embedding çağrısı atlanır.)"""
    return mode != "keyword"


def build_sql(mode: str = "hybrid", filtered: bool = False) -> str:
    """Seçilen mod ve belge filtresi için arama sorgusunu kurar."""
    if mode not in MODES:
        raise ValueError(f"Geçersiz arama modu: {mode!r} (geçerli: {', '.join(MODES)})")

    ctes: list[str] = []
    if mode in ("hybrid", "keyword"):
        ctes.append(_QUERY_CTE)
    if mode in ("hybrid", "vector"):
        ctes.append(_VECTOR_CTE.format(where=f"\n        WHERE {_FILTER}" if filtered else ""))
    else:
        ctes.append(_EMPTY_CTE.format(name="vec"))
    if mode in ("hybrid", "keyword"):
        ctes.append(_KEYWORD_CTE.format(and_filter=f"\n          AND {_FILTER}" if filtered else ""))
    else:
        ctes.append(_EMPTY_CTE.format(name="kw"))
    return "WITH " + ",\n".join(ctes) + _SELECT


async def search(
    query: str,
    embedding: Sequence[float] | None,
    *,
    top_k: int,
    mode: str = "hybrid",
    candidates: int = CANDIDATES,
    document_ids: Sequence[UUID] | None = None,
) -> list[dict]:
    """En iyi `top_k` parçayı döndürür.

    Her satırda: id, content, page, document_id, filename, vector_rank, keyword_rank,
    vector_score, keyword_score, score. Kapalı olan aramanın sıra ve puanı None olur.
    `document_ids` None ise tüm belgelerde, liste ise yalnızca o belgelerde aranır (boş liste: sonuç yok).
    """
    if uses_embedding(mode) and embedding is None:
        raise ValueError(f"{mode!r} modu için soru embedding'i gerekir")
    if document_ids is not None and not document_ids:
        return []

    params = {
        "query": query,
        "candidates": candidates,
        "rrf_k": RRF_K,
        "top_k": top_k,
    }
    if uses_embedding(mode):
        params["embedding"] = db.vector_literal(list(embedding))
    if document_ids is not None:
        params["document_ids"] = [str(d) for d in document_ids]

    rows = await db.fetch_all(build_sql(mode, filtered=document_ids is not None), params)
    for row in rows:
        row["score"] = float(row["score"])
        for key in ("vector_score", "keyword_score"):
            if row[key] is not None:
                row[key] = float(row[key])
    return rows
