"""Hibrit arama: vektör benzerliği + anahtar kelime araması, RRF ile birleştirilir."""

from . import db, ollama
from .config import settings

# Her iki aramadan da bu kadar aday alınır, sonra birleştirilip en iyi TOP_K seçilir.
CANDIDATES = 30
RRF_K = 60

HYBRID_SQL = """
WITH q AS (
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
),
vec AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY dist) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s::vector AS dist
        FROM chunks
        ORDER BY dist
        LIMIT %(candidates)s
    ) nearest
),
kw AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY score DESC) AS rank
    FROM (
        SELECT c.id, ts_rank_cd(c.tsv, q.tsq) AS score
        FROM chunks c, q
        WHERE c.tsv @@ q.tsq
        ORDER BY score DESC
        LIMIT %(candidates)s
    ) matched
)
SELECT
    c.id,
    c.content,
    c.page,
    d.id AS document_id,
    d.filename,
    vec.rank AS vector_rank,
    kw.rank AS keyword_rank,
    COALESCE(1.0 / (%(rrf_k)s + vec.rank), 0) + COALESCE(1.0 / (%(rrf_k)s + kw.rank), 0) AS score
FROM (SELECT id FROM vec UNION SELECT id FROM kw) hits
JOIN chunks c ON c.id = hits.id
JOIN documents d ON d.id = c.document_id
LEFT JOIN vec ON vec.id = c.id
LEFT JOIN kw ON kw.id = c.id
ORDER BY score DESC, c.id
LIMIT %(top_k)s
"""


async def search(query: str, top_k: int | None = None) -> list[dict]:
    [embedding] = await ollama.embed([query])
    rows = await db.fetch_all(
        HYBRID_SQL,
        {
            "query": query,
            "embedding": db.vector_literal(embedding),
            "candidates": CANDIDATES,
            "rrf_k": RRF_K,
            "top_k": top_k or settings.top_k,
        },
    )
    for row in rows:
        row["score"] = float(row["score"])
    return rows
