"""Parça araması: vektör benzerliği, anahtar kelime araması ya da ikisinin ağırlıklı RRF ile birleşimi.

Akış (`search`):
1. Her sorgu için aday listeleri alınır: vektör listesi seçilen vektör deposundan (`app.vectorstores`),
   anahtar kelime listesi PostgreSQL tam metin aramasından. Sorgu genişletme açıksa birden çok sorgu,
   dolayısıyla birden çok liste olur.
2. Listeler `fuse` ile birleştirilir (ağırlıklı Reciprocal Rank Fusion, saf Python).
3. Seçilen parçaların metni ve belge bilgisi PostgreSQL'den okunur.

Bu modül embedding üretmez; sorgu vektörlerini çağıran taraf verir (bkz. `app.rag.pipeline`). Böylece
embedding süresi ile arama süresi ayrı ölçülebilir.
"""

import asyncio
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, get_args
from uuid import UUID

from .. import db, vectorstores
from ..vectorstores import VectorStoreError, sparse

SearchMode = Literal["hybrid", "vector", "keyword"]
MODES: tuple[str, ...] = get_args(SearchMode)
KeywordRanker = Literal["ts_rank_cd", "bm25"]
KEYWORD_RANKERS: tuple[str, ...] = get_args(KeywordRanker)

# Varsayılanlar ölçümle seçildi (bkz. docs/retrieval-experiments.md).
# Her aramadan bu kadar aday alınır, sonra birleştirilip en iyi TOP_K seçilir.
CANDIDATES = 30
# RRF sabiti. Küçük değer listelerin ilk sıralarını öne çıkarır: 2 ve 0,3 ağırlıkla anahtar kelime listesinin
# birincisi, vektörün ikinci adayını birincinin önüne geçirebilir (1/4 + 0,3/3 > 1/3) ama üçüncüsünü geçiremez.
# Dalga 0 değerleri (60, 1:1) zayıf anahtar kelime eşleşmelerine vektörle aynı ağırlığı veriyordu.
RRF_K = 2
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 0.3
# Kod araması: soru kısa ve içinde ürün/hata kodu gibi bir ifade varsa ("RMA-4471", "ERR-7Q42") birebir eşleşme
# anlamsal benzerlikten güvenilirdir; anahtar kelime listesi bu ağırlıkla öne alınır. Uzun, doğal dildeki
# sorularda (içinde kod geçse bile) normal ağırlıklar geçerlidir.
CODE_KEYWORD_WEIGHT = 1.5
CODE_QUERY_MAX_WORDS = 3
# Kod: harf ve rakamı birlikte içeren, yalnızca harf/rakam ve - _ . / ayraçlarından oluşan kelime.
_CODE_TOKEN = re.compile(r"(?=.*\d)(?=.*[^\W\d_])[\w./-]+")


def is_code_query(text: str) -> bool:
    """Kısa ve kod benzeri (harf + rakam karışık) bir ifade içeren sorgu mu."""
    words = text.split()
    if not 0 < len(words) <= CODE_QUERY_MAX_WORDS:
        return False
    return any(_CODE_TOKEN.fullmatch(w.strip(".,;:!?()\"'«»")) for w in words)
KEYWORD_RANKER: KeywordRanker = "ts_rank_cd"

BM25_K1 = sparse.BM25_K1
BM25_B = sparse.BM25_B
BM25_AVG_LENGTH = sparse.AVG_LENGTH

# Belge filtresi: `document_ids` verildiğinde aday sorgularına eklenir.
_FILTER = "c.document_id = ANY(%(document_ids)s::uuid[])"

# Sorgudaki kelimelerin kökleri. Kelimeler tek tek işlenir ve iki dilden birinde durak kelime olan
# atılır: yoksa "ne", "bir", "ve" gibi Türkçe durak kelimeler İngilizce sözlükte sıradan kelime sayılır
# ("the", "and" de Türkçe sözlükte) ve neredeyse her parçayla eşleşir.
_TERMS_CTE = """terms AS (
    SELECT DISTINCT lex
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(query)s))) AS w,
         LATERAL unnest(tsvector_to_array(to_tsvector('turkish', w) || to_tsvector('english', w))) AS lex
    WHERE numnode(plainto_tsquery('turkish', w)) > 0
      AND numnode(plainto_tsquery('english', w)) > 0
)"""

# Kökleri VEYA ile bağla: doğal dildeki bir soruda tüm kelimelerin aynı parçada geçmesini beklemek
# fazla katı olur. Hiç kök kalmazsa tsq NULL olur, eşleşme çıkmaz.
_TSQUERY_CTE = "q AS (SELECT string_agg(quote_literal(lex), ' | ')::tsquery AS tsq FROM terms)"

# ts_rank_cd sorgusu dalga 0'daki haliyle korunur (taban çizgisi aynı kalsın diye): her kelimenin
# Türkçe ve İngilizce kökü ayrı ayrı VEYA'lanır; iki dilde aynı köke inen kelime sorguda iki kez geçer.
_KEYWORD_TS_RANK_SQL = """WITH q AS (
    SELECT string_agg(
        replace((plainto_tsquery('turkish', w) || plainto_tsquery('english', w))::text, '&', '|'),
        ' | '
    )::tsquery AS tsq
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(query)s))) AS w
    WHERE numnode(plainto_tsquery('turkish', w)) > 0
      AND numnode(plainto_tsquery('english', w)) > 0
)
-- score: ts_rank_cd (eşleşen köklerin sayısı ve yakınlığı; terimin ne kadar nadir olduğuna bakmaz).
SELECT c.id, ts_rank_cd(c.tsv, q.tsq) AS score
FROM chunks c, q
WHERE c.tsv @@ q.tsq{and_filter}
ORDER BY score DESC
LIMIT %(limit)s
"""

_KEYWORD_BM25_SQL = (
    "WITH "
    + _TERMS_CTE
    + ",\n"
    + _TSQUERY_CTE
    + """,
stats AS (SELECT count(*)::float8 AS n FROM chunks c{where}),
m AS (
    -- Eşleşen her (parça, kök) çifti: kökün parçadaki sayısı (tf) ve parçanın uzunluğu (dl).
    SELECT c.id, u.lexeme, cardinality(u.positions)::float8 AS tf, length(c.tsv)::float8 AS dl
    FROM chunks c
    CROSS JOIN q
    CROSS JOIN LATERAL unnest(c.tsv) AS u
    WHERE c.tsv @@ q.tsq{and_filter}
      AND u.lexeme IN (SELECT lex FROM terms)
),
df AS (SELECT lexeme, count(*)::float8 AS df FROM m GROUP BY lexeme)
-- score: BM25. Nadir kökler (kodlar, özel adlar) yüksek, her parçada geçen kökler ("kaç", "kadar")
-- düşük ağırlık alır; ts_rank_cd bu ayrımı yapmaz.
SELECT m.id,
       sum(
           ln(1 + (stats.n - df.df + 0.5) / (df.df + 0.5))
           * m.tf * (%(k1)s + 1) / (m.tf + %(k1)s * (1 - %(b)s + %(b)s * m.dl / %(avg_length)s))
       ) AS score
FROM m
JOIN df USING (lexeme)
CROSS JOIN stats
GROUP BY m.id
ORDER BY score DESC, m.id
LIMIT %(limit)s
"""
)

_TERMS_SQL = "WITH " + _TERMS_CTE + " SELECT lex FROM terms ORDER BY lex"

_CHUNKS_SQL = """
SELECT c.id, c.content, c.page, d.id AS document_id, d.filename
FROM chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.id = ANY(%s)
"""


@dataclass
class SearchQuery:
    """Aramada kullanılan bir sorgu. Sorgu genişletme açıkken birden çok olur."""

    text: str
    # original: kullanıcının (gerekirse yeniden yazılmış) sorusu, variant: LLM'in yeniden yazdığı biçim,
    # hyde: LLM'in yazdığı varsayımsal cevap.
    kind: str = "original"
    embedding: Sequence[float] | None = None
    # Bu sorgu vektör aramasında / anahtar kelime aramasında kullanılsın mı?
    vector: bool = True
    keyword: bool = True
    # Bu sorgunun listelerinin birleştirmedeki çarpanı (LLM'in ürettiği sorgular özgün sorudan az sayılabilir).
    weight: float = 1.0


@dataclass
class RankedList:
    """Tek bir aramanın sıralı aday listesi: (parça kimliği, ham puan), en iyiden kötüye."""

    source: str  # vector | keyword | native
    weight: float
    items: list[tuple[int, float]]


def uses_embedding(mode: str) -> bool:
    """Bu modda soru embedding'i gerekir mi? (`keyword` modunda embedding çağrısı atlanır.)"""
    return mode != "keyword"


def check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"Geçersiz arama modu: {mode!r} (geçerli: {', '.join(MODES)})")


def build_keyword_sql(ranker: str = KEYWORD_RANKER, filtered: bool = False) -> str:
    """Anahtar kelime aday sorgusu; `ranker` sıralama formülünü seçer."""
    if ranker == "ts_rank_cd":
        return _KEYWORD_TS_RANK_SQL.format(and_filter=f"\n  AND {_FILTER}" if filtered else "")
    if ranker == "bm25":
        return _KEYWORD_BM25_SQL.format(
            where=f" WHERE {_FILTER}" if filtered else "", and_filter=f"\n      AND {_FILTER}" if filtered else ""
        )
    raise ValueError(f"Geçersiz anahtar kelime sıralaması: {ranker!r} (geçerli: {', '.join(KEYWORD_RANKERS)})")


def fuse(lists: Sequence[RankedList], rrf_k: int = RRF_K) -> list[dict]:
    """Ağırlıklı RRF: her parçanın puanı, geçtiği listelerdeki `ağırlık / (rrf_k + sıra)` toplamıdır.

    Ağırlığı 0 olan listeler puana katılmaz ve tek başına sonuca parça sokmaz; yalnızca sıra ve ham puan
    bilgisini taşır (ör. Qdrant'ın kendi hibritinde yoğun ve seyrek listeler). Bir parça aynı kaynaktan
    birden çok listede geçiyorsa (çoklu sorgu) `*_rank` en iyi sırası, `*_score` en yüksek ham puanıdır.
    Sonuç puana göre azalan, eşitlikte kimliğe göre artan sıradadır.
    """
    merged: dict[int, dict] = {}
    scored: set[int] = set()
    for ranked in lists:
        rank_key, score_key = f"{ranked.source}_rank", f"{ranked.source}_score"
        for rank, (chunk_id, raw) in enumerate(ranked.items, start=1):
            item = merged.setdefault(
                chunk_id,
                {
                    "id": chunk_id,
                    "score": 0.0,
                    "vector_rank": None,
                    "keyword_rank": None,
                    "vector_score": None,
                    "keyword_score": None,
                },
            )
            if ranked.weight > 0:
                item["score"] += ranked.weight / (rrf_k + rank)
                scored.add(chunk_id)
            if ranked.source in ("vector", "keyword"):
                if item[rank_key] is None or rank < item[rank_key]:
                    item[rank_key] = rank
                if item[score_key] is None or raw > item[score_key]:
                    item[score_key] = float(raw)
    out = [item for chunk_id, item in merged.items() if chunk_id in scored]
    out.sort(key=lambda item: (-item["score"], item["id"]))
    return out


async def keyword_terms(query: str) -> list[str]:
    """Sorgunun anahtar kelime aramasında kullanılan kökleri (durak kelimeler atılmış)."""
    return [row["lex"] for row in await db.fetch_all(_TERMS_SQL, {"query": query})]


async def keyword_candidates(
    query: str,
    *,
    limit: int,
    document_ids: Sequence[UUID] | None = None,
    ranker: str = KEYWORD_RANKER,
) -> list[tuple[int, float]]:
    params: dict = {"query": query, "limit": limit}
    if ranker == "bm25":
        params.update(k1=BM25_K1, b=BM25_B, avg_length=BM25_AVG_LENGTH)
    if document_ids is not None:
        params["document_ids"] = [str(d) for d in document_ids]
    rows = await db.fetch_all(build_keyword_sql(ranker, filtered=document_ids is not None), params)
    return [(row["id"], float(row["score"])) for row in rows]


async def load_chunks(ids: Sequence[int]) -> dict[int, dict]:
    """Parça kimliklerinden metin ve belge bilgisi. Vektör deposunda kalmış ama silinmiş parçalar dönmez."""
    if not ids:
        return {}
    return {row["id"]: row for row in await db.fetch_all(_CHUNKS_SQL, (list(ids),))}


async def _collect_lists(
    queries: Sequence[SearchQuery],
    *,
    mode: str,
    candidates: int,
    document_ids: Sequence[UUID] | None,
    vector_weight: float,
    keyword_weight: float,
    keyword_ranker: str,
    code_boost: bool,
    store: vectorstores.VectorStore,
    native_hybrid: bool,
    ef_search: int | None,
) -> list[RankedList]:
    """Tüm sorgular için aday listelerini eşzamanlı toplar."""
    vector_queries = [q for q in queries if q.vector] if uses_embedding(mode) else []
    keyword_queries = [q for q in queries if q.keyword] if mode != "vector" else []
    # Tek listeli modlarda ağırlığın anlamı yoktur; puan o listedeki sıraya indirgenir.
    if mode != "hybrid":
        vector_weight = keyword_weight = 1.0

    async def vector_list(q: SearchQuery) -> list[RankedList]:
        hits = await store.search(q.embedding, limit=candidates, document_ids=document_ids, ef_search=ef_search)
        return [RankedList("vector", vector_weight * q.weight, [(h.id, h.score) for h in hits])]

    async def keyword_list(q: SearchQuery) -> list[RankedList]:
        items = await keyword_candidates(q.text, limit=candidates, document_ids=document_ids, ranker=keyword_ranker)
        weight = keyword_weight
        if code_boost and mode == "hybrid" and keyword_weight > 0 and is_code_query(q.text):
            weight = max(keyword_weight, CODE_KEYWORD_WEIGHT * vector_weight)
        return [RankedList("keyword", weight * q.weight, items)]

    async def native_lists(q: SearchQuery, sparse_text: str) -> list[RankedList]:
        vector = sparse.query_vector(await keyword_terms(sparse_text))
        result = await store.native_hybrid(
            q.embedding, vector, limit=candidates, document_ids=document_ids, ef_search=ef_search
        )
        return [
            RankedList("native", q.weight, [(h.id, h.score) for h in result.fused]),
            RankedList("vector", 0.0, [(h.id, h.score) for h in result.dense]),
            RankedList("keyword", 0.0, [(h.id, h.score) for h in result.sparse]),
        ]

    if mode == "hybrid" and native_hybrid:
        fallback_text = keyword_queries[0].text if keyword_queries else queries[0].text
        tasks = [native_lists(q, q.text if q.keyword else fallback_text) for q in vector_queries]
    else:
        tasks = [vector_list(q) for q in vector_queries] + [keyword_list(q) for q in keyword_queries]
    return [ranked for group in await asyncio.gather(*tasks) for ranked in group]


async def search(
    query: str | Sequence[SearchQuery],
    embedding: Sequence[float] | None = None,
    *,
    top_k: int,
    mode: str = "hybrid",
    candidates: int = CANDIDATES,
    document_ids: Sequence[UUID] | None = None,
    vector_weight: float = VECTOR_WEIGHT,
    keyword_weight: float = KEYWORD_WEIGHT,
    rrf_k: int = RRF_K,
    keyword_ranker: str = KEYWORD_RANKER,
    code_boost: bool = True,
    vector_store: str = vectorstores.FALLBACK,
    native_hybrid: bool = False,
    ef_search: int | None = None,
    info: dict | None = None,
) -> list[dict]:
    """En iyi `top_k` parçayı döndürür.

    `query` tek bir metin (o zaman `embedding` onun vektörüdür) ya da `SearchQuery` listesidir.
    Her satırda: id, content, page, document_id, filename, vector_rank, keyword_rank, vector_score,
    keyword_score, score. Kapalı olan aramanın sıra ve puanı None olur.
    `document_ids` None ise tüm belgelerde, liste ise yalnızca o belgelerde aranır (boş liste: sonuç yok).
    `native_hybrid`: mod `hybrid` iken birleştirmeyi vektör deposunun kendisi yapar (yalnızca Qdrant).
    Seçilen depo hata verirse arama pgvector ile tamamlanır. `info` verilirse kullanılan depo, varsa
    hata ve liste sayısı içine yazılır (ize gider).
    """
    check_mode(mode)
    queries = [SearchQuery(query, embedding=embedding)] if isinstance(query, str) else list(query)
    if uses_embedding(mode):
        if not any(q.vector for q in queries) or any(q.vector and q.embedding is None for q in queries):
            raise ValueError(f"{mode!r} modu için soru embedding'i gerekir")
    store = vectorstores.get(vector_store)
    if keyword_ranker not in KEYWORD_RANKERS:
        build_keyword_sql(keyword_ranker)
    if document_ids is not None and not document_ids:
        return []

    native = mode == "hybrid" and native_hybrid and store.supports_native_hybrid
    report: dict = {"requested": store.name, "used": store.name, "native_hybrid": native}
    if mode == "hybrid" and native_hybrid and not native:
        report["note"] = f"{store.name} kendi hibrit aramasını desteklemiyor; uygulama tarafında RRF kullanıldı"
    common = dict(
        mode=mode,
        candidates=candidates,
        document_ids=document_ids,
        vector_weight=vector_weight,
        keyword_weight=keyword_weight,
        keyword_ranker=keyword_ranker,
        code_boost=code_boost,
        ef_search=ef_search,
    )
    try:
        lists = await _collect_lists(queries, store=store, native_hybrid=native, **common)
    except VectorStoreError as exc:
        if store.name == vectorstores.FALLBACK:
            raise
        # İkinci depo kapalı ya da hatalı: arama doğruluk kaynağı olan pgvector ile sürer.
        report.update(used=vectorstores.FALLBACK, native_hybrid=False, error=str(exc))
        lists = await _collect_lists(
            queries, store=vectorstores.get(vectorstores.FALLBACK), native_hybrid=False, **common
        )
    report["lists"] = len(lists)
    if code_boost and mode == "hybrid" and not native and any(q.keyword and is_code_query(q.text) for q in queries):
        report["code_boost"] = True
    if info is not None:
        info.update(report)

    fused = fuse(lists, rrf_k)
    # Depoda kalmış ama PostgreSQL'den silinmiş parçalar düşebilir; bu yüzden biraz fazlası okunur.
    wanted = fused[: top_k + 10]
    chunks = await load_chunks([item["id"] for item in wanted])
    hits = []
    for item in wanted:
        chunk = chunks.get(item["id"])
        if chunk is not None:
            hits.append({**chunk, **{k: v for k, v in item.items() if k != "id"}})
    return hits[:top_k]
