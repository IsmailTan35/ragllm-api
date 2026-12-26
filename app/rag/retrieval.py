"""Chunk search: vector similarity, keyword search, or the two fused with weighted RRF.

Flow (`search`):
1. Candidate lists are fetched for each query: the vector list from the selected vector store
   (`app.vectorstores`), the keyword list from PostgreSQL full-text search. With query expansion on there
   are several queries and therefore several lists.
2. The lists are merged with `fuse` (weighted Reciprocal Rank Fusion, pure Python).
3. The text and document info of the selected chunks are read from PostgreSQL.

This module does not produce embeddings; the caller supplies the query vectors (see `app.rag.pipeline`).
That way embedding time and search time can be measured separately.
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

# The defaults were chosen by measurement (see docs/retrieval-experiments.md).
# This many candidates are taken from each search, then they are merged and the best TOP_K are selected.
CANDIDATES = 30
# RRF constant. A small value favours the top ranks of the lists: with 2 and a weight of 0.3, the first item of
# the keyword list can lift the vector's second candidate above the first (1/4 + 0.3/3 > 1/3) but not the third.
# The wave 0 values (60, 1:1) gave weak keyword matches the same weight as the vector.
RRF_K = 2
VECTOR_WEIGHT = 1.0
KEYWORD_WEIGHT = 0.3
# Code search: if the question is short and contains something like a product/error code ("RMA-4471", "ERR-7Q42"),
# an exact match is more reliable than semantic similarity; the keyword list is favoured with this weight. For
# long natural-language questions (even if they contain a code) the normal weights apply.
CODE_KEYWORD_WEIGHT = 1.5
CODE_QUERY_MAX_WORDS = 3
# Code: a word that contains both a letter and a digit and consists only of letters/digits and the - _ . / separators.
_CODE_TOKEN = re.compile(r"(?=.*\d)(?=.*[^\W\d_])[\w./-]+")


def is_code_query(text: str) -> bool:
    """Is this a short query that contains a code-like (mixed letters + digits) expression."""
    words = text.split()
    if not 0 < len(words) <= CODE_QUERY_MAX_WORDS:
        return False
    return any(_CODE_TOKEN.fullmatch(w.strip(".,;:!?()\"'«»")) for w in words)
KEYWORD_RANKER: KeywordRanker = "ts_rank_cd"

BM25_K1 = sparse.BM25_K1
BM25_B = sparse.BM25_B
BM25_AVG_LENGTH = sparse.AVG_LENGTH

# Document filter: added to the candidate queries when `document_ids` is given.
_FILTER = "c.document_id = ANY(%(document_ids)s::uuid[])"

# Stems of the words in the query. Words are processed one by one and any that is a stop word in either
# language is dropped: otherwise Turkish stop words such as "ne", "bir", "ve" count as ordinary words in
# the English dictionary (and "the", "and" in the Turkish one) and match almost every chunk.
_TERMS_CTE = """terms AS (
    SELECT DISTINCT lex
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(query)s))) AS w,
         LATERAL unnest(tsvector_to_array(to_tsvector('turkish', w) || to_tsvector('english', w))) AS lex
    WHERE numnode(plainto_tsquery('turkish', w)) > 0
      AND numnode(plainto_tsquery('english', w)) > 0
)"""

# Join the stems with OR: for a natural-language question, expecting every word to occur in the same chunk
# is too strict. If no stem is left, tsq becomes NULL and nothing matches.
_TSQUERY_CTE = "q AS (SELECT string_agg(quote_literal(lex), ' | ')::tsquery AS tsq FROM terms)"

# The ts_rank_cd query is kept as it was in wave 0 (so the baseline stays the same): the Turkish and English
# stem of each word are ORed separately; a word that reduces to the same stem in both languages occurs twice.
_KEYWORD_TS_RANK_SQL = """WITH q AS (
    SELECT string_agg(
        replace((plainto_tsquery('turkish', w) || plainto_tsquery('english', w))::text, '&', '|'),
        ' | '
    )::tsquery AS tsq
    FROM unnest(tsvector_to_array(to_tsvector('simple', %(query)s))) AS w
    WHERE numnode(plainto_tsquery('turkish', w)) > 0
      AND numnode(plainto_tsquery('english', w)) > 0
)
-- score: ts_rank_cd (count and proximity of the matching stems; ignores how rare a term is).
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
    -- Each matching (chunk, stem) pair: the stem's count in the chunk (tf) and the chunk's length (dl).
    SELECT c.id, u.lexeme, cardinality(u.positions)::float8 AS tf, length(c.tsv)::float8 AS dl
    FROM chunks c
    CROSS JOIN q
    CROSS JOIN LATERAL unnest(c.tsv) AS u
    WHERE c.tsv @@ q.tsq{and_filter}
      AND u.lexeme IN (SELECT lex FROM terms)
),
df AS (SELECT lexeme, count(*)::float8 AS df FROM m GROUP BY lexeme)
-- score: BM25. Rare stems (codes, proper names) get a high weight, stems that occur in every chunk
-- ("kaç", "kadar") a low one; ts_rank_cd does not make this distinction.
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
    """A query used in the search. There are several when query expansion is on."""

    text: str
    # original: the user's question (rewritten if needed), variant: a form rewritten by the LLM,
    # hyde: the hypothetical answer written by the LLM.
    kind: str = "original"
    embedding: Sequence[float] | None = None
    # Should this query be used in the vector search / the keyword search?
    vector: bool = True
    keyword: bool = True
    # Multiplier of this query's lists in the fusion (LLM-generated queries may count less than the original).
    weight: float = 1.0


@dataclass
class RankedList:
    """Ranked candidate list of a single search: (chunk id, raw score), best to worst."""

    source: str  # vector | keyword | native
    weight: float
    items: list[tuple[int, float]]


def uses_embedding(mode: str) -> bool:
    """Does this mode need the question embedding? (In `keyword` mode the embedding call is skipped.)"""
    return mode != "keyword"


def check_mode(mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"Geçersiz arama modu: {mode!r} (geçerli: {', '.join(MODES)})")


def build_keyword_sql(ranker: str = KEYWORD_RANKER, filtered: bool = False) -> str:
    """Keyword candidate query; `ranker` selects the ranking formula."""
    if ranker == "ts_rank_cd":
        return _KEYWORD_TS_RANK_SQL.format(and_filter=f"\n  AND {_FILTER}" if filtered else "")
    if ranker == "bm25":
        return _KEYWORD_BM25_SQL.format(
            where=f" WHERE {_FILTER}" if filtered else "", and_filter=f"\n      AND {_FILTER}" if filtered else ""
        )
    raise ValueError(f"Geçersiz anahtar kelime sıralaması: {ranker!r} (geçerli: {', '.join(KEYWORD_RANKERS)})")


def fuse(lists: Sequence[RankedList], rrf_k: int = RRF_K) -> list[dict]:
    """Weighted RRF: each chunk's score is the sum of `weight / (rrf_k + rank)` over the lists it appears in.

    Lists with weight 0 do not contribute to the score and cannot bring a chunk into the result on their own;
    they only carry rank and raw score info (e.g. the dense and sparse lists in Qdrant's own hybrid). If a
    chunk appears in several lists from the same source (multi-query), `*_rank` is its best rank and `*_score`
    its highest raw score. The result is ordered by score descending, ties by id ascending.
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
    """The stems of the query used in the keyword search (stop words removed)."""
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
    """Text and document info from chunk ids. Chunks left in the vector store but deleted are not returned."""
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
    """Collects the candidate lists for all queries concurrently."""
    vector_queries = [q for q in queries if q.vector] if uses_embedding(mode) else []
    keyword_queries = [q for q in queries if q.keyword] if mode != "vector" else []
    # In single-list modes the weight is meaningless; the score reduces to the rank in that list.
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
    """Returns the best `top_k` chunks.

    `query` is a single text (then `embedding` is its vector) or a list of `SearchQuery`.
    Each row has: id, content, page, document_id, filename, vector_rank, keyword_rank, vector_score,
    keyword_score, score. The rank and score of a search that is off are None.
    If `document_ids` is None all documents are searched, if a list only those documents (empty list: no results).
    `native_hybrid`: with mode `hybrid`, the vector store does the fusion itself (Qdrant only).
    If the selected store fails, the search is completed with pgvector. If `info` is given, the store used,
    the error if any and the number of lists are written into it (goes to the trace).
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
        # The second store is down or failing: the search continues with pgvector, the source of truth.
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
    # Chunks left in the store but deleted from PostgreSQL may drop out; that is why a few extra are read.
    wanted = fused[: top_k + 10]
    chunks = await load_chunks([item["id"] for item in wanted])
    hits = []
    for item in wanted:
        chunk = chunks.get(item["id"])
        if chunk is not None:
            hits.append({**chunk, **{k: v for k, v in item.items() if k != "id"}})
    return hits[:top_k]
