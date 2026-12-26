"""Building search queries by mode and ranking formula; no query is executed.

For fusion (RRF), the store interface and the stages see test_retrieval_*.py.
"""

import asyncio
import re

import pytest

from app import db
from app.rag import retrieval
from app.rag.retrieval import build_keyword_sql
from app.vectorstores import pgvector


def test_modes():
    assert retrieval.MODES == ("hybrid", "vector", "keyword")
    assert retrieval.KEYWORD_RANKERS == ("ts_rank_cd", "bm25")


def test_uses_embedding():
    assert retrieval.uses_embedding("keyword") is False
    assert retrieval.uses_embedding("vector") is True
    assert retrieval.uses_embedding("hybrid") is True


def test_vector_sql():
    sql = pgvector.build_sql()
    assert "%(embedding)s::vector" in sql
    assert "<=>" in sql and "LIMIT %(limit)s" in sql
    assert "ts_rank_cd" not in sql and "%(query)s" not in sql


def test_ts_rank_keyword_sql_needs_no_embedding():
    sql = build_keyword_sql("ts_rank_cd")
    assert "%(embedding)s" not in sql
    assert "ts_rank_cd" in sql and "%(query)s" in sql
    # Those that are not stop words in either language remain.
    assert sql.count("numnode(plainto_tsquery(") == 2


def test_bm25_keyword_sql():
    sql = build_keyword_sql("bm25")
    assert "ts_rank_cd(" not in sql
    for param in ("%(query)s", "%(k1)s", "%(b)s", "%(avg_length)s", "%(limit)s"):
        assert param in sql
    # IDF: a rare stem gets a high weight.
    assert "ln(1 + (stats.n - df.df + 0.5) / (df.df + 0.5))" in sql


@pytest.mark.parametrize("ranker", retrieval.KEYWORD_RANKERS)
def test_keyword_sql_shape(ranker):
    sql = build_keyword_sql(ranker)
    assert sql.startswith("WITH ")
    assert sql.rstrip().endswith("LIMIT %(limit)s")
    assert "c.tsv @@ q.tsq" in sql


@pytest.mark.parametrize(("sql_for", "count"), [
    (lambda filtered: pgvector.build_sql(filtered), 1),
    (lambda filtered: build_keyword_sql("ts_rank_cd", filtered), 1),
    # In BM25 both the candidate query and the document count (IDF) are filtered.
    (lambda filtered: build_keyword_sql("bm25", filtered), 2),
])
def test_document_filter_is_applied_to_every_candidate_query(sql_for, count):
    assert "%(document_ids)s" not in sql_for(False)
    assert sql_for(True).count("%(document_ids)s::uuid[]") == count


def test_invalid_mode():
    with pytest.raises(ValueError, match="Geçersiz arama modu"):
        asyncio.run(retrieval.search("soru", [0.1], top_k=3, mode="fuzzy"))


def test_invalid_keyword_ranker():
    with pytest.raises(ValueError, match="Geçersiz anahtar kelime sıralaması"):
        build_keyword_sql("tfidf")
    with pytest.raises(ValueError, match="Geçersiz anahtar kelime sıralaması"):
        asyncio.run(retrieval.search("soru", None, top_k=3, mode="keyword", keyword_ranker="tfidf"))


def test_invalid_vector_store():
    with pytest.raises(ValueError, match="Geçersiz vektör deposu"):
        asyncio.run(retrieval.search("soru", [0.1], top_k=3, mode="vector", vector_store="faiss"))


def test_sql_has_no_bare_percent_signs():
    # A bare '%' raises an error in a psycopg parameterized query; only %(name)s and %s placeholders may be present.
    sqls = [pgvector.build_sql(True), retrieval._TERMS_SQL, retrieval._CHUNKS_SQL]
    sqls += [build_keyword_sql(ranker, filtered=True) for ranker in retrieval.KEYWORD_RANKERS]
    for sql in sqls:
        assert re.sub(r"%\(\w+\)s|%s", "", sql).count("%") == 0


def test_search_requires_embedding_for_vector_modes():
    with pytest.raises(ValueError, match="embedding"):
        asyncio.run(retrieval.search("soru", None, top_k=3, mode="vector"))
    with pytest.raises(ValueError, match="embedding"):
        asyncio.run(retrieval.search([retrieval.SearchQuery("soru")], top_k=3, mode="hybrid"))


def test_search_with_empty_document_filter_returns_nothing_without_query():
    # The database pool is not open; an empty filter must return an empty list without running a query.
    assert db.pool is None
    assert asyncio.run(retrieval.search("soru", None, top_k=3, mode="keyword", document_ids=[])) == []


def test_vector_literal():
    assert db.vector_literal([0.1, -2, 3.14159265358979]) == "[0.1,-2,3.141593]"
    assert db.vector_literal([]) == "[]"
