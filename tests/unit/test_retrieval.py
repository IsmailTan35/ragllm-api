"""Arama sorgusunun moda göre kurulması; sorgu çalıştırılmaz."""

import asyncio

import pytest

from app import db
from app.rag import retrieval
from app.rag.retrieval import build_sql


def test_modes():
    assert retrieval.MODES == ("hybrid", "vector", "keyword")


def test_hybrid_uses_both_searches():
    sql = build_sql("hybrid")
    assert "%(embedding)s::vector" in sql
    assert "ts_rank_cd" in sql
    assert "%(query)s" in sql
    assert "WHERE false" not in sql


def test_vector_mode_has_no_keyword_search():
    sql = build_sql("vector")
    assert "%(embedding)s::vector" in sql
    assert "ts_rank_cd" not in sql
    assert "%(query)s" not in sql
    assert "kw AS (SELECT NULL::bigint AS id" in sql


def test_keyword_mode_needs_no_embedding():
    sql = build_sql("keyword")
    assert "%(embedding)s" not in sql
    assert "ts_rank_cd" in sql
    assert "vec AS (SELECT NULL::bigint AS id" in sql
    assert retrieval.uses_embedding("keyword") is False
    assert retrieval.uses_embedding("vector") is True
    assert retrieval.uses_embedding("hybrid") is True


@pytest.mark.parametrize("mode", retrieval.MODES)
def test_every_mode_returns_same_columns(mode):
    sql = build_sql(mode)
    for column in ("vector_rank", "keyword_rank", "vector_score", "keyword_score", "AS score", "d.filename"):
        assert column in sql
    assert sql.startswith("WITH ")
    assert sql.rstrip().endswith("LIMIT %(top_k)s")


@pytest.mark.parametrize(("mode", "count"), [("hybrid", 2), ("vector", 1), ("keyword", 1)])
def test_document_filter_is_applied_to_every_candidate_query(mode, count):
    assert "%(document_ids)s" not in build_sql(mode)
    assert build_sql(mode, filtered=True).count("%(document_ids)s::uuid[]") == count


def test_invalid_mode():
    with pytest.raises(ValueError, match="Geçersiz arama modu"):
        build_sql("fuzzy")


def test_sql_has_no_bare_percent_signs():
    # psycopg parametreli sorguda yalın '%' hata verir; yalnızca %(ad)s yer tutucuları olmalı.
    import re

    for mode in retrieval.MODES:
        sql = build_sql(mode, filtered=True)
        assert re.sub(r"%\(\w+\)s", "", sql).count("%") == 0


def test_search_requires_embedding_for_vector_modes():
    with pytest.raises(ValueError, match="embedding"):
        asyncio.run(retrieval.search("soru", None, top_k=3, mode="vector"))


def test_search_with_empty_document_filter_returns_nothing_without_query():
    # Veritabanı havuzu açık değil; boş filtre sorgu atmadan boş liste döndürmeli.
    assert db.pool is None
    assert asyncio.run(retrieval.search("soru", None, top_k=3, mode="keyword", document_ids=[])) == []


def test_vector_literal():
    assert db.vector_literal([0.1, -2, 3.14159265358979]) == "[0.1,-2,3.141593]"
    assert db.vector_literal([]) == "[]"
