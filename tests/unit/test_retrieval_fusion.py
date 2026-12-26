"""Ağırlıklı RRF (`retrieval.fuse`) ve aramanın listeleri birleştirmesi. Veritabanı ve ağ gerektirmez."""

import asyncio
from uuid import uuid4

import pytest

from app import vectorstores
from app.rag import retrieval
from app.rag.retrieval import RankedList, SearchQuery, fuse
from app.vectorstores import NativeHybridResult, VectorHit, VectorStore, VectorStoreError

# ---------------------------------------------------------------- fuse


def test_single_list_score_is_reciprocal_rank():
    out = fuse([RankedList("vector", 1.0, [(7, 0.9), (3, 0.5)])], rrf_k=60)
    assert [item["id"] for item in out] == [7, 3]
    assert out[0]["score"] == pytest.approx(1 / 61)
    assert out[1]["score"] == pytest.approx(1 / 62)
    assert out[0] == {
        "id": 7, "score": pytest.approx(1 / 61), "vector_rank": 1, "keyword_rank": None,
        "vector_score": 0.9, "keyword_score": None,
    }


def test_unweighted_rrf_matches_wave0_formula():
    # Dalga 0: 1/(60+sıra) toplamı; iki listede de olan parça öne geçer.
    vec = RankedList("vector", 1.0, [(1, 0.9), (2, 0.8), (3, 0.7)])
    kw = RankedList("keyword", 1.0, [(3, 2.0), (4, 1.0)])
    out = fuse([vec, kw], rrf_k=60)
    assert [item["id"] for item in out] == [3, 1, 2, 4]
    assert out[0]["score"] == pytest.approx(1 / 63 + 1 / 61)
    assert (out[0]["vector_rank"], out[0]["keyword_rank"]) == (3, 1)
    assert (out[0]["vector_score"], out[0]["keyword_score"]) == (0.7, 2.0)
    assert (out[3]["vector_rank"], out[3]["keyword_rank"]) == (None, 2)


def test_weights_scale_each_list():
    vec = RankedList("vector", 1.0, [(1, 0.9), (2, 0.8)])
    kw = RankedList("keyword", 0.5, [(2, 3.0)])
    out = fuse([vec, kw], rrf_k=10)
    by_id = {item["id"]: item["score"] for item in out}
    assert by_id[1] == pytest.approx(1 / 11)
    assert by_id[2] == pytest.approx(1 / 12 + 0.5 / 11)


def test_keyword_weight_decides_who_wins():
    # Vektörün birincisi yalnızca vektörde, üçüncüsü anahtar kelimede birinci.
    def top(keyword_weight, rrf_k):
        vec = RankedList("vector", 1.0, [(1, 0.9), (2, 0.8), (3, 0.7)])
        kw = RankedList("keyword", keyword_weight, [(3, 1.0)])
        return fuse([vec, kw], rrf_k)[0]["id"]

    # Eşit ağırlık ve k=60: zayıf da olsa iki listede geçen parça kazanır (dalga 0'daki sorun).
    assert top(1.0, 60) == 3
    assert top(0.3, 60) == 3
    # Küçük k ve düşük ağırlık: vektörün birincisi yerinde kalır.
    assert top(0.3, 2) == 1


def test_default_weights_let_keyword_break_ties_between_top_two_only():
    k, w = retrieval.RRF_K, retrieval.KEYWORD_WEIGHT
    vec = RankedList("vector", retrieval.VECTOR_WEIGHT, [(1, 0.9), (2, 0.8), (3, 0.7)])
    # Anahtar kelime birincisi vektörün ikincisiyse öne geçer...
    assert fuse([vec, RankedList("keyword", w, [(2, 1.0)])], k)[0]["id"] == 2
    # ...üçüncüsüyse geçemez.
    assert fuse([vec, RankedList("keyword", w, [(3, 1.0)])], k)[0]["id"] == 1
    # Yalnızca anahtar kelimede bulunan parça vektörün birincisini geçemez.
    assert fuse([vec, RankedList("keyword", w, [(9, 1.0)])], k)[0]["id"] == 1


def test_ties_are_broken_by_id():
    out = fuse([RankedList("vector", 1.0, [(5, 0.5)]), RankedList("keyword", 1.0, [(2, 0.5)])], rrf_k=60)
    assert [item["id"] for item in out] == [2, 5]


def test_multiple_lists_from_same_source_keep_best_rank_and_score():
    # Çoklu sorgu: aynı parça iki vektör listesinde; puanlar toplanır, sıra en iyisi olur.
    a = RankedList("vector", 1.0, [(1, 0.6), (2, 0.5)])
    b = RankedList("vector", 1.0, [(2, 0.9), (3, 0.4)])
    out = fuse([a, b], rrf_k=60)
    assert out[0]["id"] == 2
    assert out[0]["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert (out[0]["vector_rank"], out[0]["vector_score"]) == (1, 0.9)


def test_zero_weight_lists_only_annotate():
    native = RankedList("native", 1.0, [(2, 0.5), (1, 0.4)])
    dense = RankedList("vector", 0.0, [(1, 0.9), (2, 0.8), (7, 0.1)])
    sparse = RankedList("keyword", 0.0, [(2, 4.2)])
    out = fuse([native, dense, sparse], rrf_k=60)
    # 7 yalnızca ağırlıksız listede: sonuca girmez. Sıra birleşik listeden gelir.
    assert [item["id"] for item in out] == [2, 1]
    assert (out[0]["vector_rank"], out[0]["keyword_rank"], out[0]["keyword_score"]) == (2, 1, 4.2)
    assert out[0]["score"] == pytest.approx(1 / 61)


def test_empty_lists():
    assert fuse([]) == []
    assert fuse([RankedList("vector", 1.0, [])]) == []


# ---------------------------------------------------------------- search (sahte depo ve sahte veritabanı)

DOC = uuid4()


class FakeStore(VectorStore):
    name = "qdrant"
    supports_native_hybrid = True

    def __init__(self, results=None, fail=False):
        self.results = results or {}
        self.fail = fail
        self.calls = []

    async def search(self, embedding, *, limit, document_ids=None, ef_search=None):
        self.calls.append(("search", tuple(embedding), limit, document_ids, ef_search))
        if self.fail:
            raise VectorStoreError("bağlantı yok")
        return [VectorHit(i, s) for i, s in self.results.get(tuple(embedding), [])][:limit]

    async def native_hybrid(self, embedding, sparse, *, limit, document_ids=None, ef_search=None):
        self.calls.append(("native", tuple(embedding), sparse, limit))
        if self.fail:
            raise VectorStoreError("bağlantı yok")
        return NativeHybridResult(
            fused=[VectorHit(2, 0.5), VectorHit(1, 0.3)],
            dense=[VectorHit(1, 0.9), VectorHit(2, 0.8)],
            sparse=[VectorHit(2, 6.0)],
        )

    async def status(self):
        return {"name": self.name, "available": not self.fail}


@pytest.fixture
def world(monkeypatch):
    """Sahte depolar, anahtar kelime araması ve parça tablosu."""
    state = {
        "keyword": {"soru": [(3, 2.0), (1, 1.0)], "question": [(4, 5.0)]},
        "keyword_calls": [],
        "existing": {1, 2, 3, 4, 5},
    }
    pg = FakeStore({(1.0,): [(1, 0.9), (2, 0.8), (3, 0.7)], (2.0,): [(5, 0.95), (1, 0.6)]})
    pg.name, pg.supports_native_hybrid = "pgvector", False
    qd = FakeStore({(1.0,): [(2, 0.99), (1, 0.5)]})
    state.update(pgvector=pg, qdrant=qd)

    async def keyword_candidates(query, *, limit, document_ids=None, ranker="ts_rank_cd"):
        state["keyword_calls"].append((query, limit, document_ids, ranker))
        return state["keyword"].get(query, [])[:limit]

    async def load_chunks(ids):
        return {
            i: {"id": i, "content": f"parça {i}", "page": None, "document_id": DOC, "filename": "a.md"}
            for i in ids
            if i in state["existing"]
        }

    async def keyword_terms(query):
        return query.split()

    monkeypatch.setitem(vectorstores.STORES, "pgvector", pg)
    monkeypatch.setitem(vectorstores.STORES, "qdrant", qd)
    monkeypatch.setattr(retrieval, "keyword_candidates", keyword_candidates)
    monkeypatch.setattr(retrieval, "load_chunks", load_chunks)
    monkeypatch.setattr(retrieval, "keyword_terms", keyword_terms)
    return state


def run(*args, **kwargs):
    return asyncio.run(retrieval.search(*args, **kwargs))


def test_hybrid_returns_legacy_columns(world):
    hits = run("soru", [1.0], top_k=2, rrf_k=60, vector_weight=1, keyword_weight=1)
    # 1: vektörde 1., anahtar kelimede 2. (1/61 + 1/62); 3: vektörde 3., anahtar kelimede 1. (1/63 + 1/61).
    assert [h["id"] for h in hits] == [1, 3]
    assert set(hits[0]) == {
        "id", "content", "page", "document_id", "filename",
        "vector_rank", "keyword_rank", "vector_score", "keyword_score", "score",
    }
    assert hits[0]["content"] == "parça 1" and hits[0]["filename"] == "a.md"
    assert (hits[1]["vector_rank"], hits[1]["keyword_rank"]) == (3, 1)
    assert hits[0]["score"] == pytest.approx(1 / 61 + 1 / 62)


def test_default_weights_keep_vector_winner(world):
    hits = run("soru", [1.0], top_k=3)
    # 3, anahtar kelimede birinci olduğu için vektörün ikincisini geçer ama birincisini geçemez.
    assert [h["id"] for h in hits] == [1, 3, 2]


def test_vector_mode_skips_keyword_and_ignores_weights(world):
    hits = run("soru", [1.0], top_k=5, mode="vector", vector_weight=0, rrf_k=60)
    assert world["keyword_calls"] == []
    assert [h["id"] for h in hits] == [1, 2, 3]
    assert hits[0]["score"] == pytest.approx(1 / 61)
    assert all(h["keyword_rank"] is None and h["keyword_score"] is None for h in hits)


def test_keyword_mode_skips_vector_store(world):
    hits = run("soru", None, top_k=5, mode="keyword", keyword_ranker="bm25", candidates=7)
    assert world["pgvector"].calls == []
    assert world["keyword_calls"] == [("soru", 7, None, "bm25")]
    assert [h["id"] for h in hits] == [3, 1]
    assert all(h["vector_rank"] is None for h in hits)


def test_options_reach_store(world):
    run("soru", [1.0], top_k=1, mode="vector", candidates=9, document_ids=[DOC], ef_search=77)
    assert world["pgvector"].calls == [("search", (1.0,), 9, [DOC], 77)]


def test_multiple_queries_are_fused(world):
    queries = [SearchQuery("soru", embedding=[1.0]), SearchQuery("question", kind="variant", embedding=[2.0])]
    info = {}
    hits = run(queries, top_k=5, rrf_k=60, vector_weight=1, keyword_weight=1, info=info)
    # 1: iki vektör listesinde ve bir anahtar kelime listesinde.
    assert hits[0]["id"] == 1
    assert {h["id"] for h in hits} == {1, 2, 3, 4, 5}
    assert info == {"requested": "pgvector", "used": "pgvector", "native_hybrid": False, "lists": 4}
    assert [call[0] for call in world["keyword_calls"]] == ["soru", "question"]


def test_hyde_style_queries_split_vector_and_keyword(world):
    queries = [
        SearchQuery("soru", embedding=None, vector=False),
        SearchQuery("varsayımsal cevap", kind="hyde", embedding=[2.0], keyword=False),
    ]
    hits = run(queries, top_k=5)
    assert [call[1] for call in world["pgvector"].calls] == [(2.0,)]
    assert [call[0] for call in world["keyword_calls"]] == ["soru"]
    assert hits[0]["id"] == 5


def test_second_store_is_used_when_selected(world):
    info = {}
    hits = run("soru", [1.0], top_k=2, mode="vector", vector_store="qdrant", info=info)
    assert [h["id"] for h in hits] == [2, 1]
    assert world["pgvector"].calls == []
    assert info["used"] == "qdrant"


def test_store_failure_falls_back_to_pgvector(world):
    world["qdrant"].fail = True
    info = {}
    hits = run("soru", [1.0], top_k=2, mode="vector", vector_store="qdrant", info=info)
    assert [h["id"] for h in hits] == [1, 2]
    assert info["requested"] == "qdrant" and info["used"] == "pgvector"
    assert "bağlantı yok" in info["error"]


def test_fallback_store_failure_is_raised(world):
    world["pgvector"].fail = True
    with pytest.raises(VectorStoreError):
        run("soru", [1.0], top_k=2, mode="vector")


def test_native_hybrid_uses_store_fusion(world):
    info = {}
    hits = run("soru kelime", [1.0], top_k=5, vector_store="qdrant", native_hybrid=True, info=info)
    assert world["keyword_calls"] == []
    assert [h["id"] for h in hits] == [2, 1]
    assert (hits[0]["vector_rank"], hits[0]["keyword_rank"], hits[0]["keyword_score"]) == (2, 1, 6.0)
    assert info["native_hybrid"] is True
    kind, _, sparse, _ = world["qdrant"].calls[0]
    assert kind == "native" and len(sparse.indices) == 2


def test_native_hybrid_on_unsupported_store_uses_app_side_rrf(world):
    info = {}
    hits = run("soru", [1.0], top_k=5, native_hybrid=True, info=info)
    assert info["native_hybrid"] is False and "desteklemiyor" in info["note"]
    assert len(world["keyword_calls"]) == 1 and hits


def test_native_hybrid_failure_falls_back(world):
    world["qdrant"].fail = True
    info = {}
    hits = run("soru", [1.0], top_k=3, vector_store="qdrant", native_hybrid=True, info=info)
    assert info["used"] == "pgvector" and info["native_hybrid"] is False
    assert [h["id"] for h in hits] == [1, 3, 2]
    assert len(world["keyword_calls"]) == 1


def test_chunks_deleted_from_postgres_are_dropped(world):
    world["existing"].discard(1)
    hits = run("soru", [1.0], top_k=2, mode="vector")
    assert [h["id"] for h in hits] == [2, 3]


def test_top_k_limits_result(world):
    assert len(run("soru", [1.0], top_k=1)) == 1
