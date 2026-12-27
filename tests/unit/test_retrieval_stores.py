"""Vector store interface, Qdrant request bodies, sparse vectors and sync plan. Needs no network."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from app import vectorstores
from app.vectorstores import SparseVector, VectorHit, VectorStore, VectorStoreError, pgvector, qdrant, sparse, sync

DOC = uuid4()

# ---------------------------------------------------------------- interface and registry


def test_registry():
    assert vectorstores.NAMES == ("pgvector", "qdrant")
    assert set(vectorstores.STORES) == set(vectorstores.NAMES)
    assert vectorstores.FALLBACK == "pgvector"
    for name in vectorstores.NAMES:
        store = vectorstores.get(name)
        assert isinstance(store, VectorStore) and store.name == name
    assert vectorstores.get("pgvector").supports_native_hybrid is False
    assert vectorstores.get("qdrant").supports_native_hybrid is True
    with pytest.raises(ValueError, match="Invalid vector store"):
        vectorstores.get("faiss")


def test_interface_requires_search_and_status():
    class Incomplete(VectorStore):
        name = "eksik"

    with pytest.raises(TypeError):
        Incomplete()


def test_native_hybrid_is_optional():
    class Minimal(VectorStore):
        name = "küçük"

        async def search(self, embedding, *, limit, document_ids=None, ef_search=None):
            return [VectorHit(1, 0.5)]

        async def status(self):
            return {"name": self.name, "available": True}

    store = Minimal()
    assert asyncio.run(store.search([0.1], limit=1)) == [VectorHit(1, 0.5)]
    with pytest.raises(VectorStoreError, match="does not support"):
        asyncio.run(store.native_hybrid([0.1], SparseVector([], []), limit=1))


# ---------------------------------------------------------------- pgvector


def test_pgvector_reloptions():
    assert pgvector.parse_reloptions(["m=8", "ef_construction=32"]) == {"m": 8, "ef_construction": 32}
    assert pgvector.parse_reloptions(None) == {}
    assert pgvector.parse_reloptions(["fillfactor=90", "bozuk"]) == {"fillfactor": 90}


# ---------------------------------------------------------------- Qdrant request bodies


def test_collection_config():
    config = qdrant.collection_config(1024, 16, 100)
    assert config["vectors"]["dense"] == {
        "size": 1024, "distance": "Cosine", "hnsw_config": {"m": 16, "ef_construct": 100},
    }
    # Qdrant applies the IDF; the document-side BM25 weights come from us.
    assert config["sparse_vectors"] == {"sparse": {"modifier": "idf"}}


def test_filter():
    assert qdrant.build_filter(None) is None
    assert qdrant.build_filter([DOC]) == {"must": [{"key": "document_id", "match": {"any": [str(DOC)]}}]}


def test_point():
    point = qdrant.build_point(42, DOC, [0.1, 0.2], SparseVector([3, 9], [1.5, 0.5]))
    assert point == {
        "id": 42,
        "vector": {"dense": [0.1, 0.2], "sparse": {"indices": [3, 9], "values": [1.5, 0.5]}},
        "payload": {"document_id": str(DOC)},
    }
    json.dumps(point)


def test_dense_query():
    assert qdrant.build_dense_query([0.1], 5, None, None) == {
        "query": [0.1], "using": "dense", "limit": 5, "with_payload": False,
    }
    body = qdrant.build_dense_query([0.1], 5, [DOC], 128)
    assert body["filter"]["must"][0]["match"]["any"] == [str(DOC)]
    assert body["params"] == {"hnsw_ef": 128}


def test_hybrid_query_prefetches_dense_and_sparse_with_rrf():
    body = qdrant.build_hybrid_query([0.1], SparseVector([7], [1.0]), 30, [DOC], None)
    assert body["query"] == {"fusion": "rrf"} and body["limit"] == 30
    dense, lexical = body["prefetch"]
    assert dense["using"] == "dense" and dense["query"] == [0.1]
    assert lexical["using"] == "sparse" and lexical["query"] == {"indices": [7], "values": [1.0]}
    # The document filter is applied to both prefetches.
    assert all(p["filter"]["must"][0]["key"] == "document_id" for p in body["prefetch"])


def _store_with(handler, monkeypatch) -> qdrant.QdrantStore:
    client = httpx.AsyncClient(base_url="http://qdrant.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(qdrant, "client", client)
    return qdrant.QdrantStore("deneme")


def test_qdrant_search_parses_points(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"result": {"points": [{"id": 5, "score": 0.91}, {"id": 2, "score": 0.4}]}})

    store = _store_with(handler, monkeypatch)
    hits = asyncio.run(store.search([0.1, 0.2], limit=2, document_ids=[DOC], ef_search=64))
    assert hits == [VectorHit(5, 0.91), VectorHit(2, 0.4)]
    assert seen["path"] == "/collections/deneme/points/query"
    assert seen["body"]["params"] == {"hnsw_ef": 64}


def test_qdrant_native_hybrid_uses_one_batch_request(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/collections/deneme/points/query/batch"
        assert len(json.loads(request.content)["searches"]) == 3
        points = lambda *ids: {"points": [{"id": i, "score": 1.0} for i in ids]}  # noqa: E731
        return httpx.Response(200, json={"result": [points(2, 1), points(1, 2), points(2)]})

    store = _store_with(handler, monkeypatch)
    result = asyncio.run(store.native_hybrid([0.1], SparseVector([1], [1.0]), limit=5))
    assert [h.id for h in result.fused] == [2, 1]
    assert [h.id for h in result.dense] == [1, 2]
    assert [h.id for h in result.sparse] == [2]


def test_qdrant_errors_become_vector_store_error(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("bağlantı reddedildi")

    with pytest.raises(VectorStoreError, match="Cannot reach Qdrant"):
        asyncio.run(_store_with(refuse, monkeypatch).search([0.1], limit=1))

    def missing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"status": {"error": "Collection `deneme` doesn't exist!"}})

    store = _store_with(missing, monkeypatch)
    with pytest.raises(VectorStoreError, match="Qdrant 404"):
        asyncio.run(store.search([0.1], limit=1))
    # If the collection does not exist the info query returns None (not an error); the status endpoint works.
    assert asyncio.run(store.collection_info()) is None
    status = asyncio.run(store.status())
    assert status["available"] is True and status["collection_exists"] is False and status["count"] == 0


def test_qdrant_status_when_down_does_not_raise(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("bağlantı reddedildi")

    status = asyncio.run(_store_with(refuse, monkeypatch).status())
    assert status["available"] is False and "Cannot reach Qdrant" in status["error"]


# ---------------------------------------------------------------- sparse vectors


def test_term_index_is_stable_and_32_bit():
    assert sparse.term_index("iade") == sparse.term_index("iade")
    assert sparse.term_index("iade") != sparse.term_index("izin")
    assert 0 <= sparse.term_index("ğüşiöç") < 2**32


def test_query_vector():
    vector = sparse.query_vector(["iade", "süre", "iade"])
    assert len(vector.indices) == 2 and vector.values == [1.0, 1.0]
    assert vector.indices == sorted(vector.indices)
    assert sparse.query_vector([]) == SparseVector([], [])


def test_document_vector_saturates_term_frequency():
    once = sparse.document_vector([("iade", 1)], length=150)
    many = sparse.document_vector([("iade", 10)], length=150)
    # A single occurrence at average length: tf*(k1+1)/(tf+k1) = 1.
    assert once.values == [pytest.approx(1.0)]
    # Occurring 10 times gives not 10x but a weight approaching the k1+1 limit.
    assert 1.0 < many.values[0] < sparse.BM25_K1 + 1


def test_document_vector_penalizes_long_chunks():
    short = sparse.document_vector([("iade", 1)], length=50)
    long = sparse.document_vector([("iade", 1)], length=400)
    assert short.values[0] > 1.0 > long.values[0]


def test_document_vector_skips_zero_counts():
    assert sparse.document_vector([("iade", 0)]) == SparseVector([], [])


# ---------------------------------------------------------------- sync


def test_sync_plan():
    upsert, delete = sync.plan(pg_ids={1, 2, 3}, store_ids={2, 3, 9}, dirty_ids={3, 8})
    # 1 is missing, 3 was updated in place; 8 is no longer in PostgreSQL (not written); 9 belongs to a deleted document.
    assert upsert == [1, 3]
    assert delete == [9]
    assert sync.plan(set(), set(), set()) == ([], [])
    assert sync.plan({1, 2}, {1, 2}, set()) == ([], [])
    assert sync.plan(set(), {4, 5}, {4}) == ([], [4, 5])


def test_row_to_point():
    row = {
        "id": 11,
        "document_id": DOC,
        "embedding": "[0.5,-0.25,1]",
        "length": 150,
        "terms": [["iade", 2], ["gün", 1]],
    }
    point = sync.row_to_point(row)
    assert point["id"] == 11
    assert point["vector"]["dense"] == [0.5, -0.25, 1]
    assert point["payload"] == {"document_id": str(DOC)}
    assert sorted(point["vector"]["sparse"]["indices"]) == sorted(
        [sparse.term_index("iade"), sparse.term_index("gün")]
    )
    # An empty chunk (no stems) also produces a valid point.
    empty = sync.row_to_point({**row, "terms": None, "length": 0})
    assert empty["vector"]["sparse"] == {"indices": [], "values": []}
