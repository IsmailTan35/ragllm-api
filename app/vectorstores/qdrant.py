"""Qdrant store (REST API, needs no extra dependency).

Each point in the collection is a chunk: the point id is `chunks.id`, the vector named `dense` is the embedding,
the sparse vector named `sparse` holds the BM25 term weights, and the payload keeps only `document_id`
(for the document filter). The text is not written to Qdrant; it is read from PostgreSQL.
The index is kept in sync with PostgreSQL by `app.vectorstores.sync`.
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import httpx

from ..config import settings
from .base import NativeHybridResult, SparseVector, VectorHit, VectorStore, VectorStoreError

DENSE = "dense"
SPARSE = "sparse"
UPSERT_BATCH = 64
SCROLL_PAGE = 2000

# No compression is requested: Qdrant writes a gzipped response in two pieces and, because of TCP delayed ACK,
# every request waited about 40 ms (p50 44 ms → 2 ms on a 30-result search; compression gains nothing on a LAN).
client = httpx.AsyncClient(
    base_url=settings.qdrant_url,
    timeout=httpx.Timeout(30, connect=2),
    headers={"accept-encoding": "identity"},
)


def collection_config(dim: int, m: int, ef_construct: int) -> dict:
    """Collection definition: dense vector with cosine distance + sparse vector with IDF."""
    return {
        "vectors": {
            DENSE: {"size": dim, "distance": "Cosine", "hnsw_config": {"m": m, "ef_construct": ef_construct}}
        },
        "sparse_vectors": {SPARSE: {"modifier": "idf"}},
    }


def build_filter(document_ids: Sequence[UUID] | None) -> dict | None:
    if document_ids is None:
        return None
    return {"must": [{"key": "document_id", "match": {"any": [str(d) for d in document_ids]}}]}


def build_point(chunk_id: int, document_id: UUID | str, embedding: Sequence[float], sparse: SparseVector) -> dict:
    return {
        "id": chunk_id,
        "vector": {DENSE: list(embedding), SPARSE: {"indices": sparse.indices, "values": sparse.values}},
        "payload": {"document_id": str(document_id)},
    }


def build_dense_query(
    embedding: Sequence[float], limit: int, document_ids: Sequence[UUID] | None, ef_search: int | None
) -> dict:
    body: dict[str, Any] = {"query": list(embedding), "using": DENSE, "limit": limit, "with_payload": False}
    if (flt := build_filter(document_ids)) is not None:
        body["filter"] = flt
    if ef_search is not None:
        body["params"] = {"hnsw_ef": ef_search}
    return body


def build_sparse_query(sparse: SparseVector, limit: int, document_ids: Sequence[UUID] | None) -> dict:
    body: dict[str, Any] = {
        "query": {"indices": sparse.indices, "values": sparse.values},
        "using": SPARSE,
        "limit": limit,
        "with_payload": False,
    }
    if (flt := build_filter(document_ids)) is not None:
        body["filter"] = flt
    return body


def build_hybrid_query(
    embedding: Sequence[float],
    sparse: SparseVector,
    limit: int,
    document_ids: Sequence[UUID] | None,
    ef_search: int | None,
) -> dict:
    """Qdrant's native hybrid: two prefetches (dense, sparse) and RRF on the server side."""
    dense = build_dense_query(embedding, limit, document_ids, ef_search)
    lexical = build_sparse_query(sparse, limit, document_ids)
    for prefetch in (dense, lexical):
        del prefetch["with_payload"]
    return {"prefetch": [dense, lexical], "query": {"fusion": "rrf"}, "limit": limit, "with_payload": False}


def _points(result: dict) -> list[VectorHit]:
    return [VectorHit(int(p["id"]), float(p["score"])) for p in result.get("points", [])]


class QdrantStore(VectorStore):
    name = "qdrant"
    supports_native_hybrid = True

    def __init__(self, collection: str | None = None) -> None:
        self.collection = collection or settings.qdrant_collection

    async def _request(self, method: str, path: str, **kwargs) -> Any:
        try:
            r = await client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise VectorStoreError(
                f"Qdrant'a ulaşılamıyor ({settings.qdrant_url}): {str(exc) or type(exc).__name__}"
            ) from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("status", {}).get("error", r.text)
            except (ValueError, AttributeError):
                detail = r.text
            raise VectorStoreError(f"Qdrant {r.status_code}: {str(detail)[:500]}")
        return r.json().get("result")

    # ------------------------------------------------------------ search

    async def search(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
        ef_search: int | None = None,
    ) -> list[VectorHit]:
        body = build_dense_query(embedding, limit, document_ids, ef_search)
        return _points(await self._request("POST", f"/collections/{self.collection}/points/query", json=body))

    async def native_hybrid(
        self,
        embedding: Sequence[float],
        sparse: SparseVector,
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
        ef_search: int | None = None,
    ) -> NativeHybridResult:
        # Three queries in one request: the fused result and (to be able to show the ranks) two separate lists.
        searches = [
            build_hybrid_query(embedding, sparse, limit, document_ids, ef_search),
            build_dense_query(embedding, limit, document_ids, ef_search),
            build_sparse_query(sparse, limit, document_ids),
        ]
        fused, dense, lexical = await self._request(
            "POST", f"/collections/{self.collection}/points/query/batch", json={"searches": searches}
        )
        return NativeHybridResult(_points(fused), _points(dense), _points(lexical))

    # ------------------------------------------------------------ management (used by sync)

    async def collection_info(self) -> dict | None:
        """Collection info; None if the collection does not exist."""
        try:
            return await self._request("GET", f"/collections/{self.collection}")
        except VectorStoreError as exc:
            if "Qdrant 404" in str(exc):
                return None
            raise

    async def ensure_collection(self) -> bool:
        """Creates the collection if it does not exist; returns True if it created it."""
        if await self.collection_info() is not None:
            return False
        config = collection_config(settings.embed_dim, settings.qdrant_hnsw_m, settings.qdrant_hnsw_ef_construct)
        await self._request("PUT", f"/collections/{self.collection}", json=config)
        await self._request(
            "PUT",
            f"/collections/{self.collection}/index",
            params={"wait": "true"},
            json={"field_name": "document_id", "field_schema": "keyword"},
        )
        return True

    async def drop_collection(self) -> None:
        await self._request("DELETE", f"/collections/{self.collection}")

    async def list_ids(self) -> set[int]:
        ids: set[int] = set()
        offset = None
        while True:
            body: dict[str, Any] = {"limit": SCROLL_PAGE, "with_payload": False, "with_vector": False}
            if offset is not None:
                body["offset"] = offset
            result = await self._request("POST", f"/collections/{self.collection}/points/scroll", json=body)
            ids.update(int(p["id"]) for p in result["points"])
            offset = result.get("next_page_offset")
            if offset is None:
                return ids

    async def upsert(self, points: list[dict]) -> None:
        for start in range(0, len(points), UPSERT_BATCH):
            await self._request(
                "PUT",
                f"/collections/{self.collection}/points",
                params={"wait": "true"},
                json={"points": points[start : start + UPSERT_BATCH]},
            )

    async def delete(self, ids: Sequence[int]) -> None:
        if ids:
            await self._request(
                "POST",
                f"/collections/{self.collection}/points/delete",
                params={"wait": "true"},
                json={"points": list(ids)},
            )

    async def count(self) -> int:
        result = await self._request("POST", f"/collections/{self.collection}/points/count", json={"exact": True})
        return result["count"]

    async def status(self) -> dict:
        try:
            info = await self.collection_info()
            count = await self.count() if info is not None else 0
        except VectorStoreError as exc:
            return {"name": self.name, "available": False, "url": settings.qdrant_url, "error": str(exc)}
        out: dict[str, Any] = {
            "name": self.name,
            "available": True,
            "url": settings.qdrant_url,
            "collection": self.collection,
            "collection_exists": info is not None,
            "count": count,
        }
        if info is not None:
            config = info.get("config", {})
            dense = config.get("params", {}).get("vectors", {}).get(DENSE, {})
            hnsw = {**config.get("hnsw_config", {}), **(dense.get("hnsw_config") or {})}
            out["index"] = {
                "type": "hnsw",
                "distance": str(dense.get("distance", "")).lower(),
                "m": hnsw.get("m"),
                "ef_construction": hnsw.get("ef_construct"),
                # If the query gives no `ef_search`, Qdrant uses the ef_construct value.
                "ef_search": None,
                # For segments below this threshold no HNSW is built; a full scan is done.
                "full_scan_threshold_kb": hnsw.get("full_scan_threshold"),
                "indexed_vectors_count": info.get("indexed_vectors_count"),
                "segments_count": info.get("segments_count"),
                "status": info.get("status"),
                "sparse": {"name": SPARSE, "modifier": "idf", "weights": "bm25"},
            }
        return out
