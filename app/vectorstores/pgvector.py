"""pgvector store: vectors are in the `chunks.embedding` column, with an HNSW (cosine) index."""

import re
from collections.abc import Sequence
from uuid import UUID

from .. import db
from .base import VectorHit, VectorStore

INDEX_NAME = "chunks_embedding_idx"

_SEARCH_SQL = """
SELECT c.id, 1 - (c.embedding <=> %(embedding)s::vector) AS score
FROM chunks c{where}
ORDER BY c.embedding <=> %(embedding)s::vector
LIMIT %(limit)s
"""
_FILTER = "\nWHERE c.document_id = ANY(%(document_ids)s::uuid[])"


def build_sql(filtered: bool = False) -> str:
    return _SEARCH_SQL.format(where=_FILTER if filtered else "")


def parse_reloptions(options: Sequence[str] | None) -> dict[str, int]:
    """`pg_class.reloptions` ("m=16", "ef_construction=64") → dict."""
    out: dict[str, int] = {}
    for item in options or []:
        match = re.fullmatch(r"(\w+)=(\d+)", item)
        if match:
            out[match.group(1)] = int(match.group(2))
    return out


class PgVectorStore(VectorStore):
    name = "pgvector"

    async def search(
        self,
        embedding: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
        ef_search: int | None = None,
    ) -> list[VectorHit]:
        params: dict = {"embedding": db.vector_literal(list(embedding)), "limit": limit}
        if document_ids is not None:
            params["document_ids"] = [str(d) for d in document_ids]
        sql = build_sql(filtered=document_ids is not None)
        if ef_search is None:
            rows = await db.fetch_all(sql, params)
        else:
            # hnsw.ef_search is a session setting; it is set inside a transaction so it applies to this query only.
            async with db.pool.connection() as conn, conn.transaction():
                await conn.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(ef_search),))
                rows = await (await conn.execute(sql, params)).fetchall()
        return [VectorHit(row["id"], float(row["score"])) for row in rows]

    async def status(self) -> dict:
        try:
            count = await db.fetch_one("SELECT count(*) AS n FROM chunks")
            index = await db.fetch_one(
                "SELECT c.reloptions, pg_relation_size(c.oid) AS size_bytes, am.amname "
                "FROM pg_class c JOIN pg_am am ON am.oid = c.relam WHERE c.relname = %s",
                (INDEX_NAME,),
            )
            ef = await db.fetch_one("SELECT current_setting('hnsw.ef_search', true) AS ef_search")
        except Exception as exc:  # noqa: BLE001 - the status endpoint does not raise
            return {"name": self.name, "available": False, "error": f"{type(exc).__name__}: {exc}"}
        options = parse_reloptions(index["reloptions"]) if index else {}
        return {
            "name": self.name,
            "available": True,
            "count": count["n"],
            # This table is the source of truth, so no sync is needed.
            "sync": {"state": "source", "pending": 0},
            "index": {
                "type": index["amname"] if index else None,
                "name": INDEX_NAME,
                "distance": "cosine",
                # pgvector defaults: m=16, ef_construction=64, ef_search=40.
                "m": options.get("m", 16),
                "ef_construction": options.get("ef_construction", 64),
                "ef_search": int(ef["ef_search"]) if ef and ef["ef_search"] else 40,
                "size_bytes": index["size_bytes"] if index else None,
            },
        }
