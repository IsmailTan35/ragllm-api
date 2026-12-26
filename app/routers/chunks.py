"""Chunk browser: a document's chunks (paginated) and a single chunk with its neighbors (for the source viewer)."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Path, Query

from .. import db

router = APIRouter(prefix="/api", tags=["parçalar"])

# The embedding and tsv are deliberately not returned (large and meaningless for the UI).
COLUMNS = (
    "c.id, c.document_id, c.idx, c.page, c.content, c.heading_path, c.char_start, c.char_end, "
    "length(c.content) AS char_count, ceil(length(c.content) / 4.0)::int AS token_estimate, c.metadata"
)


@router.get("/documents/{document_id}/chunks")
async def list_chunks(
    document_id: UUID,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    page: int | None = Query(default=None, description="Yalnızca bu sayfanın (slayt / çalışma sayfası) parçaları."),
    q: str | None = Query(default=None, max_length=200, description="Parça metninde geçen ifade."),
):
    document = await db.fetch_one("SELECT id, filename, status FROM documents WHERE id = %s", (document_id,))
    if document is None:
        raise HTTPException(404, "Belge bulunamadı")
    where = ["c.document_id = %(document_id)s"]
    params: dict = {"document_id": document_id, "limit": limit, "offset": offset}
    if page is not None:
        where.append("c.page = %(page)s")
        params["page"] = page
    if q:
        where.append("c.content ILIKE %(q)s")
        params["q"] = "%" + q.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"
    condition = " AND ".join(where)
    items = await db.fetch_all(
        f"SELECT {COLUMNS} FROM chunks c WHERE {condition} ORDER BY c.idx LIMIT %(limit)s OFFSET %(offset)s", params
    )
    total = await db.fetch_one(f"SELECT count(*) AS n FROM chunks c WHERE {condition}", params)
    return {"items": items, "total": total["n"], "limit": limit, "offset": offset, "document": document}


@router.get("/chunks/{chunk_id}")
async def get_chunk(
    chunk_id: int = Path(ge=1, le=2**63 - 1),
    neighbors: int = Query(default=1, ge=0, le=10),
):
    """The chunk and the previous/next `neighbors` chunks in the same document (in document order)."""
    chunk = await db.fetch_one(f"SELECT {COLUMNS} FROM chunks c WHERE c.id = %s", (chunk_id,))
    if chunk is None:
        raise HTTPException(404, "Parça bulunamadı")
    document = await db.fetch_one(
        "SELECT id, filename, status, chunk_count FROM documents WHERE id = %s", (chunk["document_id"],)
    )
    around = []
    if neighbors:
        around = await db.fetch_all(
            f"SELECT {COLUMNS} FROM chunks c WHERE c.document_id = %s AND c.idx BETWEEN %s AND %s AND c.id <> %s "
            "ORDER BY c.idx",
            (chunk["document_id"], chunk["idx"] - neighbors, chunk["idx"] + neighbors, chunk_id),
        )
    return {
        "chunk": chunk,
        "previous": [row for row in around if row["idx"] < chunk["idx"]],
        "next": [row for row in around if row["idx"] > chunk["idx"]],
        "document": document,
    }
