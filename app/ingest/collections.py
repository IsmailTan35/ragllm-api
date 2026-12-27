"""Collections: split documents into named groups. A document is in exactly one collection.

The default collection has a fixed id (`DEFAULT_COLLECTION_ID`); documents uploaded without choosing a
collection and those left from wave 0 live there. The default collection can be renamed but not deleted.

For other modules: `document_ids_for_collection` (used with the search filter `RagOptions.document_ids`).
"""

from pathlib import Path
from uuid import UUID

from psycopg import errors

from .. import db

DEFAULT_COLLECTION_ID = UUID("00000000-0000-0000-0000-000000000001")
MAX_NAME_LENGTH = 100

_SELECT = """
SELECT c.id, c.name, c.description, c.is_default, c.created_at,
       (SELECT count(*) FROM documents d WHERE d.collection_id = c.id) AS document_count,
       (SELECT count(*) FROM chunks ch JOIN documents d ON d.id = ch.document_id
         WHERE d.collection_id = c.id) AS chunk_count
FROM collections c
"""


class CollectionError(ValueError):
    """`status`: the HTTP code the endpoint will return."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _clean_name(name: str) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise CollectionError("Collection name cannot be empty.")
    if len(name) > MAX_NAME_LENGTH:
        raise CollectionError(f"Collection name can be at most {MAX_NAME_LENGTH} characters.")
    return name


async def document_ids_for_collection(collection_id: UUID | str, *, ready_only: bool = False) -> list[UUID]:
    """Ids of the documents in the collection (newest first).

    The result can be passed directly as `RagOptions.document_ids`. If the collection is empty or missing, an
    empty list is returned; on the search side an empty list means "no results" (None means "all documents"),
    so a missing collection does not accidentally turn into a search over all documents. Use `get_collection`
    to tell whether it exists.
    `ready_only`: only documents whose processing has finished.
    """
    sql = "SELECT id FROM documents WHERE collection_id = %s"
    if ready_only:
        sql += " AND status = 'ready'"
    rows = await db.fetch_all(sql + " ORDER BY created_at DESC, id", (UUID(str(collection_id)),))
    return [row["id"] for row in rows]


async def list_collections() -> list[dict]:
    """Default first, then by name."""
    return await db.fetch_all(_SELECT + " ORDER BY c.is_default DESC, lower(c.name)")


async def get_collection(collection_id: UUID) -> dict | None:
    return await db.fetch_one(_SELECT + " WHERE c.id = %s", (collection_id,))


async def require_collection(collection_id: UUID) -> dict:
    collection = await get_collection(collection_id)
    if collection is None:
        raise CollectionError("Collection not found", 404)
    return collection


async def create_collection(name: str, description: str = "") -> dict:
    try:
        row = await db.fetch_one(
            "INSERT INTO collections (name, description) VALUES (%s, %s) RETURNING id",
            (_clean_name(name), (description or "").strip()),
        )
    except errors.UniqueViolation as exc:
        raise CollectionError("A collection with this name already exists.", 409) from exc
    return await get_collection(row["id"])


async def update_collection(collection_id: UUID, name: str | None = None, description: str | None = None) -> dict:
    await require_collection(collection_id)
    try:
        if name is not None:
            await db.execute("UPDATE collections SET name = %s WHERE id = %s", (_clean_name(name), collection_id))
        if description is not None:
            await db.execute(
                "UPDATE collections SET description = %s WHERE id = %s", (description.strip(), collection_id)
            )
    except errors.UniqueViolation as exc:
        raise CollectionError("A collection with this name already exists.", 409) from exc
    return await get_collection(collection_id)


async def move_documents(collection_id: UUID, document_ids: list[UUID]) -> dict:
    """Moves documents into the collection. Ids not found are returned in `missing`; the move still happens."""
    await require_collection(collection_id)
    rows = await db.fetch_all(
        "UPDATE documents SET collection_id = %s, updated_at = now() WHERE id = ANY(%s) RETURNING id",
        (collection_id, document_ids),
    )
    moved = {row["id"] for row in rows}
    return {"moved": len(moved), "missing": [str(d) for d in document_ids if d not in moved]}


async def delete_collection(collection_id: UUID, documents: str | None, target_id: UUID | None = None) -> dict:
    """Deletes the collection. If it contains documents, what happens to them must be chosen explicitly:

    - `documents="move"`: the documents are moved to the `target_id` collection (the default if not given).
    - `documents="delete"`: the documents are deleted together with their chunks and uploaded files.
    """
    collection = await require_collection(collection_id)
    if collection["is_default"]:
        raise CollectionError("The default collection cannot be deleted.", 409)
    if documents not in (None, "move", "delete"):
        raise CollectionError("documents must be 'move' or 'delete'.")
    if collection["document_count"] and documents is None:
        raise CollectionError(
            f"The collection has {collection['document_count']} documents. Choose what happens to them: "
            "documents=move (move to another collection) or documents=delete (delete the documents too).",
            409,
        )
    target_id = target_id or DEFAULT_COLLECTION_ID
    if documents == "move":
        if target_id == collection_id:
            raise CollectionError("Documents cannot be moved into the collection being deleted.")
        if await get_collection(target_id) is None:
            raise CollectionError("Target collection not found", 404)

    paths: list[str] = []
    moved = deleted = 0
    async with db.pool.connection() as conn:
        async with conn.transaction():
            if documents == "delete":
                cur = await conn.execute(
                    "DELETE FROM documents WHERE collection_id = %s RETURNING id, stored_path", (collection_id,)
                )
                removed = await cur.fetchall()
                paths = [row["stored_path"] for row in removed]
                deleted = len(removed)
            else:
                # With no choice made the collection is empty; still, a concurrent upload must not lose a document.
                cur = await conn.execute(
                    "UPDATE documents SET collection_id = %s, updated_at = now() WHERE collection_id = %s",
                    (target_id, collection_id),
                )
                moved = cur.rowcount
            await conn.execute("DELETE FROM collections WHERE id = %s", (collection_id,))
    for path in paths:
        Path(path).unlink(missing_ok=True)
    return {"deleted_collection": str(collection_id), "documents_moved": moved, "documents_deleted": deleted}
