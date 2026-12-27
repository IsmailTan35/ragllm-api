"""Collections: create, list (with document and chunk counts), rename, delete, move documents."""

from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..ingest import collections, service

router = APIRouter(prefix="/api/collections", tags=["collections"])


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=collections.MAX_NAME_LENGTH)
    description: str = Field(default="", max_length=1000)


class CollectionUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=collections.MAX_NAME_LENGTH)
    description: str | None = Field(default=None, max_length=1000)


class MoveDocuments(BaseModel):
    document_ids: list[UUID] = Field(min_length=1, max_length=1000)


def _http(exc: collections.CollectionError) -> HTTPException:
    return HTTPException(exc.status, str(exc))


@router.get("")
async def list_collections():
    return await collections.list_collections()


@router.post("", status_code=201)
async def create_collection(body: CollectionCreate):
    try:
        return await collections.create_collection(body.name, body.description)
    except collections.CollectionError as exc:
        raise _http(exc) from exc


@router.get("/{collection_id}")
async def get_collection(collection_id: UUID):
    collection = await collections.get_collection(collection_id)
    if collection is None:
        raise HTTPException(404, "Collection not found")
    return collection


@router.patch("/{collection_id}")
async def update_collection(collection_id: UUID, body: CollectionUpdate):
    try:
        return await collections.update_collection(collection_id, body.name, body.description)
    except collections.CollectionError as exc:
        raise _http(exc) from exc


@router.delete("/{collection_id}")
async def delete_collection(
    collection_id: UUID,
    documents: Literal["move", "delete"] | None = Query(
        default=None, description="What happens to the collection's documents; required unless the collection is empty."
    ),
    target_collection_id: UUID | None = Query(
        default=None, description="Target for documents=move; the default collection if omitted."
    ),
):
    try:
        doomed = await collections.document_ids_for_collection(collection_id) if documents == "delete" else []
        result = await collections.delete_collection(collection_id, documents, target_collection_id)
    except collections.CollectionError as exc:
        raise _http(exc) from exc
    for document_id in doomed:
        service.cancel(document_id)
    return result


@router.post("/{collection_id}/documents")
async def move_documents(collection_id: UUID, body: MoveDocuments):
    """Moves documents into this collection (a document is in one collection only, so it leaves its old one)."""
    try:
        return await collections.move_documents(collection_id, body.document_ids)
    except collections.CollectionError as exc:
        raise _http(exc) from exc
