"""Documents: upload (file, URL, pasted text), listing and filtering, reindexing, retrying,
updating name/tags/metadata/collection, extracted text, original file, statistics and delete.

Processing runs in the background (`app/ingest/service.py`); watch `status`, `stage` and `progress` on the document.
The chunk endpoints are in `chunks.py`, collections in `collections.py`. Details: `docs/api/ingestion.md`.
"""

import asyncio
import hashlib
import json
import mimetypes
import statistics
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from psycopg.types.json import Jsonb
from pydantic import BaseModel, Field

from .. import db
from ..config import settings
from ..ingest import chunking, collections, html_text, service, store, urlfetch
from ..ingest.chunking import ChunkSettings, Strategy
from ..ingest.parsing import SUPPORTED_EXTENSIONS

router = APIRouter(prefix="/api/documents", tags=["documents"])

UPLOAD_DIR = Path(settings.upload_dir)
MAX_TEXT_CHARS = 5_000_000
MAX_METADATA_KEYS = 50
SORTS = Literal["created_at", "updated_at", "filename", "size_bytes", "chunk_count", "page_count", "status"]
OnDuplicate = Literal["return", "allow"]


async def startup() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    await service.startup()


async def shutdown() -> None:
    await service.shutdown()


# ---------------------------------------------------------------------------- request bodies


class ChunkingBody(BaseModel):
    """Chunking settings. A field not given falls back to the default (on reindex, to the document's current one)."""

    strategy: Strategy | None = None
    chunk_size: int | None = Field(default=None, ge=chunking.MIN_SIZE, le=chunking.MAX_SIZE)
    chunk_overlap: int | None = Field(default=None, ge=0)
    contextual: bool | None = None
    semantic_threshold: float | None = Field(default=None, gt=0, lt=1)


class IngestBody(ChunkingBody):
    collection_id: UUID | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    on_duplicate: OnDuplicate = "return"


class UrlBody(IngestBody):
    url: str = Field(min_length=1, max_length=urlfetch.MAX_URL_LENGTH)
    filename: str | None = Field(default=None, max_length=store.MAX_FILENAME_LENGTH)


class TextBody(IngestBody):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    title: str | None = Field(default=None, max_length=store.MAX_FILENAME_LENGTH)
    format: Literal["text", "markdown"] = "text"


class BulkReindexBody(ChunkingBody):
    # A bulk operation applies only to the documents listed explicitly here; there is deliberately no "all" option.
    document_ids: list[UUID] = Field(min_length=1, max_length=200)


class DocumentUpdate(BaseModel):
    filename: str | None = Field(default=None, min_length=1, max_length=store.MAX_FILENAME_LENGTH)
    tags: list[str] | None = None
    metadata: dict | None = None
    collection_id: UUID | None = None


# ---------------------------------------------------------------------------- helpers


def _chunk_settings(body: ChunkingBody, base: ChunkSettings | None = None) -> ChunkSettings:
    """Applies the request's fields on top of `base` (or else the `.env` defaults); 400 if invalid."""
    explicit_base = base is not None
    base = base or service.default_settings()
    size = body.chunk_size if body.chunk_size is not None else base.size
    if body.chunk_overlap is not None:
        overlap = body.chunk_overlap
    elif body.chunk_size is not None or not explicit_base:
        # If only the size is given the overlap is fitted to it (the default 200 is too much for a small size).
        overlap = min(base.overlap, size // 4)
    else:
        overlap = base.overlap
    try:
        return ChunkSettings(
            strategy=body.strategy or base.strategy,
            size=size,
            overlap=overlap,
            contextual=base.contextual if body.contextual is None else body.contextual,
            semantic_threshold=(
                body.semantic_threshold if body.semantic_threshold is not None else base.semantic_threshold
            ),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def _clean_metadata(metadata: dict | None) -> dict:
    """Metadata is a flat key-value dict: values can be text, number, boolean or null."""
    metadata = metadata or {}
    if len(metadata) > MAX_METADATA_KEYS:
        raise HTTPException(400, f"Metadata can have at most {MAX_METADATA_KEYS} keys.")
    clean: dict = {}
    for key, value in metadata.items():
        key = str(key).strip()
        if not key or len(key) > 64:
            raise HTTPException(400, "A metadata key must be 1-64 characters.")
        if value is not None and not isinstance(value, str | int | float | bool):
            raise HTTPException(400, f"A metadata value must be text, a number or a boolean: {key}")
        if isinstance(value, str) and len(value) > 2000:
            raise HTTPException(400, f"A metadata value can be at most 2000 characters: {key}")
        clean[key] = value
    return clean


def _clean_tags(tags: list[str] | None) -> list[str]:
    try:
        return store.clean_tags(tags)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


async def _collection_id(collection_id: UUID | None) -> UUID:
    if collection_id is None:
        return collections.DEFAULT_COLLECTION_ID
    if await collections.get_collection(collection_id) is None:
        raise HTTPException(404, "Collection not found")
    return collection_id


async def _require(document_id: UUID) -> dict:
    document = await store.get_document(document_id)
    if document is None:
        raise HTTPException(404, "Document not found")
    return document


async def _register(
    *,
    document_id: UUID,
    path: Path,
    filename: str,
    size: int,
    content_hash: str,
    on_duplicate: str,
    collection_id: UUID,
    tags: list[str],
    metadata: dict,
    chunk_settings: ChunkSettings,
    source_type: str = "file",
    source_url: str | None = None,
) -> dict:
    """Registers a file written to disk as a document and starts processing; a duplicate returns the existing one."""
    if on_duplicate == "return":
        existing = await store.find_duplicate(content_hash)
        if existing is not None:
            path.unlink(missing_ok=True)
            return existing | {"duplicate": True, "duplicate_of": existing["id"]}
    document = await store.insert_document(
        document_id=document_id,
        filename=filename,
        path=path,
        size=size,
        content_hash=content_hash,
        collection_id=collection_id,
        tags=tags,
        metadata=metadata,
        chunking=chunk_settings.as_dict(),
        source_type=source_type,
        source_url=source_url,
    )
    service.schedule(document_id, path, filename, chunk_settings)
    return document | {"duplicate": False, "duplicate_of": None}


async def _register_bytes(content: bytes, extension: str, **kwargs) -> dict:
    document_id = uuid4()
    path = UPLOAD_DIR / f"{document_id}{extension}"
    await asyncio.to_thread(path.write_bytes, content)
    digest = hashlib.sha256(content).hexdigest()
    return await _register(document_id=document_id, path=path, size=len(content), content_hash=digest, **kwargs)


# ---------------------------------------------------------------------------- listing


@router.get("")
async def list_documents(
    tag: list[str] | None = Query(default=None, description="Tag; if several are given, documents with all of them."),
    collection_id: UUID | None = None,
    type: list[str] | None = Query(default=None, description="File type (pdf, html, xlsx...); can be repeated."),
    status: Literal["processing", "ready", "failed"] | None = None,
    source_type: Literal["file", "url", "text"] | None = None,
    q: str | None = Query(default=None, max_length=200, description="Text that appears in the document name."),
    sort: SORTS = "created_at",
    order: Literal["asc", "desc"] = "desc",
    limit: int | None = Query(default=None, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """Without `limit` returns a flat list (the wave 0 format); with it, `{items, total, limit, offset}`."""
    rows, total = await store.list_documents(
        tags=_clean_tags(tag),
        collection_id=collection_id,
        file_types=type,
        status=status,
        source_type=source_type,
        query=q,
        sort=sort,
        order=order,
        limit=limit,
        offset=offset,
    )
    if limit is None:
        return rows
    return {"items": rows, "total": total, "limit": limit, "offset": offset}


@router.get("/options")
async def ingest_options():
    """For the UI: supported types, chunking strategies, defaults and limits."""
    return {
        "extensions": sorted(SUPPORTED_EXTENSIONS),
        "strategies": list(chunking.STRATEGIES),
        "defaults": service.default_settings().as_dict(),
        "limits": {
            "chunk_size_min": chunking.MIN_SIZE,
            "chunk_size_max": chunking.MAX_SIZE,
            "max_upload_mb": settings.max_upload_mb,
            "url_max_mb": settings.url_max_mb,
            "url_timeout_seconds": settings.url_fetch_timeout,
            "max_text_chars": MAX_TEXT_CHARS,
            "ingest_concurrency": settings.ingest_concurrency,
        },
        "stages": list(service.STAGES),
        "default_collection_id": collections.DEFAULT_COLLECTION_ID,
    }


@router.get("/tags")
async def list_tags():
    """The tags in use and how many documents each appears in (most to fewest)."""
    return await db.fetch_all(
        "SELECT t AS tag, count(*) AS count FROM documents, unnest(tags) AS t GROUP BY t ORDER BY count DESC, lower(t)"
    )


# ---------------------------------------------------------------------------- upload


@router.post("", status_code=202)
async def upload_documents(
    files: list[UploadFile] = File(...),
    on_duplicate: OnDuplicate = Form(default="return"),
    collection_id: UUID | None = Form(default=None),
    tags: list[str] | None = Form(default=None, description="Can be repeated; can also be comma-separated."),
    metadata: str | None = Form(default=None, description="JSON object: {\"key\": \"value\"}"),
    strategy: Strategy | None = Form(default=None),
    chunk_size: int | None = Form(default=None, ge=chunking.MIN_SIZE, le=chunking.MAX_SIZE),
    chunk_overlap: int | None = Form(default=None, ge=0),
    contextual: bool | None = Form(default=None),
    semantic_threshold: float | None = Form(default=None, gt=0, lt=1),
):
    chunk_settings = _chunk_settings(
        ChunkingBody(
            strategy=strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            contextual=contextual,
            semantic_threshold=semantic_threshold,
        )
    )
    try:
        parsed_metadata = json.loads(metadata) if metadata and metadata.strip() else {}
    except ValueError as exc:
        raise HTTPException(400, f"metadata is not valid JSON: {exc}") from exc
    if not isinstance(parsed_metadata, dict):
        raise HTTPException(400, "metadata must be a JSON object.")
    clean_metadata = _clean_metadata(parsed_metadata)
    clean_tags = _clean_tags(tags)
    target_collection = await _collection_id(collection_id)

    limit = settings.max_upload_mb * 1024 * 1024
    created = []
    for upload in files:
        filename = Path(upload.filename or "file").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"Unsupported file type: {filename}")

        document_id = uuid4()
        path = UPLOAD_DIR / f"{document_id}{ext}"
        size = 0
        digest = hashlib.sha256()
        with path.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, f"{filename} exceeds the {settings.max_upload_mb} MB limit")
                digest.update(chunk)
                out.write(chunk)

        created.append(
            await _register(
                document_id=document_id,
                path=path,
                filename=filename,
                size=size,
                content_hash=digest.hexdigest(),
                on_duplicate=on_duplicate,
                collection_id=target_collection,
                tags=clean_tags,
                metadata=clean_metadata,
                chunk_settings=chunk_settings,
            )
        )
    return created


def _url_filename(url: str, title: str, extension: str) -> str:
    if title:
        name = store.clean_filename(title)[:120].strip()
    else:
        parts = urlsplit(url)
        tail = unquote(parts.path.rstrip("/").rsplit("/", 1)[-1])
        name = store.clean_filename(f"{parts.hostname or 'page'} {tail}".strip())
    return name if name.lower().endswith(extension) else f"{name}{extension}"


@router.post("/url", status_code=202)
async def import_url(body: UrlBody):
    """Fetches the page (internal network addresses are blocked), strips nav/footer noise, processes the main text."""
    chunk_settings = _chunk_settings(body)
    metadata = _clean_metadata(body.metadata)
    tags = _clean_tags(body.tags)
    collection_id = await _collection_id(body.collection_id)
    try:
        page = await urlfetch.fetch_url(body.url)
    except urlfetch.UrlError as exc:
        raise HTTPException(exc.status, str(exc)) from exc

    content, title = page.content, ""
    if page.extension == ".html":

        def inspect() -> tuple[bytes, str, str]:
            soup = html_text.parse(page.content, page.charset)
            # The charset may be only in the HTTP header; the file is stored as UTF-8 so it can be reprocessed.
            utf8 = page.content if soup.original_encoding is None else str(soup).encode("utf-8")
            title, text = html_text.html_to_text(utf8)
            return utf8, title, text

        content, title, text = await asyncio.to_thread(inspect)
        if not text.strip():
            raise HTTPException(422, "No text was found on the page (the content may be loaded with JavaScript).")

    filename = store.clean_filename(body.filename) if body.filename else _url_filename(page.url, title, page.extension)
    return await _register_bytes(
        content,
        page.extension,
        filename=filename,
        on_duplicate=body.on_duplicate,
        collection_id=collection_id,
        tags=tags,
        metadata=metadata,
        chunk_settings=chunk_settings,
        source_type="url",
        source_url=page.url,
    )


@router.post("/text", status_code=202)
async def create_from_text(body: TextBody):
    """Creates a document from pasted plain text (or Markdown)."""
    if not body.text.strip():
        raise HTTPException(400, "The text is empty.")
    chunk_settings = _chunk_settings(body)
    metadata = _clean_metadata(body.metadata)
    tags = _clean_tags(body.tags)
    collection_id = await _collection_id(body.collection_id)
    extension = ".md" if body.format == "markdown" else ".txt"
    first_line = body.text.strip().splitlines()[0].lstrip("# ").strip()
    name = store.clean_filename(body.title or first_line[:60], "Pasted text")
    filename = name if name.lower().endswith(extension) else f"{name}{extension}"
    return await _register_bytes(
        body.text.encode("utf-8"),
        extension,
        filename=filename,
        on_duplicate=body.on_duplicate,
        collection_id=collection_id,
        tags=tags,
        metadata=metadata,
        chunk_settings=chunk_settings,
        source_type="text",
    )


# ---------------------------------------------------------------------------- reindex / retry


async def _restart(document_id: UUID, body: ChunkingBody | None, *, allowed: tuple[str, ...], reindex: bool) -> str:
    """Starts reprocessing the document from its stored file. Result: queued | not_found | busy | missing_file."""
    stored = await store.get_stored(document_id)
    if stored is None:
        return "not_found"
    if stored["status"] not in allowed or service.is_active(document_id):
        return "busy"
    path = Path(stored["stored_path"])
    if not path.exists():
        return "missing_file"
    current = service.settings_from(stored["chunking"])
    chunk_settings = _chunk_settings(body, current) if body is not None else current
    if not await store.begin_processing(document_id, allowed=allowed):
        return "busy"
    service.schedule(document_id, path, stored["filename"], chunk_settings, reindex=reindex)
    return "queued"


_RESTART_ERRORS = {
    "not_found": (404, "Document not found"),
    "missing_file": (409, "The uploaded file was not found on disk; upload the document again."),
}


@router.post("/reindex", status_code=202)
async def reindex_documents(body: BulkReindexBody):
    """Reprocesses the selected documents with new settings. Touches only the documents in `document_ids`."""
    results = []
    for document_id in dict.fromkeys(body.document_ids):
        results.append(
            {
                "document_id": document_id,
                "result": await _restart(document_id, body, allowed=("ready", "failed"), reindex=True),
            }
        )
    return {"results": results, "queued": sum(1 for r in results if r["result"] == "queued")}


@router.post("/{document_id}/reindex", status_code=202)
async def reindex_document(document_id: UUID, body: ChunkingBody | None = None):
    """Reprocesses the document from its uploaded file with new chunking settings; new chunks replace the old ones."""
    result = await _restart(document_id, body or ChunkingBody(), allowed=("ready", "failed"), reindex=True)
    if result == "busy":
        raise HTTPException(409, "The document is being processed.")
    if result != "queued":
        raise HTTPException(*_RESTART_ERRORS[result])
    return await _require(document_id)


@router.post("/{document_id}/retry", status_code=202)
async def retry_document(document_id: UUID):
    """Reprocesses a failed document with the settings it was uploaded with."""
    result = await _restart(document_id, None, allowed=("failed",), reindex=False)
    if result == "busy":
        raise HTTPException(409, "Only failed documents can be retried.")
    if result != "queued":
        raise HTTPException(*_RESTART_ERRORS[result])
    return await _require(document_id)


# ---------------------------------------------------------------------------- single document


@router.get("/{document_id}")
async def get_document(document_id: UUID):
    return await _require(document_id)


@router.patch("/{document_id}")
async def update_document(document_id: UUID, body: DocumentUpdate):
    """Name, tags, metadata or collection. Only the fields sent change; tags and metadata are replaced
    wholesale by the new value."""
    await _require(document_id)
    sets: list[str] = []
    params: list = []
    fields = body.model_fields_set
    if "filename" in fields and body.filename is not None:
        name = store.clean_filename(body.filename, "")
        if not name:
            raise HTTPException(400, "The document name cannot be empty.")
        sets.append("filename = %s")
        params.append(name)
    if "tags" in fields and body.tags is not None:
        sets.append("tags = %s")
        params.append(_clean_tags(body.tags))
    if "metadata" in fields and body.metadata is not None:
        sets.append("metadata = %s")
        params.append(Jsonb(_clean_metadata(body.metadata)))
    if "collection_id" in fields and body.collection_id is not None:
        sets.append("collection_id = %s")
        params.append(await _collection_id(body.collection_id))
    if sets:
        await db.execute(
            f"UPDATE documents SET {', '.join(sets)}, updated_at = now() WHERE id = %s", [*params, document_id]
        )
    return await _require(document_id)


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID):
    row = await db.fetch_one("DELETE FROM documents WHERE id = %s RETURNING stored_path", (document_id,))
    if row is None:
        raise HTTPException(404, "Document not found")
    service.cancel(document_id)
    Path(row["stored_path"]).unlink(missing_ok=True)


@router.get("/{document_id}/text")
async def document_text(document_id: UUID):
    """The document's extracted full text. The chunks' `char_start` / `char_end` values are relative to this text."""
    document = await _require(document_id)
    pages = await service.load_pages(document)
    if not pages:
        if document["status"] == "processing":
            raise HTTPException(409, "The document is still being processed; the text is not ready.")
        raise HTTPException(404, "There is no extracted text for this document.")
    text = chunking.PAGE_SEPARATOR.join(page["content"] for page in pages)
    return {
        "document_id": document_id,
        "filename": document["filename"],
        "char_count": len(text),
        "token_estimate": -(-len(text) // 4),
        "text": text,
        "pages": [
            {"page": p["page"], "char_start": p["char_start"], "char_end": p["char_start"] + len(p["content"])}
            for p in pages
        ],
    }


@router.get("/{document_id}/file")
async def download_file(document_id: UUID):
    """The original file (for URL and text sources: the fetched page / the pasted text)."""
    document = await _require(document_id)
    stored = await store.get_stored(document_id)
    path = Path(stored["stored_path"])
    if not path.exists():
        raise HTTPException(404, "The uploaded file was not found on disk.")
    filename = document["filename"]
    if Path(filename).suffix.lower() != path.suffix.lower():
        filename += path.suffix  # the extension may have been dropped when renaming
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return FileResponse(path, filename=filename, media_type=media_type)


def _histogram(lengths: list[int], buckets: int = 10) -> list[dict]:
    if not lengths:
        return []
    top = max(lengths)
    # The bucket width is rounded to a multiple of 50 so the boundaries are readable.
    width = max(50, -(-top // buckets // 50) * 50)
    counts = [0] * (top // width + 1)
    for length in lengths:
        counts[length // width] += 1
    return [{"from": i * width, "to": (i + 1) * width - 1, "count": count} for i, count in enumerate(counts)]


@router.get("/{document_id}/stats")
async def document_stats(document_id: UUID):
    """Chunk length distribution, character and approximate token counts (token ≈ characters / 4)."""
    document = await _require(document_id)
    rows = await db.fetch_all(
        "SELECT length(content) AS n, page FROM chunks WHERE document_id = %s ORDER BY idx", (document_id,)
    )
    lengths = [row["n"] for row in rows]
    chunk_chars = sum(lengths)
    char_count = document["char_count"]
    stats = {
        "document_id": document_id,
        "filename": document["filename"],
        "status": document["status"],
        "chunking": document["chunking"],
        "page_count": document["page_count"],
        "chunk_count": len(lengths),
        # The document's extracted text; for wave 0 documents null until the text is first requested.
        "char_count": char_count,
        "token_estimate": document["token_estimate"],
        # The chunks' total can be longer than the document text because of overlap.
        "chunk_char_count": chunk_chars,
        "chunk_token_estimate": -(-chunk_chars // 4),
        "overlap_ratio": round(chunk_chars / char_count - 1, 3) if char_count else None,
        "chunk_length": None,
        "histogram": _histogram(lengths),
    }
    if lengths:
        ordered = sorted(lengths)
        stats["chunk_length"] = {
            "min": ordered[0],
            "max": ordered[-1],
            "mean": round(statistics.fmean(ordered), 1),
            "median": statistics.median(ordered),
            "p90": ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))],
        }
    return stats
