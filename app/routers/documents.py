"""Belgeler: listeleme, yükleme (işleme arka planda) ve silme."""

from pathlib import Path
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from .. import db
from ..config import settings
from ..ingest.parsing import SUPPORTED_EXTENSIONS
from ..ingest.service import fail_interrupted, ingest_document

router = APIRouter(prefix="/api/documents", tags=["belgeler"])

UPLOAD_DIR = Path(settings.upload_dir)
COLUMNS = "id, filename, size_bytes, status, error, page_count, chunk_count, used_ocr, created_at"


async def startup() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    await fail_interrupted()


@router.get("")
async def list_documents():
    return await db.fetch_all(f"SELECT {COLUMNS} FROM documents ORDER BY created_at DESC")


@router.post("", status_code=202)
async def upload_documents(background: BackgroundTasks, files: list[UploadFile] = File(...)):
    limit = settings.max_upload_mb * 1024 * 1024
    created = []
    for upload in files:
        filename = Path(upload.filename or "dosya").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"Desteklenmeyen dosya türü: {filename}")

        document_id = uuid4()
        path = UPLOAD_DIR / f"{document_id}{ext}"
        size = 0
        with path.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, f"{filename} {settings.max_upload_mb} MB sınırını aşıyor")
                out.write(chunk)

        row = await db.fetch_one(
            f"INSERT INTO documents (id, filename, stored_path, size_bytes) VALUES (%s, %s, %s, %s) "
            f"RETURNING {COLUMNS}",
            (document_id, filename, str(path), size),
        )
        background.add_task(ingest_document, document_id, path)
        created.append(row)
    return created


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: UUID):
    row = await db.fetch_one("DELETE FROM documents WHERE id = %s RETURNING stored_path", (document_id,))
    if row is None:
        raise HTTPException(404, "Belge bulunamadı")
    Path(row["stored_path"]).unlink(missing_ok=True)
