"""Belge kayıtları için ortak sorgular (documents, chunks ve collections router'ları kullanır)."""

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from .. import db

# Dalga 0 alanları (id ... created_at) aynı ad ve anlamla durur; sonrakiler dalga 1 ile eklendi.
# Eski kodla (aşama bilgisi yazmayan) eklenmiş satırlarda stage/progress durumdan türetilir.
DOCUMENT_COLUMNS = r"""
    d.id, d.filename, d.size_bytes, d.status, d.error, d.page_count, d.chunk_count, d.used_ocr, d.created_at,
    CASE WHEN d.stage IS NOT NULL THEN d.stage
         WHEN d.status = 'ready' THEN 'done'
         WHEN d.status = 'failed' THEN 'failed'
         ELSE 'extracting' END AS stage,
    COALESCE(d.progress, CASE WHEN d.status = 'ready' THEN 100 ELSE 0 END)::int AS progress,
    d.stage_detail,
    COALESCE(d.file_type, lower(substring(d.stored_path from '\.([A-Za-z0-9]+)$'))) AS file_type,
    d.source_type, d.source_url, d.content_hash,
    d.collection_id, c.name AS collection_name,
    d.tags, d.metadata, d.chunking,
    d.char_count,
    CASE WHEN d.char_count IS NULL THEN NULL ELSE ceil(d.char_count / 4.0)::int END AS token_estimate,
    d.reindex_error, d.processed_at, d.updated_at
"""
DOCUMENT_FROM = "FROM documents d JOIN collections c ON c.id = d.collection_id"

SORT_COLUMNS = {
    "created_at": "d.created_at",
    "updated_at": "d.updated_at",
    "filename": "lower(d.filename)",
    "size_bytes": "d.size_bytes",
    "chunk_count": "d.chunk_count",
    "page_count": "d.page_count",
    "status": "d.status",
}
STATUSES = ("processing", "ready", "failed")
MAX_TAGS = 50
MAX_TAG_LENGTH = 64
MAX_FILENAME_LENGTH = 200


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def clean_filename(name: str, fallback: str = "belge") -> str:
    """Görünen belge adı: yol ayırıcıları ve denetim karakterleri atılır, boşluklar sadeleşir."""
    name = unicodedata.normalize("NFC", name or "")
    name = re.sub(r"[\\/\s]+", " ", name)
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip(" .")
    return name[:MAX_FILENAME_LENGTH].strip() or fallback


def clean_tags(tags: list[str] | None) -> list[str]:
    """Etiketler: boşluklar kırpılır, boşlar ve tekrarlar (büyük/küçük harf ayırmadan) atılır; sıra korunur."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in tags or []:
        for tag in str(raw).split(","):
            tag = re.sub(r"\s+", " ", tag).strip()
            # Türkçe i/ı ayrımı tekrar tespitinde yok sayılır: "İK", "IK" ve "ik" aynı etikettir
            # (yalnız casefold "İ"yi "i" + birleşen noktaya çevirir ve eşleşmez).
            key = tag.replace("İ", "i").replace("ı", "i").casefold()
            if not tag or key in seen:
                continue
            if len(tag) > MAX_TAG_LENGTH:
                raise ValueError(f"Etiket en fazla {MAX_TAG_LENGTH} karakter olabilir: {tag[:20]}...")
            seen.add(key)
            out.append(tag)
    if len(out) > MAX_TAGS:
        raise ValueError(f"Bir belgede en fazla {MAX_TAGS} etiket olabilir.")
    return out


async def get_document(document_id: UUID) -> dict | None:
    return await db.fetch_one(f"SELECT {DOCUMENT_COLUMNS} {DOCUMENT_FROM} WHERE d.id = %s", (document_id,))


async def get_stored(document_id: UUID) -> dict | None:
    """İşleme için gereken iç alanlar (saklanan dosya yolu dahil; API cevabına konmaz)."""
    return await db.fetch_one(
        "SELECT id, filename, stored_path, status, chunking, chunk_count FROM documents WHERE id = %s",
        (document_id,),
    )


async def find_duplicate(content_hash: str) -> dict | None:
    """Aynı içerikli, işlenmiş ya da işlenmekte olan en eski belge. Başarısız belgeler kopya sayılmaz."""
    return await db.fetch_one(
        f"SELECT {DOCUMENT_COLUMNS} {DOCUMENT_FROM} "
        "WHERE d.content_hash = %s AND d.status IN ('processing', 'ready') ORDER BY d.created_at LIMIT 1",
        (content_hash,),
    )


async def insert_document(
    *,
    document_id: UUID,
    filename: str,
    path: Path,
    size: int,
    content_hash: str,
    collection_id: UUID,
    tags: list[str],
    metadata: dict,
    chunking: dict,
    source_type: str = "file",
    source_url: str | None = None,
) -> dict:
    await db.execute(
        "INSERT INTO documents (id, filename, stored_path, size_bytes, content_hash, file_type, source_type, "
        "source_url, collection_id, tags, metadata, chunking, stage, progress, heartbeat_at) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'queued', 0, now())",
        (
            document_id,
            filename,
            str(path),
            size,
            content_hash,
            path.suffix.lower().lstrip("."),
            source_type,
            source_url,
            collection_id,
            tags,
            Jsonb(metadata),
            Jsonb(chunking),
        ),
    )
    return await get_document(document_id)


async def list_documents(
    *,
    tags: list[str] | None = None,
    collection_id: UUID | None = None,
    file_types: list[str] | None = None,
    status: str | None = None,
    source_type: str | None = None,
    query: str | None = None,
    sort: str = "created_at",
    order: str = "desc",
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict], int]:
    """(belgeler, süzgeçlere uyan toplam sayı). Süzgeç verilmezse tüm belgeler, yeniden eskiye."""
    where: list[str] = []
    params: dict[str, Any] = {}
    if tags:
        # Verilen etiketlerin hepsini taşıyan belgeler (büyük/küçük harf ayırmadan).
        where.append(
            "(SELECT array_agg(lower(t)) FROM unnest(d.tags) AS t) @> %(tags)s::text[]"
        )
        params["tags"] = [tag.lower() for tag in tags]
    if collection_id is not None:
        where.append("d.collection_id = %(collection_id)s")
        params["collection_id"] = collection_id
    if file_types:
        where.append(
            r"COALESCE(d.file_type, lower(substring(d.stored_path from '\.([A-Za-z0-9]+)$'))) = ANY(%(types)s)"
        )
        params["types"] = [t.lower().lstrip(".") for t in file_types]
    if status:
        where.append("d.status = %(status)s")
        params["status"] = status
    if source_type:
        where.append("d.source_type = %(source_type)s")
        params["source_type"] = source_type
    if query:
        where.append("d.filename ILIKE %(query)s")
        params["query"] = "%" + query.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_") + "%"

    condition = f"WHERE {' AND '.join(where)}" if where else ""
    direction = "ASC" if order == "asc" else "DESC"
    sql = (
        f"SELECT {DOCUMENT_COLUMNS} {DOCUMENT_FROM} {condition} "
        f"ORDER BY {SORT_COLUMNS[sort]} {direction} NULLS LAST, d.created_at DESC, d.id"
    )
    if limit is not None:
        sql += " LIMIT %(limit)s OFFSET %(offset)s"
        params |= {"limit": limit, "offset": offset}
    rows = await db.fetch_all(sql, params)
    if limit is None:
        return rows, len(rows)
    total = await db.fetch_one(f"SELECT count(*) AS n {DOCUMENT_FROM} {condition}", params)
    return rows, total["n"]


async def begin_processing(document_id: UUID, *, allowed: tuple[str, ...]) -> bool:
    """Belgeyi yeniden işleme kuyruğuna alır. Durumu `allowed` içinde değilse (ör. zaten işleniyorsa) False.

    Parçalama ayarları burada değil, işleme başarıyla bitince yazılır: yarıda kalan bir yeniden indeksleme
    belgenin kaydını, hâlâ duran eski parçalarıyla tutarsız bırakmaz.
    """
    updated = await db.execute(
        "UPDATE documents SET status = 'processing', stage = 'queued', progress = 0, stage_detail = NULL, "
        "error = NULL, reindex_error = NULL, heartbeat_at = now(), updated_at = now() "
        "WHERE id = %s AND status = ANY(%s)",
        (document_id, list(allowed)),
    )
    return updated > 0
