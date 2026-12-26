"""Belge işleme: metin çıkarma, parçalama, embedding ve veritabanına yazma."""

import asyncio
import logging
from pathlib import Path
from uuid import UUID

from .. import db
from ..config import settings
from ..llm import ollama
from .chunking import chunk_text
from .parsing import extract_pages

log = logging.getLogger(__name__)


async def ingest_document(document_id: UUID, path: Path) -> None:
    """Belgeyi okur, parçalar, embedding üretir ve veritabanına yazar."""
    try:
        # Metin çıkarma ve OCR işlemciyi meşgul eder; sunucuyu kilitlememesi için ayrı thread'de çalışır.
        pages, used_ocr = await asyncio.to_thread(extract_pages, path)

        rows: list[tuple[int | None, str]] = []
        for page, text in pages:
            for piece in chunk_text(text, settings.chunk_size, settings.chunk_overlap):
                rows.append((page, piece))
        if not rows:
            raise ValueError("Belgeden metin çıkarılamadı (boş ya da okunamayan dosya).")

        embeddings = await ollama.embed([text for _, text in rows])

        async with db.pool.connection() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO chunks (document_id, idx, page, content, embedding) "
                        "VALUES (%s, %s, %s, %s, %s::vector)",
                        [
                            (document_id, idx, page, text, db.vector_literal(emb))
                            for idx, ((page, text), emb) in enumerate(zip(rows, embeddings, strict=True))
                        ],
                    )
                await conn.execute(
                    "UPDATE documents SET status = 'ready', error = NULL, page_count = %s, "
                    "chunk_count = %s, used_ocr = %s WHERE id = %s",
                    (len(pages), len(rows), used_ocr, document_id),
                )
        log.info("Belge işlendi: %s (%d parça)", path.name, len(rows))
    except Exception as exc:  # noqa: BLE001 - hata kullanıcıya belge durumu olarak gösterilir
        log.exception("Belge işlenemedi: %s", path.name)
        await db.execute(
            "UPDATE documents SET status = 'failed', error = %s WHERE id = %s",
            (str(exc)[:500], document_id),
        )


async def fail_interrupted() -> int:
    """Açılışta çağrılır: yeniden başlatma sırasında yarıda kalan işler sonsuza kadar "processing" görünmesin."""
    return await db.execute(
        "UPDATE documents SET status = 'failed', error = %s WHERE status = 'processing'",
        ("Sunucu yeniden başlatıldığı için işlem yarıda kaldı. Belgeyi tekrar yükleyin.",),
    )
