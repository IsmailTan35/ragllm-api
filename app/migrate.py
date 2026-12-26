"""Veritabanı migration'ları: `app/migrations/NNNN_ad.sql` dosyalarını sırayla ve bir kez uygular.

Kurallar:
- Dosya adı `NNNN_ad.sql` biçimindedir (dört rakam, küçük harf/rakam/alt çizgi). Numaralar alanlara
  göre aralıklı verilir (0010 erişim, 0020 içe aktarma, 0030 değerlendirme, 0040 sohbet); aynı numarayı
  iki dosya kullanırsa uygulama açılmaz.
- `schema_migrations` tablosunda kaydı olmayan her dosya, numara sırasıyla ve kendi transaction'ında
  uygulanır. Bir dosya hata verirse yalnızca o geri alınır, açılış durur; öncekiler uygulanmış kalır.
- Sıra "kayıtlı en büyük numaradan sonrakiler" değildir: 0020 uygulanmışken sonradan eklenen 0012 de
  uygulanır. Bu yüzden bir migration, kendi aralığı dışındaki bir migration'a bağımlı olmamalıdır.
- Uygulanmış bir dosyayı değiştirmeyin; değişiklik için yeni dosya açın. Değiştirilirse açılışta uyarı
  loglanır ama dosya yeniden çalıştırılmaz.
- `__EMBED_DIM__` yer tutucusu `EMBED_DIM` ayarıyla değiştirilir.
- Her dosya bir transaction içinde çalıştığı için `CREATE INDEX CONCURRENTLY` kullanılamaz.
"""

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from psycopg import AsyncConnection

from .config import settings

log = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
FILENAME_RE = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")
# Aynı anda açılan iki süreç (ör. --reload ya da iki konteyner) aynı migration'ı çalıştırmasın.
ADVISORY_LOCK_KEY = 7246001

BOOKKEEPING_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    integer PRIMARY KEY,
    name       text NOT NULL,
    checksum   text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    path: Path

    @property
    def filename(self) -> str:
        return self.path.name

    def sql(self, embed_dim: int) -> str:
        return render(self.path.read_text(encoding="utf-8"), embed_dim)

    def checksum(self) -> str:
        # Satır sonu farkı (CRLF/LF) sağlama toplamını değiştirmesin.
        raw = self.path.read_text(encoding="utf-8").replace("\r\n", "\n")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def render(sql: str, embed_dim: int) -> str:
    return sql.replace("__EMBED_DIM__", str(embed_dim))


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Klasördeki migration dosyalarını numara sırasıyla döndürür; hatalı ad ve çakışan numara hata verir."""
    found: dict[int, Migration] = {}
    for path in sorted(directory.glob("*.sql")):
        match = FILENAME_RE.match(path.name)
        if match is None:
            raise MigrationError(f"Geçersiz migration dosya adı: {path.name} (beklenen: NNNN_ad.sql)")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(
                f"Aynı migration numarası iki dosyada: {found[version].filename} ve {path.name}"
            )
        found[version] = Migration(version, match.group(2), path)
    return [found[v] for v in sorted(found)]


def pending(migrations: list[Migration], applied: set[int]) -> list[Migration]:
    """Henüz uygulanmamış olanlar, numara sırasıyla."""
    return sorted((m for m in migrations if m.version not in applied), key=lambda m: m.version)


async def apply_pending(conn: AsyncConnection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Bekleyen migration'ları uygular; uygulanan dosya adlarını döndürür.

    `conn` autocommit kipinde olmalıdır (havuzdan gelen bağlantı böyle değildir; `run` bunu ayarlar).
    """
    migrations = discover(directory)
    applied_names: list[str] = []
    await conn.execute("SELECT pg_advisory_lock(%s)", (ADVISORY_LOCK_KEY,))
    try:
        await conn.execute(BOOKKEEPING_SQL)
        cur = await conn.execute("SELECT version, checksum FROM schema_migrations")
        recorded = {row["version"]: row["checksum"] for row in await cur.fetchall()}

        for migration in migrations:
            old = recorded.get(migration.version)
            if old is not None and old != migration.checksum():
                log.warning(
                    "%s uygulandıktan sonra değiştirilmiş; yeniden çalıştırılmayacak. "
                    "Değişiklik için yeni bir migration dosyası açın.",
                    migration.filename,
                )

        for migration in pending(migrations, set(recorded)):
            try:
                async with conn.transaction():
                    await conn.execute(migration.sql(settings.embed_dim))
                    await conn.execute(
                        "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                        (migration.version, migration.name, migration.checksum()),
                    )
            except Exception as exc:
                raise MigrationError(f"{migration.filename} uygulanamadı: {exc}") from exc
            log.info("Migration uygulandı: %s", migration.filename)
            applied_names.append(migration.filename)
    finally:
        await conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
    return applied_names


async def run() -> list[str]:
    """Havuzdan bir bağlantı alıp bekleyen migration'ları uygular (API açılışında çağrılır)."""
    from . import db

    async with db.pool.connection() as conn:
        await conn.set_autocommit(True)
        try:
            return await apply_pending(conn)
        finally:
            await conn.set_autocommit(False)
