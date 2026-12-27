"""Database migrations: applies the `app/migrations/NNNN_name.sql` files in order, once each.

Rules:
- The file name has the form `NNNN_name.sql` (four digits, lowercase letters/digits/underscore). Numbers
  are handed out in ranges per area (0010 retrieval, 0020 ingestion, 0030 evaluation, 0040 chat); if two
  files use the same number the application does not start.
- Every file with no record in the `schema_migrations` table is applied in number order, in its own
  transaction. If a file fails only that one is rolled back and startup stops; earlier ones stay applied.
- The order is not "those after the highest recorded number": a 0012 added later is applied even when
  0020 is already applied. So a migration must not depend on a migration outside its own range.
- Do not change an applied file; add a new file for the change. If one is changed, a warning is logged
  at startup but the file is not run again.
- The `__EMBED_DIM__` placeholder is replaced with the `EMBED_DIM` setting.
- Each file runs inside a transaction, so `CREATE INDEX CONCURRENTLY` cannot be used.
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
# Two processes starting at the same time (e.g. --reload or two containers) must not run the same migration.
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
        # A line-ending difference (CRLF/LF) must not change the checksum.
        raw = self.path.read_text(encoding="utf-8").replace("\r\n", "\n")
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def render(sql: str, embed_dim: int) -> str:
    return sql.replace("__EMBED_DIM__", str(embed_dim))


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Returns the migration files in the folder in number order; a bad name or a duplicate number raises."""
    found: dict[int, Migration] = {}
    for path in sorted(directory.glob("*.sql")):
        match = FILENAME_RE.match(path.name)
        if match is None:
            raise MigrationError(f"Invalid migration file name: {path.name} (expected: NNNN_name.sql)")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(
                f"The same migration number is used by two files: {found[version].filename} and {path.name}"
            )
        found[version] = Migration(version, match.group(2), path)
    return [found[v] for v in sorted(found)]


def pending(migrations: list[Migration], applied: set[int]) -> list[Migration]:
    """Those not applied yet, in number order."""
    return sorted((m for m in migrations if m.version not in applied), key=lambda m: m.version)


async def apply_pending(conn: AsyncConnection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Applies the pending migrations; returns the names of the applied files.

    `conn` must be in autocommit mode (a connection from the pool is not; `run` sets this).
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
                    "%s was changed after it was applied; it will not be run again. "
                    "Add a new migration file for the change.",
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
                raise MigrationError(f"Could not apply {migration.filename}: {exc}") from exc
            log.info("Applied migration: %s", migration.filename)
            applied_names.append(migration.filename)
    finally:
        await conn.execute("SELECT pg_advisory_unlock(%s)", (ADVISORY_LOCK_KEY,))
    return applied_names


async def run() -> list[str]:
    """Takes a connection from the pool and applies the pending migrations (called at API startup)."""
    from . import db

    async with db.pool.connection() as conn:
        await conn.set_autocommit(True)
        try:
            return await apply_pending(conn)
        finally:
            await conn.set_autocommit(False)
