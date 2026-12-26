"""Connection pool and small query helpers.

`init()` only opens the pool. Schema changes live in `app.migrate` and are applied at API startup
(`app.main`); scripts (`scripts/`) can open the pool and run queries directly.
"""

from typing import Any

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from .config import settings

pool: AsyncConnectionPool | None = None


async def init() -> None:
    global pool
    pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=10,
        open=False,
        kwargs={"row_factory": dict_row},
    )
    await pool.open(wait=True, timeout=60)


async def close() -> None:
    if pool is not None:
        await pool.close()


async def fetch_all(sql: str, params: Any = None) -> list[dict]:
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return await cur.fetchall()


async def fetch_one(sql: str, params: Any = None) -> dict | None:
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return await cur.fetchone()


async def execute(sql: str, params: Any = None) -> int:
    async with pool.connection() as conn:
        cur = await conn.execute(sql, params)
        return cur.rowcount


def vector_literal(embedding: list[float]) -> str:
    """pgvector's text format: '[0.1,0.2,...]'. Used in a query as %s::vector."""
    return "[" + ",".join(f"{x:.7g}" for x in embedding) + "]"
