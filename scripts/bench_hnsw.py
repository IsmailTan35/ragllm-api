"""Effect of the HNSW parameters (m, ef_construction, ef_search) on recall and latency: pgvector and Qdrant.

The evaluation set (30 chunks) is too small to measure HNSW: PostgreSQL does not use the index and Qdrant
does a full scan. So this script generates a **synthetic** set: `--vectors` unit vectors (dimension
`EMBED_DIM`) scattered around `--clusters` random centres, and `--queries` queries from the same
distribution. It does not imitate the distribution of real embeddings; the goal is to see the direction of
the parameters and how the two stores behave on the same data.

For each (m, ef_construction) an index is built (time and size are measured); for each ef_search all
queries are run: recall@K (against the first K results of the exact search) and query latency (p50/p95,
client side).

It uses its own temporary table (`bench_hnsw_vectors`) and Qdrant collection (`bench_hnsw`) and deletes
them at the end; it does not touch the `chunks` table or the real collection.

    docker compose exec -T backend python -m scripts.bench_hnsw
    docker compose exec -T backend python -m scripts.bench_hnsw --vectors 20000 --stores pgvector
"""

import argparse
import asyncio
import math
import random
import sys
import time
from array import array

import httpx
import psycopg

from app.config import settings

TABLE = "bench_hnsw_vectors"
COLLECTION = "bench_hnsw"
INDEX_CONFIGS = ((8, 32), (16, 64), (32, 128))  # (m, ef_construction)
EF_SEARCH = (10, 40, 100, 400)


def unit(values: list[float]) -> array:
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return array("f", (v / norm for v in values))


def make_data(count: int, queries: int, clusters: int, dim: int, spread: float, seed: int):
    """Clustered unit vectors. `spread`: scale of the noise around the centre (independent of the dimension)."""
    rng = random.Random(seed)
    sigma = spread / math.sqrt(dim)
    centers = [unit([rng.gauss(0, 1) for _ in range(dim)]) for _ in range(clusters)]

    def sample() -> array:
        center = centers[rng.randrange(clusters)]
        return unit([c + rng.gauss(0, sigma) for c in center])

    return [sample() for _ in range(count)], [sample() for _ in range(queries)]


def literal(vector: array) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def recall(found: list[list[int]], truth: list[list[int]]) -> float:
    hit = sum(len(set(f) & set(t)) for f, t in zip(found, truth, strict=True))
    return hit / sum(len(t) for t in truth)


def row(store: str, m, efc, ef, build_s, size_mb, rec: float, times: list[float]) -> dict:
    return {
        "store": store, "m": m, "ef_construction": efc, "ef_search": ef, "build_s": build_s, "size_mb": size_mb,
        "recall": rec, "p50": percentile(times, 50), "p95": percentile(times, 95),
    }


# ---------------------------------------------------------------- pgvector


async def bench_pgvector(vectors, queries, k: int, repeat: int) -> list[dict]:
    out = []
    async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
        await conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        dim = len(vectors[0])
        await conn.execute(f"CREATE TABLE {TABLE} (id integer PRIMARY KEY, embedding vector({dim}) NOT NULL)")
        try:
            async with conn.cursor() as cur, cur.copy(f"COPY {TABLE} (id, embedding) FROM STDIN") as copy:
                for i, vector in enumerate(vectors):
                    await copy.write_row((i, literal(vector)))
            await conn.execute(f"ANALYZE {TABLE}")
            sql = f"SELECT id FROM {TABLE} ORDER BY embedding <=> %s::vector LIMIT {k}"
            texts = [literal(q) for q in queries]

            async def run(settings_sql: list[str]) -> tuple[list[list[int]], list[float]]:
                found, times = [], []
                for attempt in range(repeat):
                    for text in texts:
                        start = time.perf_counter()
                        async with conn.transaction():
                            for statement in settings_sql:
                                await conn.execute(statement)
                            rows = await (await conn.execute(sql, (text,))).fetchall()
                        times.append((time.perf_counter() - start) * 1000)
                        if attempt == 0:
                            found.append([r[0] for r in rows])
                return found, times

            truth, times = await run(["SET LOCAL enable_indexscan = off"])
            out.append(row("pgvector", "-", "-", "exact scan", None, None, 1.0, times))
            for m, efc in INDEX_CONFIGS:
                start = time.perf_counter()
                await conn.execute(
                    f"CREATE INDEX {TABLE}_idx ON {TABLE} USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {m}, ef_construction = {efc})"
                )
                build = time.perf_counter() - start
                size = (await (await conn.execute(f"SELECT pg_relation_size('{TABLE}_idx')")).fetchone())[0] / 1e6
                for ef in EF_SEARCH:
                    found, times = await run(["SET LOCAL enable_seqscan = off", f"SET LOCAL hnsw.ef_search = {ef}"])
                    out.append(row("pgvector", m, efc, ef, build, size, recall(found, truth), times))
                await conn.execute(f"DROP INDEX {TABLE}_idx")
        finally:
            await conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
    return out


# ---------------------------------------------------------------- Qdrant


async def bench_qdrant(vectors, queries, k: int, repeat: int) -> list[dict]:
    out = []
    async with httpx.AsyncClient(base_url=settings.qdrant_url, timeout=120) as client:

        async def call(method: str, path: str, **kwargs):
            r = await client.request(method, path, **kwargs)
            r.raise_for_status()
            return r.json()["result"]

        async def run(params: dict) -> tuple[list[list[int]], list[float]]:
            found, times = [], []
            for attempt in range(repeat):
                for query in queries:
                    body = {"query": list(query), "limit": k, "with_payload": False, "params": params}
                    start = time.perf_counter()
                    result = await call("POST", f"/collections/{COLLECTION}/points/query", json=body)
                    times.append((time.perf_counter() - start) * 1000)
                    if attempt == 0:
                        found.append([p["id"] for p in result["points"]])
            return found, times

        truth = None
        try:
            for m, efc in INDEX_CONFIGS:
                await client.delete(f"/collections/{COLLECTION}")
                config = {
                    "vectors": {"size": len(vectors[0]), "distance": "Cosine"},
                    "hnsw_config": {"m": m, "ef_construct": efc},
                    # Single segment: so the measurement is not affected by the segment count.
                    "optimizers_config": {"default_segment_number": 1, "indexing_threshold": 1000},
                }
                await call("PUT", f"/collections/{COLLECTION}", json=config)
                start = time.perf_counter()
                for offset in range(0, len(vectors), 500):
                    batch = vectors[offset : offset + 500]
                    points = [{"id": offset + i, "vector": list(v)} for i, v in enumerate(batch)]
                    await call(
                        "PUT", f"/collections/{COLLECTION}/points", params={"wait": "true"}, json={"points": points}
                    )
                # Indexing continues in the background; wait until it finishes (at most 5 minutes).
                while True:
                    info = await call("GET", f"/collections/{COLLECTION}")
                    indexed = info.get("indexed_vectors_count") or 0
                    if info["status"] == "green" and indexed >= len(vectors) * 0.9:
                        break
                    if time.perf_counter() - start > 300:
                        print(
                            f"WARNING: Qdrant indexed {indexed}/{len(vectors)} vectors for m={m}; "
                            "the rest is scanned exhaustively.",
                            file=sys.stderr,
                        )
                        break
                    await asyncio.sleep(0.5)
                build = time.perf_counter() - start
                if truth is None:
                    truth, times = await run({"exact": True})
                    out.append(row("qdrant", "-", "-", "exact scan", None, None, 1.0, times))
                for ef in EF_SEARCH:
                    found, times = await run({"hnsw_ef": ef})
                    out.append(row("qdrant", m, efc, ef, build, None, recall(found, truth), times))
        finally:
            await client.delete(f"/collections/{COLLECTION}")
    return out


def format_table(rows: list[dict], k: int) -> str:
    def num(value, digits=1):
        return "-" if value is None else f"{value:.{digits}f}"

    lines = [
        f"| Store | m | ef_construction | ef_search | build (s) | index (MB) | recall@{k} | p50 (ms) | p95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['store']} | {r['m']} | {r['ef_construction']} | {r['ef_search']} | {num(r['build_s'])} | "
            f"{num(r['size_mb'])} | {r['recall']:.3f} | {r['p50']:.2f} | {r['p95']:.2f} |"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HNSW parameter benchmark (synthetic data).")
    parser.add_argument("--vectors", type=int, default=10000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--clusters", type=int, default=100)
    parser.add_argument("--spread", type=float, default=0.8, help="noise scale within a cluster")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--stores", default="pgvector,qdrant")
    return parser.parse_args(argv)


async def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(
        f"Generating {args.vectors} vectors, {args.queries} queries, {args.clusters} clusters, "
        f"dim {settings.embed_dim}...",
        file=sys.stderr,
        flush=True,
    )
    vectors, queries = make_data(args.vectors, args.queries, args.clusters, settings.embed_dim, args.spread, args.seed)
    rows: list[dict] = []
    for store in filter(None, args.stores.split(",")):
        print(f"Measuring {store}...", file=sys.stderr, flush=True)
        bench = {"pgvector": bench_pgvector, "qdrant": bench_qdrant}[store.strip()]
        rows += await bench(vectors, queries, args.k, args.repeat)
    print(format_table(rows, args.k))


if __name__ == "__main__":
    asyncio.run(main())
