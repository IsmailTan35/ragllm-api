"""Compares search configurations on the same questions: Hit@1/@3/@6, MRR and stage latencies.

`scripts/eval.py` measures a single configuration; this script runs a list of configurations (or a ready
preset) one after another and prints a Markdown table. It uses the same search stages as chat
(`app.rag.pipeline.search`); no answer is generated.

Running (PowerShell; questions from stdin, in the same format as `eval.py`):

    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    Get-Content eval\\questions.jsonl -Encoding utf8 |
        docker compose exec -T backend python -m scripts.bench_retrieval --preset modes

Options:
    --preset NAME           ready preset (can be given several times): modes, fusion, ranker, rerank,
                            expansion, stores, ef, default
    --config "name:k=v,k=v" single configuration; the keys are RagOptions fields (can be given several times)
                            e.g. --config "bm25-kw0.3:keyword_ranker=bm25,keyword_weight=0.3,rrf_k=10"
    --first N / --skip N    the first N questions / skip the first N (e.g. the original 30 questions: --first 30)
    --repeat N              run each question N times; latency percentiles are computed over all repeats
    --cache                 keep the embedding and LLM (query expansion) calls in memory: speeds up grid
                            searches, but the embed/expand timings become meaningless
    --all-docs              do not limit the search to the evaluation documents (default: if the database
                            has other documents, only the files the questions expect are searched)
    --verbose               for each configuration, print the questions not found at rank 1
    --json FILE             also write the results as JSON

Latencies are affected by other jobs sharing the GPU and the database; measure a few times and compare.
"""

import argparse
import asyncio
import json
import math
import sys
from itertools import product

from app import db
from app.llm import ollama
from app.rag import pipeline

KS = (1, 3, 6)
STAGES = ("expand", "embed", "search", "rerank", "total")


def parse_value(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_config(spec: str) -> tuple[str, dict]:
    """ "name:key=value,key=value" → (name, options). If no name is given, the spec itself becomes the name."""
    name, sep, rest = spec.partition(":")
    if not sep:
        name, rest = spec, spec
    options = {}
    for pair in filter(None, (p.strip() for p in rest.split(","))):
        key, eq, value = pair.partition("=")
        if not eq:
            raise ValueError(f"Geçersiz yapılandırma parçası: {pair!r} (beklenen: anahtar=değer)")
        options[key.strip()] = parse_value(value.strip())
    return name.strip(), options


def preset(name: str) -> list[tuple[str, dict]]:
    """Ready presets. Each item is (name, RagOptions fields)."""
    if name == "default":
        return [("varsayılan", {})]
    if name == "modes":
        return [
            ("vector", {"mode": "vector"}),
            ("keyword (ts_rank_cd)", {"mode": "keyword", "keyword_ranker": "ts_rank_cd"}),
            ("keyword (bm25)", {"mode": "keyword", "keyword_ranker": "bm25"}),
            ("hybrid eski (k=60, 1:1, ts_rank_cd)",
             {"mode": "hybrid", "rrf_k": 60, "vector_weight": 1, "keyword_weight": 1, "keyword_ranker": "ts_rank_cd"}),
            ("hybrid varsayılan", {"mode": "hybrid"}),
        ]
    if name == "fusion":
        out = []
        for ranker, rrf_k, kw in product(("ts_rank_cd", "bm25"), (2, 5, 10, 20, 60), (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)):
            out.append((f"{ranker} k={rrf_k} kw={kw}",
                        {"mode": "hybrid", "keyword_ranker": ranker, "rrf_k": rrf_k, "keyword_weight": kw,
                         "vector_weight": 1.0}))
        return out
    if name == "candidates":
        return [(f"candidates={n}", {"candidates": n}) for n in (5, 10, 20, 30, 60)]
    if name == "rerank":
        return [
            ("vector", {"mode": "vector", "rerank": False}),
            ("vector + rerank", {"mode": "vector", "rerank": True}),
            ("hybrid", {"mode": "hybrid", "rerank": False}),
            ("hybrid + rerank (10 aday)", {"mode": "hybrid", "rerank": True, "rerank_candidates": 10}),
            ("hybrid + rerank (20 aday)", {"mode": "hybrid", "rerank": True, "rerank_candidates": 20}),
            ("hybrid + rerank (30 aday)", {"mode": "hybrid", "rerank": True, "rerank_candidates": 30}),
            ("keyword + rerank", {"mode": "keyword", "rerank": True}),
        ]
    if name == "expansion":
        return [
            (f"{mode} / {expansion}", {"mode": mode, "query_expansion": expansion, "rerank": False})
            for mode in ("vector", "hybrid")
            for expansion in ("none", "multi_query", "hyde")
        ]
    if name == "stores":
        return [
            ("pgvector / vector", {"vector_store": "pgvector", "mode": "vector"}),
            ("qdrant / vector", {"vector_store": "qdrant", "mode": "vector"}),
            ("pgvector / hybrid", {"vector_store": "pgvector", "mode": "hybrid"}),
            ("qdrant / hybrid (uygulama RRF)", {"vector_store": "qdrant", "mode": "hybrid"}),
            ("qdrant / hybrid (kendi hibriti)", {"vector_store": "qdrant", "mode": "hybrid", "native_hybrid": True}),
        ]
    if name == "ef":
        return [
            (f"{store} ef_search={ef}", {"vector_store": store, "mode": "vector", "ef_search": ef})
            for store in ("pgvector", "qdrant")
            for ef in (None, 10, 40, 200)
        ]
    raise ValueError(f"Bilinmeyen deney kümesi: {name}")


def percentile(values: list[float], p: float) -> float | None:
    """Percentile by the nearest-rank method (p: 0–100)."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def expected_files(case: dict) -> set[str]:
    """The question's expected documents; counted as in `scripts.eval` (any one is a hit for multi-doc questions)."""
    return {case["expected_file"], *(case.get("expected_files") or [])}


def first_rank(hits: list[dict], case: dict) -> int | None:
    for i, hit in enumerate(hits, start=1):
        if hit["filename"] in expected_files(case) and case.get("expected_page") in (None, hit["page"]):
            return i
    return None


def summarize(ranks: list[int | None], ks: tuple[int, ...] = KS) -> dict:
    """Hit@K (per K) and MRR for the largest K; questions not found count as 0."""
    total = len(ranks)
    top = max(ks)
    return {
        "questions": total,
        **{f"hit@{k}": sum(1 for r in ranks if r and r <= k) for k in ks},
        "mrr": round(sum(1 / r for r in ranks if r and r <= top) / total, 4) if total else 0.0,
    }


def format_table(results: list[dict]) -> str:
    def ms(value: float | None) -> str:
        return "-" if value is None else f"{value:.1f}"

    lines = [
        "| Yapılandırma | İsabet@1 | İsabet@3 | İsabet@6 | MRR | genişletme p50 | embed p50 | arama p50 / p95 | "
        "rerank p50 / p95 | toplam p50 / p95 (ms) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        n, t = r["questions"], r["timings"]
        lines.append(
            f"| {r['name']} | {r['hit@1']}/{n} | {r['hit@3']}/{n} | {r['hit@6']}/{n} | {r['mrr']:.3f} | "
            f"{ms(t['expand']['p50'])} | {ms(t['embed']['p50'])} | "
            f"{ms(t['search']['p50'])} / {ms(t['search']['p95'])} | "
            f"{ms(t['rerank']['p50'])} / {ms(t['rerank']['p95'])} | {ms(t['total']['p50'])} / {ms(t['total']['p95'])} |"
        )
    return "\n".join(lines)


def install_cache() -> None:
    """Keeps embedding and LLM calls in memory (same input → same output; temperature 0)."""
    embed, chat = ollama.embed, ollama.chat
    embed_cache: dict[str, list[float]] = {}
    chat_cache: dict[str, str] = {}

    async def cached_embed(texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in embed_cache]
        if missing:
            for text, vector in zip(missing, await embed(missing), strict=True):
                embed_cache[text] = vector
        return [embed_cache[t] for t in texts]

    async def cached_chat(messages, *args, **kwargs) -> str:
        key = json.dumps([messages, args, kwargs], ensure_ascii=False, sort_keys=True, default=str)
        if key not in chat_cache:
            chat_cache[key] = await chat(messages, *args, **kwargs)
        return chat_cache[key]

    ollama.embed = cached_embed
    ollama.chat = cached_chat


async def eval_document_ids(cases: list[dict]) -> list | None:
    """If the database has documents other than the evaluation ones, limits the search to the expected files.

    If several documents share a name, the oldest is used. Returns None (no filter) if there are no others.
    """
    names = sorted({name for case in cases for name in expected_files(case)})
    rows = await db.fetch_all(
        "SELECT DISTINCT ON (filename) id, filename FROM documents WHERE filename = ANY(%s) AND status = 'ready' "
        "ORDER BY filename, created_at",
        (names,),
    )
    total = await db.fetch_one("SELECT count(*) AS n FROM documents")
    missing = set(names) - {row["filename"] for row in rows}
    if missing:
        print(f"UYARI: veritabanında olmayan beklenen dosyalar: {', '.join(sorted(missing))}", file=sys.stderr)
    if total["n"] == len(rows):
        return None
    print(f"Not: veritabanında {total['n']} belge var; arama {len(rows)} değerlendirme belgesiyle sınırlandı.",
          file=sys.stderr)
    return [row["id"] for row in rows]


async def run_config(name: str, overrides: dict, cases: list[dict], repeat: int, document_ids) -> dict:
    options = pipeline.RagOptions(**{"top_k": max(KS), "document_ids": document_ids, **overrides})
    ranks: list[int | None] = []
    timings: dict[str, list[float]] = {stage: [] for stage in STAGES}
    notes: set[str] = set()
    for attempt in range(repeat):
        for case in cases:
            ctx = await pipeline.search(case["question"], options)
            if attempt == 0:
                ranks.append(first_rank(ctx.hits, case))
            for stage in STAGES:
                if f"{stage}_ms" in ctx.trace.timings:
                    timings[stage].append(ctx.trace.timings[f"{stage}_ms"])
            # Silent fallbacks (reranker or store down) must not distort the measurement.
            for key in ("rerank", "vector_store", "expansion"):
                error = ctx.trace.extra.get(key, {}).get("error")
                if error:
                    notes.add(f"{key}: {error}")
    return {
        "name": name,
        "options": overrides,
        **summarize(ranks),
        "ranks": ranks,
        "timings": {s: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for s, v in timings.items()},
        "notes": sorted(notes),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arama yapılandırmalarını karşılaştırır (sorular stdin'den).")
    parser.add_argument("--preset", action="append", default=[], help="hazır deney kümesi")
    parser.add_argument("--config", action="append", default=[], help='"ad:anahtar=değer,..." biçiminde yapılandırma')
    parser.add_argument("--first", type=int, default=None, help="yalnızca ilk N soru")
    parser.add_argument("--skip", type=int, default=0, help="ilk N soruyu atla")
    parser.add_argument("--repeat", type=int, default=1, help="her soruyu N kez çalıştır (gecikme için)")
    parser.add_argument("--cache", action="store_true", help="embedding ve LLM çağrılarını bellekte sakla")
    parser.add_argument("--all-docs", action="store_true", help="aramayı değerlendirme belgeleriyle sınırlama")
    parser.add_argument("--verbose", action="store_true", help="ilk sırada bulunamayan soruları yaz")
    parser.add_argument("--json", default=None, help="sonuçları bu dosyaya JSON olarak yaz")
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat en az 1 olmalı")
    return args


async def main() -> None:
    args = parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    cases = [json.loads(line) for line in sys.stdin if line.strip()]
    cases = [case for case in cases if case.get("expected_file")]
    cases = cases[args.skip : args.skip + args.first if args.first else None]
    if not cases:
        print("Soru bulunamadı. Girdiyi stdin üzerinden verin.")
        return
    configs = [c for name in args.preset for c in preset(name)] + [parse_config(spec) for spec in args.config]
    if not configs:
        configs = preset("default")
    if args.cache:
        install_cache()

    await db.init()
    results = []
    try:
        document_ids = None if args.all_docs else await eval_document_ids(cases)
        for name, overrides in configs:
            result = await run_config(name, overrides, cases, args.repeat, document_ids)
            results.append(result)
            print(f"  {name}: İsabet@1 {result['hit@1']}/{result['questions']}, MRR {result['mrr']:.3f}",
                  file=sys.stderr, flush=True)
    finally:
        await ollama.client.aclose()
        await db.close()

    print(format_table(results))
    for result in results:
        for note in result["notes"]:
            print(f"\nUYARI ({result['name']}): {note}")
    if args.verbose:
        for result in results:
            misses = [(rank, case["question"]) for rank, case in zip(result["ranks"], cases, strict=True) if rank != 1]
            print(f"\n{result['name']}: ilk sırada olmayan {len(misses)} soru")
            for rank, question in misses:
                print(f"  [{'sıra ' + str(rank) if rank else 'YOK':>6}] {question}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump({"questions": len(cases), "results": results}, out, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
