"""Arama kalitesini ölçer: doğru belge ilk K sonuç içinde geliyor mu?

Girdi (stdin), her satırda bir JSON:
    {"question": "İade süresi kaç gün?", "expected_file": "iade-politikasi.pdf", "expected_page": 2}
"expected_page" isteğe bağlıdır.

Çalıştırma (PowerShell):
    Get-Content eval\\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
    ... | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3

Seçenekler:
    --mode {hybrid,vector,keyword}   arama modu (varsayılan: hybrid)
    --top-k N                        bakılan sonuç sayısı (varsayılan: TOP_K ayarı)

Betik, sohbetle aynı arama aşamalarını (`app.rag.pipeline.search`) çalıştırır; LLM çağrılmaz.
"""

import argparse
import asyncio
import json
import sys

from app import db
from app.llm import ollama
from app.rag import pipeline, retrieval


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arama değerlendirmesi (sorular stdin'den okunur).")
    parser.add_argument("--mode", choices=retrieval.MODES, default="hybrid", help="arama modu")
    parser.add_argument("--top-k", type=int, default=None, help="bakılan sonuç sayısı (varsayılan: TOP_K)")
    args = parser.parse_args(argv)
    if args.top_k is not None and not 1 <= args.top_k <= 50:
        parser.error("--top-k 1 ile 50 arasında olmalı")
    return args


def matches(hit: dict, case: dict) -> bool:
    if hit["filename"] != case["expected_file"]:
        return False
    page = case.get("expected_page")
    return page is None or hit["page"] == page


def first_rank(hits: list[dict], case: dict) -> int | None:
    """Beklenen belgeden (ve varsa sayfadan) gelen ilk parçanın 1 tabanlı sırası."""
    return next((i for i, hit in enumerate(hits, start=1) if matches(hit, case)), None)


def summarize(ranks: list[int | None]) -> tuple[int, float]:
    """(isabet sayısı, MRR) döndürür; bulunamayan sorular None'dır ve 0 sayılır."""
    hits = sum(1 for rank in ranks if rank)
    mrr = sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 0.0
    return hits, mrr


async def main() -> None:
    args = parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    cases = [json.loads(line) for line in sys.stdin if line.strip()]
    if not cases:
        print("Soru bulunamadı. Girdiyi stdin üzerinden verin.")
        return

    options = pipeline.RagOptions(mode=args.mode, top_k=args.top_k).resolved()
    await db.init()
    ranks: list[int | None] = []
    try:
        for case in cases:
            ctx = await pipeline.search(case["question"], options)
            rank = first_rank(ctx.hits, case)
            ranks.append(rank)
            status = f"sıra {rank}" if rank else "BULUNAMADI"
            print(f"[{status:>11}] {case['question']}")
    finally:
        await ollama.client.aclose()
        await db.close()

    total = len(cases)
    hits_at_k, mrr = summarize(ranks)
    print()
    print(f"Mod               : {options.mode}")
    print(f"Soru sayısı       : {total}")
    print(f"İsabet@{options.top_k:<2}         : {hits_at_k}/{total} ({hits_at_k / total:.0%})")
    print(f"MRR               : {mrr:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
