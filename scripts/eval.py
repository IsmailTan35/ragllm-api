"""Arama kalitesini ölçer: doğru belge ilk K sonuç içinde geliyor mu?

Girdi (stdin), her satırda bir JSON:
    {"question": "İade süresi kaç gün?", "expected_file": "iade-politikasi.pdf", "expected_page": 2}
"expected_page" isteğe bağlıdır.

Çalıştırma (PowerShell):
    Get-Content eval\\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
"""

import asyncio
import json
import sys

from app import db, ollama, retrieval
from app.config import settings


def _matches(hit: dict, case: dict) -> bool:
    if hit["filename"] != case["expected_file"]:
        return False
    page = case.get("expected_page")
    return page is None or hit["page"] == page


async def main() -> None:
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    cases = [json.loads(line) for line in sys.stdin if line.strip()]
    if not cases:
        print("Soru bulunamadı. Girdiyi stdin üzerinden verin.")
        return

    await db.init()
    hits_at_k = 0
    reciprocal_ranks = 0.0
    try:
        for case in cases:
            results = await retrieval.search(case["question"])
            rank = next((i for i, hit in enumerate(results, start=1) if _matches(hit, case)), None)
            if rank:
                hits_at_k += 1
                reciprocal_ranks += 1 / rank
            status = f"sıra {rank}" if rank else "BULUNAMADI"
            print(f"[{status:>11}] {case['question']}")
    finally:
        await ollama.client.aclose()
        await db.close()

    total = len(cases)
    print()
    print(f"Soru sayısı       : {total}")
    print(f"İsabet@{settings.top_k:<2}         : {hits_at_k}/{total} ({hits_at_k / total:.0%})")
    print(f"MRR               : {reciprocal_ranks / total:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
