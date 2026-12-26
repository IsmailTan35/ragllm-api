"""Değerlendirme API'sinin uçtan uca kontrolü (çalışan bir API'ye karşı; LLM ve veritabanı gerekir).

    docker exec -e API_URL=http://localhost:8000 ragllm-dev-eval python tests/smoke_evaluation.py

`API_URL` hedef API'dir (varsayılan http://localhost:8000). `eval/docs` belgeleri yüklü olmalıdır.
5 soruluk geçici bir veri kümesi içe aktarır; çalıştırma, ilerleme, iptal, karşılaştırma, deney matrisi ve
dışa aktarmayı sınar; oluşturduğu her şeyi (veri kümesi, çalıştırmalar, deney) sonunda siler.
"""

# ruff: noqa: E501 - tek dosyalık betik; uzun kontrol satırları bilerek bölünmedi (tests/smoke.py gibi)

import json
import os
import sys
import time

import httpx

API = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
BASE = "/api/evaluation"
NAME = f"smoke-eval-{int(time.time())}"

QUESTIONS = [
    {"question": "Bireysel müşteriler için iade süresi kaç takvim günüdür?", "expected_file": "iade-politikasi.md",
     "type": "same_words", "expected_answer": "14 takvim günü.", "key_facts": [["14"]],
     "evidence": ["14 takvim günü içinde gerekçe göstermeden"]},
    {"question": "What is the default Modbus address of the XR-3100?", "expected_file": "xr-3100-datasheet.md",
     "type": "same_words", "expected_answer": "17.", "key_facts": [["17"]], "evidence": ["using address 17 by default"]},
    {"question": "MK-SEC-2026-014 hangi sürümde giderildi?", "expected_file": "release-notes.md", "type": "code",
     "expected_answer": "GW-500 firmware 4.1.3 sürümünde.", "key_facts": [["4.1.3"]]},
    {"question": "XR-2040 hangi pillerle çalışır ve kutudan çıkan piller garanti kapsamında kaç gün korunur?",
     "expected_file": "xr-2040-teknik-ozellikler.md",
     "expected_files": ["xr-2040-teknik-ozellikler.md", "warranty-terms.md"], "type": "multi_doc",
     "expected_answer": "2 adet AA lityum pil; kutudaki piller 90 gün garantilidir.", "key_facts": [["aa"], ["90"]]},
    {"question": "Mavikuyu Teknoloji'nin genel müdürü kimdir?", "expected_file": None, "type": "unanswerable",
     "answerable": False, "expected_answer": "Belgelerde yok."},
]  # fmt: skip

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def wait_run(client: httpx.Client, run_id: str, timeout: float = 600) -> tuple[dict, list[int]]:
    """Çalıştırma bitene kadar yoklar; (son durum, görülen ilerleme değerleri) döndürür."""
    seen: list[int] = []
    start = time.monotonic()
    while True:
        run = client.get(f"{BASE}/runs/{run_id}").json()
        if not seen or seen[-1] != run["progress"]["done"]:
            seen.append(run["progress"]["done"])
        if run["status"] not in ("queued", "running") or time.monotonic() - start > timeout:
            return run, seen
        time.sleep(0.2)


def start_run(client: httpx.Client, dataset_id: str, **body) -> httpx.Response:
    return client.post(f"{BASE}/runs", json={"dataset_id": dataset_id, "scope_to_dataset": True, **body})


def main() -> int:
    client = httpx.Client(base_url=API, timeout=120)
    created_runs: list[str] = []
    dataset_id = experiment_id = None
    try:
        section("Seçenekler ve veri kümesi")
        r = client.get(f"{BASE}/options")
        check("GET /options RagOptions şemasını verir", r.status_code == 200 and "mode" in r.json()["rag_options_schema"]["properties"])

        jsonl = "\n".join(json.dumps(q, ensure_ascii=False) for q in QUESTIONS)
        r = client.post(f"{BASE}/datasets/import", json={"name": NAME, "description": "smoke", "jsonl": jsonl})
        check("JSONL içe aktarma 201", r.status_code == 201, r.text[:200] if r.status_code != 201 else "")
        dataset_id = r.json()["id"]
        check("5 soru, tür sayıları", r.json()["question_count"] == 5 and r.json()["type_counts"].get("same_words") == 2)

        r = client.post(f"{BASE}/datasets/import", json={"name": NAME, "jsonl": jsonl})
        check("Aynı ad 409", r.status_code == 409)
        r = client.post(f"{BASE}/datasets/import", json={"name": NAME + "-x", "jsonl": '{"question": "s"}\n{bozuk'})
        check("Bozuk JSONL 422 ve satır numarası", r.status_code == 422 and "satır 2" in r.text, r.text[:120])
        r = client.post(f"{BASE}/datasets/import", json={"name": NAME, "questions": QUESTIONS[:4], "replace": True})
        check("replace ile soru listesi değişir", r.status_code == 201 and r.json()["question_count"] == 4)
        r = client.post(f"{BASE}/datasets/import", json={"name": NAME, "jsonl": jsonl, "replace": True})
        check("replace ile geri alınır", r.status_code == 201 and r.json()["question_count"] == 5)

        listed = client.get(f"{BASE}/datasets").json()
        check("Veri kümesi listede", any(d["id"] == dataset_id for d in listed))
        detail = client.get(f"{BASE}/datasets/{dataset_id}").json()
        multi = detail["questions"][3]
        check("Ayrıntı: sorular, çok belgeli ve cevapsız alanlar",
              len(detail["questions"]) == 5 and len(multi["expected_files"]) == 2 and detail["questions"][4]["answerable"] is False)
        exported = client.get(f"{BASE}/datasets/{dataset_id}/export").text.strip().splitlines()
        check("JSONL dışa aktarma eski biçimle uyumlu",
              len(exported) == 5 and all("expected_file" in json.loads(line) for line in exported))

        section("Yalnızca arama çalıştırması")
        r = start_run(client, dataset_id, name="smoke hibrit", options={"mode": "hybrid"})
        check("POST /runs 202 ve kuyrukta", r.status_code == 202 and r.json()["status"] in ("queued", "running"), r.text[:200])
        retrieval_id = r.json()["id"]
        created_runs.append(retrieval_id)
        run, _ = wait_run(client, retrieval_id)
        retrieval = (run.get("metrics") or {}).get("retrieval") or {}
        check("Çalıştırma tamamlandı, ilerleme 5/5", run["status"] == "completed" and run["progress"] == {"done": 5, "total": 5, "percent": 100.0}, str(run.get("error")))
        check("Arama metrikleri: 4 soru ölçüldü (cevapsız hariç), İsabet@K ve MRR var",
              retrieval.get("count") == 4 and retrieval.get("hit_at_k", {}).get("count", 0) >= 3 and retrieval.get("mrr", 0) > 0.5,
              f"isabet={retrieval.get('hit_at_k')}, mrr={retrieval.get('mrr')}, ndcg={retrieval.get('ndcg')}")
        check("Seçenekler ve modeller kaydedildi",
              run["options"]["mode"] == "hybrid" and len(run["options"]["document_ids"]) >= 5 and run["models"]["embed"])
        check("Tür kırılımı ve gecikme yüzdelikleri", "multi_doc" in run["metrics"]["by_type"] and "p95" in run["metrics"]["latency"]["search_ms"])
        items = client.get(f"{BASE}/runs/{retrieval_id}/results").json()["items"]
        check("Soru bazında sonuçlar: parçalar metniyle saklı",
              len(items) == 5 and items[0]["hits"] and items[0]["hits"][0]["content"] and items[0]["retrieval"]["rank"] is not None)
        check("Cevapsız soruda arama metriği yok", items[4]["retrieval"] is None)
        compact = client.get(f"{BASE}/runs/{retrieval_id}/results", params={"include_content": "false"}).json()["items"]
        check("include_content=false parça metnini çıkarır", "content" not in compact[0]["hits"][0])

        r = start_run(client, dataset_id, options={"olmayan_secenek": True})
        check("Bilinmeyen seçenek 422", r.status_code == 422 and "olmayan_secenek" in r.text)
        r = start_run(client, dataset_id, options={"mode": "vector"}, question_types=["yok"])
        check("Seçime uyan soru yoksa 422", r.status_code == 422)

        section("Cevap kalitesi çalıştırması (LLM + hakem)")
        r = start_run(client, dataset_id, name="smoke cevap", options={"mode": "hybrid"}, with_answers=True)
        answer_id = r.json()["id"]
        created_runs.append(answer_id)
        run, seen = wait_run(client, answer_id)
        answers = (run.get("metrics") or {}).get("answers") or {}
        check("Tamamlandı", run["status"] == "completed", str(run.get("error")))
        check("İlerleme adım adım görüldü", len(seen) >= 3 and seen == sorted(seen), f"görülen: {seen}")
        check("Cevap metrikleri var", answers.get("count") == 5 and answers.get("accuracy") is not None,
              f"doğruluk={answers.get('accuracy')}, sadakat={answers.get('faithfulness')}, çekimser={answers.get('abstention')}")
        check("Model adları kaydedildi", bool(run["models"]["llm"]) and bool(run["models"]["judge"]))
        items = client.get(f"{BASE}/runs/{answer_id}/results").json()["items"]
        first = items[0]
        check("Soru bazında cevap, kural ve hakem kararları",
              bool(first["answer"]) and first["answer_metrics"]["facts"] is not None
              and first["answer_metrics"]["judge"]["correctness"]["verdict"] is not None and "llm_ms" in first["timings"],
              first["answer"][:80].replace("\n", " "))
        check("Atıf ve dil kontrolleri yazıldı", "cited" in first["answer_metrics"]["citations"] and "language_match" in first["answer_metrics"])

        section("İptal")
        r = start_run(client, dataset_id, name="smoke iptal", options={"mode": "vector"}, with_answers=True)
        cancel_id = r.json()["id"]
        created_runs.append(cancel_id)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = client.get(f"{BASE}/runs/{cancel_id}").json()
            if state["status"] == "running" and state["progress"]["done"] >= 1:
                break
            time.sleep(0.1)
        r = client.post(f"{BASE}/runs/{cancel_id}/cancel")
        check("POST cancel 200", r.status_code == 200, r.text[:200])
        run, _ = wait_run(client, cancel_id, timeout=60)
        check("Durum cancelled, yarım sonuçlar duruyor",
              run["status"] == "cancelled" and 1 <= run["progress"]["done"] < 5, f"ilerleme={run['progress']}")
        check("Yarım çalıştırmanın özeti de hesaplandı", (run.get("metrics") or {}).get("count") == run["progress"]["done"])
        check("Bitmiş çalıştırmayı iptal 409", client.post(f"{BASE}/runs/{cancel_id}/cancel").status_code == 409)

        section("Karşılaştırma")
        r = start_run(client, dataset_id, name="smoke anahtar kelime", options={"mode": "keyword", "top_k": 1})
        keyword_id = r.json()["id"]
        created_runs.append(keyword_id)
        wait_run(client, keyword_id)
        r = client.get(f"{BASE}/compare", params={"base": retrieval_id, "candidate": keyword_id})
        comparison = r.json()
        names = {m["metric"] for m in comparison.get("metrics", [])}
        check("Metrik farkları", r.status_code == 200 and {"retrieval.mrr", "retrieval.hit_at_1"} <= names)
        check("Değişen seçenekler", comparison["option_changes"]["mode"] == {"base": "hybrid", "candidate": "keyword"})
        questions = comparison["questions"]
        check("Soru bazında iyileşme/gerileme listeleri",
              questions["matched"] == 5 and len(questions["regressed"]) == questions["retrieval"]["regressed"],
              f"arama: {questions['retrieval']}")
        check("Kendisiyle karşılaştırma 422", client.get(f"{BASE}/compare", params={"base": retrieval_id, "candidate": retrieval_id}).status_code == 422)

        section("Deney matrisi")
        r = client.post(f"{BASE}/experiments", json={
            "dataset_id": dataset_id, "name": "smoke matris", "scope_to_dataset": True,
            "grid": {"mode": ["vector", "keyword"], "top_k": [1, 3]},
            "configs": [{"mode": "hybrid", "olmayan_secenek": 5}, {"mode": "fuzzy"}],
        })  # fmt: skip
        check("POST /experiments 202", r.status_code == 202, r.text[:200])
        experiment = r.json()
        experiment_id = experiment["id"]
        check("6 satır, 2'si atlandı ve nedeni yazıldı",
              len(experiment["rows"]) == 6 and len(experiment["skipped"]) == 2 and "olmayan_secenek" in experiment["skipped"][0]["reason"])
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            experiment = client.get(f"{BASE}/experiments/{experiment_id}").json()
            if experiment["status"] != "running":
                break
            time.sleep(0.3)
        done = [row for row in experiment["rows"] if row["status"] == "completed"]
        check("4 yapılandırma sırayla tamamlandı", experiment["status"] == "completed" and len(done) == 4)
        check("Tek tabloda özet: her satırda MRR ve İsabet@K",
              all(row["mrr"] is not None and row["hit_at_k"] is not None for row in done),
              "; ".join(f"{row['label']}: mrr={row['mrr']}" for row in done))
        check("Deney listede", any(e["id"] == experiment_id for e in client.get(f"{BASE}/experiments").json()["items"]))
        listed = client.get(f"{BASE}/runs", params={"experiment_id": experiment_id}).json()
        check("Çalıştırma listesi deneye göre süzülür", listed["total"] == 6)

        section("Dışa aktarma")
        r = client.get(f"{BASE}/runs/{answer_id}/export", params={"format": "json"})
        check("Çalıştırma JSON", r.status_code == 200 and len(r.json()["results"]) == 5 and "metrics" in r.json()["run"])
        r = client.get(f"{BASE}/runs/{answer_id}/export", params={"format": "markdown"})
        check("Çalıştırma Markdown", r.status_code == 200 and "## Arama metrikleri" in r.text and "## Cevap kalitesi" in r.text)
        r = client.get(f"{BASE}/experiments/{experiment_id}/export", params={"format": "markdown"})
        check("Deney Markdown tablosu", r.status_code == 200 and "| Yapılandırma |" in r.text and "skipped" in r.text)
        r = client.get(f"{BASE}/compare/export", params={"base": retrieval_id, "candidate": keyword_id})
        check("Karşılaştırma Markdown", r.status_code == 200 and "## Metrik farkları" in r.text)

        section("Silme")
        check("Olmayan çalıştırma 404", client.get(f"{BASE}/runs/00000000-0000-0000-0000-000000000000").status_code == 404)
        r = client.delete(f"{BASE}/runs/{keyword_id}")
        check("Çalıştırma silme 204, sonra 404",
              r.status_code == 204 and client.get(f"{BASE}/runs/{keyword_id}").status_code == 404)
        created_runs.remove(keyword_id)
        r = client.delete(f"{BASE}/experiments/{experiment_id}")
        check("Deney silme 204 (çalıştırmalarıyla)",
              r.status_code == 204 and client.get(f"{BASE}/runs", params={"experiment_id": experiment_id}).json()["total"] == 0)
        experiment_id = None
    finally:
        section("Temizlik")
        for run_id in created_runs:
            state = client.get(f"{BASE}/runs/{run_id}")
            if state.status_code == 200 and state.json()["status"] in ("queued", "running"):
                client.post(f"{BASE}/runs/{run_id}/cancel")
                wait_run(client, run_id, timeout=60)
            client.delete(f"{BASE}/runs/{run_id}")
        if experiment_id:
            client.post(f"{BASE}/experiments/{experiment_id}/cancel")
            time.sleep(2)
            client.delete(f"{BASE}/experiments/{experiment_id}")
        if dataset_id:
            r = client.delete(f"{BASE}/datasets/{dataset_id}")
            check("Veri kümesi silindi", r.status_code == 204 and client.get(f"{BASE}/datasets/{dataset_id}").status_code == 404)
        leftovers = [d for d in client.get(f"{BASE}/datasets").json() if d["name"].startswith(NAME)]
        check("Geride smoke verisi kalmadı", not leftovers)

    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} kontrol geçti", flush=True)
    for name in failed:
        print(f"  KALDI: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
