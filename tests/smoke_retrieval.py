"""End-to-end check of the retrieval area: against a running backend (default: the development instance on 8011).

    docker exec -e API_URL=http://localhost:8000 ragllm-dev-retrieval python tests/smoke_retrieval.py

`API_URL`: the target backend (as seen from inside the container). The script uploads its own small documents
and deletes them at the end; it touches no other data. The reranker and Qdrant are optional services: if up,
their behavior is checked; if down, that search carries on without them (the output says which was checked).
Steps that need the LLM (query expansion, chat) count as KALDI (failed) if Ollama has no answer model;
they can be skipped with `SMOKE_SKIP_LLM=1`.
"""

import asyncio
import json
import os
import sys
import time
import uuid

import httpx

API = os.environ.get("API_URL", "http://localhost:8011")
SKIP_LLM = os.environ.get("SMOKE_SKIP_LLM", "") not in ("", "0")
RUN = uuid.uuid4().hex[:8]
CODE = f"ZQX-{RUN.upper()}"

# Two small documents: one Turkish (the one searched for), one English (the distractor). The content is unique
# on every run (so that versions with duplicate detection also treat it as a new document).
DOC_TR = f"""# Soğuk zincir prosedürü ({RUN})

Aşı ve serum sevkiyatları 2 ile 8 derece arasında taşınır. Sıcaklık kaydedici her 5 dakikada bir ölçüm alır.
Sıcaklık 8 derecenin üzerine 30 dakikadan uzun çıkarsa sevkiyat karantinaya alınır ve {CODE} formu doldurulur.
Karantinadaki ürünler kalite güvence onayı olmadan dağıtılamaz.
"""
DOC_EN = f"""# Forklift maintenance checklist ({RUN})

Check the hydraulic oil level every morning before the first shift. Tyres are inspected weekly.
The battery of an electric forklift is watered every 10 charge cycles. Report defects to the workshop.
"""

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" — {detail}" if detail and not ok else ""), flush=True)
    return bool(ok)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def find_document(payload) -> dict | None:
    """Finds the document record in the upload response (the response may be a list or a wrapped object)."""
    if isinstance(payload, dict):
        if "id" in payload and "filename" in payload:
            return payload
        for value in payload.values():
            if (found := find_document(value)) is not None:
                return found
    elif isinstance(payload, list):
        for item in payload:
            if (found := find_document(item)) is not None:
                return found
    return None


async def upload(client: httpx.AsyncClient, name: str, text: str) -> str:
    r = await client.post("/api/documents", files=[("files", (name, text.encode("utf-8"), "text/markdown"))])
    r.raise_for_status()
    document = find_document(r.json())
    if document is None:
        raise RuntimeError(f"Yükleme cevabında belge bulunamadı: {r.text[:300]}")
    return str(document["id"])


async def wait_ready(client: httpx.AsyncClient, document_id: str, timeout: float = 180) -> str:
    start = time.monotonic()
    while True:
        r = await client.get("/api/documents")
        r.raise_for_status()
        payload = r.json()
        docs = payload if isinstance(payload, list) else payload.get("items") or payload.get("documents") or []
        doc = next((d for d in docs if str(d["id"]) == document_id), None)
        status = doc["status"] if doc else "missing"
        if status in ("ready", "failed", "missing") or time.monotonic() - start > timeout:
            return status
        await asyncio.sleep(0.3)


async def search(client: httpx.AsyncClient, query: str, **extra) -> list[dict]:
    r = await client.post("/api/search", json={"query": query, **extra})
    r.raise_for_status()
    return r.json()


async def detail(client: httpx.AsyncClient, query: str, **extra) -> dict:
    r = await client.post("/api/search/detail", json={"query": query, **extra})
    r.raise_for_status()
    return r.json()


async def chat(client: httpx.AsyncClient, message: str, options: dict) -> dict:
    out = {"types": [], "answer": "", "sources": [], "conversation_id": None, "trace_id": None, "error": None}
    async with client.stream("POST", "/api/chat", json={"message": message, "options": options}) as r:
        out["status"] = r.status_code
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            kind = event["type"]
            if kind not in out["types"]:
                out["types"].append(kind)
            if kind == "meta":
                out["conversation_id"] = event["conversation_id"]
            elif kind == "sources":
                out["sources"] = event["sources"]
            elif kind == "token":
                out["answer"] += event["text"]
            elif kind == "error":
                out["error"] = event["message"]
            elif kind == "done":
                out["trace_id"] = event.get("trace_id")
    return out


async def wait_synced(client: httpx.AsyncClient, timeout: float = 30) -> dict:
    """Waits until Qdrant is synced; returns the last status record."""
    start = time.monotonic()
    while True:
        stores = (await client.get("/api/vector-stores")).json()["stores"]
        qdrant = next(s for s in stores if s["name"] == "qdrant")
        if qdrant.get("sync", {}).get("in_sync") or time.monotonic() - start > timeout:
            return qdrant
        await asyncio.sleep(0.5)


async def main() -> int:
    print(f"Hedef: {API}  (çalıştırma kimliği {RUN})")
    documents: dict[str, str] = {}
    conversations: list[str] = []
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(300, connect=10)) as client:
        try:
            await run_checks(client, documents, conversations)
        finally:
            section("Temizlik")
            for conversation_id in conversations:
                await client.delete(f"/api/conversations/{conversation_id}")
            for name, document_id in documents.items():
                r = await client.delete(f"/api/documents/{document_id}")
                check(f"{name} silindi", r.status_code in (204, 404), f"HTTP {r.status_code}")
            await after_cleanup(client, documents)

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} kontrol geçti.")
    for name, _, info in failed:
        print(f"  KALDI: {name}" + (f" — {info}" if info else ""))
    return 1 if failed else 0


state: dict = {"qdrant": False}


async def run_checks(client: httpx.AsyncClient, documents: dict[str, str], conversations: list[str]) -> None:
    section("Durum ve yapılandırma")
    health = (await client.get("/api/health")).json()
    check("backend ayakta", health.get("status") == "ok")
    check("arama router'ı yüklendi", "search" not in health.get("router_errors", {}), str(health.get("router_errors")))

    r = await client.get("/api/search/config")
    config = r.json()
    check("GET /api/search/config 200", r.status_code == 200)
    check("yapılandırma: modlar", config.get("modes") == ["hybrid", "vector", "keyword"], str(config.get("modes")))
    check("yapılandırma: genişletme modları", config.get("query_expansions") == ["none", "multi_query", "hyde"])
    check("yapılandırma: depolar", [s["name"] for s in config.get("vector_stores", [])] == ["pgvector", "qdrant"])
    defaults = config.get("defaults", {})
    check("yapılandırma: varsayılanlar", all(k in defaults for k in (
        "mode", "top_k", "candidates", "vector_weight", "keyword_weight", "rrf_k", "keyword_ranker", "rerank",
        "rerank_candidates", "query_expansion", "vector_store", "native_hybrid")), str(defaults))
    check("yapılandırma: reranker durumu", isinstance(config.get("reranker", {}).get("available"), bool))
    reranker_up = bool(config.get("reranker", {}).get("available"))

    r = await client.get("/api/vector-stores")
    stores = {s["name"]: s for s in r.json().get("stores", [])}
    check("GET /api/vector-stores 200", r.status_code == 200 and set(stores) == {"pgvector", "qdrant"})
    check("pgvector: kullanılabilir, indeks parametreleri", stores["pgvector"].get("available") is True
          and {"m", "ef_construction", "ef_search"} <= set(stores["pgvector"].get("index", {})),
          str(stores["pgvector"]))
    qdrant_up = state["qdrant"] = bool(stores["qdrant"].get("available"))
    check("qdrant: durum kaydı ve eşitleme bilgisi", "sync" in stores["qdrant"], str(stores["qdrant"]))
    print(f"  (reranker: {'AYAKTA' if reranker_up else 'KAPALI'}, qdrant: {'AYAKTA' if qdrant_up else 'KAPALI'})")

    section("Belge yükleme")
    documents["tr"] = await upload(client, f"soguk-zincir-{RUN}.md", DOC_TR)
    documents["en"] = await upload(client, f"forklift-{RUN}.md", DOC_EN)
    statuses = [await wait_ready(client, doc_id) for doc_id in documents.values()]
    if not check("iki belge işlendi", statuses == ["ready", "ready"], str(statuses)):
        return
    own = list(documents.values())
    tr_name = f"soguk-zincir-{RUN}.md"

    section("Mevcut üç arama modu")
    legacy = {"id", "content", "page", "document_id", "filename", "vector_rank", "keyword_rank", "vector_score",
              "keyword_score", "score"}
    for mode in ("hybrid", "vector", "keyword"):
        hits = await search(client, f"{CODE} formu ne zaman doldurulur?", mode=mode, document_ids=own)
        check(f"{mode}: doğru belge ilk sırada", bool(hits) and hits[0]["filename"] == tr_name,
              str([h["filename"] for h in hits]))
        check(f"{mode}: eski alanlar duruyor, yeni alanlar eklendi",
              bool(hits) and legacy | {"rerank_score", "rerank_rank"} <= set(hits[0]),
              str(sorted(hits[0]) if hits else []))
    hits = await search(client, CODE, mode="keyword")
    check("keyword: benzersiz kod tüm belgeler içinde bulunuyor", bool(hits) and hits[0]["filename"] == tr_name)
    hits = await search(client, "How often is the forklift battery watered?", mode="vector", document_ids=own)
    check("vector: İngilizce soru İngilizce belgeyi buluyor",
          bool(hits) and hits[0]["filename"] == f"forklift-{RUN}.md")
    check("varsayılan istek = hybrid", [h["id"] for h in await search(client, CODE, document_ids=own)]
          == [h["id"] for h in await search(client, CODE, mode="hybrid", document_ids=own)])
    check("boş belge filtresi: sonuç yok", await search(client, CODE, document_ids=[]) == [])

    section("Hibrit birleştirme seçenekleri")
    vector_ids = [h["id"] for h in await search(client, "sevkiyat sıcaklığı", mode="vector", document_ids=own)]
    zero_kw = await search(client, "sevkiyat sıcaklığı", mode="hybrid", keyword_weight=0, document_ids=own)
    check("keyword_weight=0: sıra vektörle aynı", [h["id"] for h in zero_kw] == vector_ids)
    # CODE is a short code query; the code boost is turned off to see the wave 0 formula.
    old = await search(client, CODE, rrf_k=60, vector_weight=1, keyword_weight=1, code_boost=False, document_ids=own)
    check("rrf_k=60, 1:1: puan dalga 0 formülüyle aynı", bool(old) and old[0]["vector_rank"] and old[0]["keyword_rank"]
          and abs(old[0]["score"] - (1 / (60 + old[0]["vector_rank"]) + 1 / (60 + old[0]["keyword_rank"]))) < 1e-9)
    hits = await search(client, f"{CODE} formu", mode="keyword", keyword_ranker="bm25", document_ids=own)
    check("keyword_ranker=bm25 çalışıyor",
          bool(hits) and hits[0]["filename"] == tr_name and hits[0]["keyword_score"] > 0)
    for body in ({"mode": "fuzzy"}, {"vector_store": "faiss"}, {"query_expansion": "x"}, {"keyword_ranker": "tfidf"},
                 {"rrf_k": 0}):
        r = await client.post("/api/search", json={"query": "x", **body})
        check(f"geçersiz {next(iter(body))}: 422", r.status_code == 422, f"HTTP {r.status_code}")

    section("Reranker")
    query = "Sıcaklık sınırı aşılırsa sevkiyata ne olur?"
    off = await detail(client, query, rerank=False, document_ids=own)
    check("rerank kapalı: alanlar boş, süre yok", all(h["rerank_score"] is None for h in off["hits"])
          and "rerank_ms" not in off["timings"] and "rerank" not in off["extra"])
    on = await detail(client, query, rerank=True, top_k=2, document_ids=own)
    report = on["extra"].get("rerank", {})
    check("rerank açık: sonuç dönüyor ve top_k'ya uyuyor", 1 <= len(on["hits"]) <= 2, str(len(on["hits"])))
    check("rerank açık: seçenek ize yazıldı", on["options"].get("rerank") is True)
    if reranker_up:
        check("rerank uygulandı (extra.rerank.applied)", report.get("applied") is True, str(report))
        check("rerank_ms yazıldı", on["timings"].get("rerank_ms", 0) > 0, str(on["timings"]))
        scores = [h["rerank_score"] for h in on["hits"]]
        check("rerank_score azalan, rerank_rank 1..n", all(isinstance(s, float) for s in scores)
              and scores == sorted(scores, reverse=True)
              and [h["rerank_rank"] for h in on["hits"]] == list(range(1, len(scores) + 1)), str(scores))
        check("rerank: doğru belge ilk sırada", on["hits"][0]["filename"] == tr_name)
    else:
        check("reranker kapalı: arama sürdü ve ize yazıldı",
              report.get("applied") is False and bool(report.get("error"))
              and all(h["rerank_score"] is None for h in on["hits"]), str(report))

    section("Sorgu genişletme")
    none = await detail(client, query, query_expansion="none", document_ids=own)
    check("none: tek sorgu, genişletme izi yok", len(none["queries"]) == 1 and "expansion" not in none["extra"])
    if SKIP_LLM:
        print("  (SMOKE_SKIP_LLM: multi_query, hyde ve sohbet atlandı)")
    else:
        multi = await detail(client, query, query_expansion="multi_query", expansion_queries=2, document_ids=own)
        produced = multi["extra"].get("expansion", {})
        check("multi_query: ek sorgular üretildi ve ize yazıldı", len(multi["queries"]) >= 2
              and len(produced.get("queries", [])) == len(multi["queries"]) - 1 and not produced.get("error"),
              str(produced))
        check("multi_query: expand_ms yazıldı, sonuç doğru", multi["timings"].get("expand_ms", 0) > 0
              and bool(multi["hits"]) and multi["hits"][0]["filename"] == tr_name, str(multi["timings"]))
        hyde = await detail(client, query, query_expansion="hyde", document_ids=own)
        kinds = [q["kind"] for q in hyde["queries"]]
        produced = hyde["extra"].get("expansion", {})
        check("hyde: varsayımsal cevap üretildi ve ize yazıldı", kinds == ["original", "hyde"]
              and produced.get("queries", [{}])[0].get("kind") == "hyde" and not produced.get("error"), str(produced))
        check("hyde: varsayımsal cevap yalnızca vektör aramasında", hyde["queries"][-1].get("keyword") is False
              and hyde["queries"][-1].get("vector") is True)
        check("hyde: sonuç doğru", bool(hyde["hits"]) and hyde["hits"][0]["filename"] == tr_name)
        skipped = await detail(client, query, query_expansion="hyde", mode="keyword", document_ids=own)
        check("hyde + keyword modu: atlandı, arama çalıştı", "skipped" in skipped["extra"].get("expansion", {})
              and len(skipped["queries"]) == 1)

    section("Vektör depoları")
    pg = await detail(client, query, vector_store="pgvector", mode="vector", top_k=3, document_ids=own)
    check("pgvector: arama ve depo izi", bool(pg["hits"]) and pg["extra"]["vector_store"]["used"] == "pgvector")
    efs = await search(client, query, mode="vector", ef_search=200, top_k=3, document_ids=own)
    check("ef_search seçeneği çalışıyor", [h["id"] for h in efs] == [h["id"] for h in pg["hits"]])
    qd = await detail(client, query, vector_store="qdrant", mode="vector", top_k=3, document_ids=own)
    if qdrant_up:
        synced = await wait_synced(client)
        check("qdrant: yeni belgeler kendiliğinden eşitlendi", synced.get("sync", {}).get("in_sync") is True
              and synced["count"] == synced["sync"]["pending"]["postgres_count"], str(synced.get("sync")))
        qd = await detail(client, query, vector_store="qdrant", mode="vector", top_k=3, document_ids=own)
        check("qdrant: arama Qdrant'tan geldi", qd["extra"]["vector_store"].get("used") == "qdrant", str(qd["extra"]))
        check("qdrant ve pgvector aynı sırayı veriyor", [h["id"] for h in qd["hits"]] == [h["id"] for h in pg["hits"]],
              f"{[h['id'] for h in qd['hits']]} / {[h['id'] for h in pg['hits']]}")
        check("qdrant: benzerlik puanları eşit", all(abs(a["vector_score"] - b["vector_score"]) < 1e-3
              for a, b in zip(qd["hits"], pg["hits"], strict=False)))
        hybrid = await detail(client, f"{CODE} formu", vector_store="qdrant", mode="hybrid", document_ids=own)
        check("qdrant + hybrid (uygulama RRF)", bool(hybrid["hits"]) and hybrid["hits"][0]["filename"] == tr_name
              and hybrid["hits"][0]["keyword_rank"] is not None)
        native = await detail(client, f"{CODE} formu", vector_store="qdrant", native_hybrid=True, document_ids=own)
        check("qdrant kendi hibriti (yoğun + seyrek)", native["extra"]["vector_store"].get("native_hybrid") is True
              and bool(native["hits"]) and native["hits"][0]["filename"] == tr_name
              and native["hits"][0]["keyword_rank"] == 1, str(native["extra"]))
        r = await client.post("/api/vector-stores/qdrant/sync")
        check("POST /api/vector-stores/qdrant/sync",
              r.status_code == 200 and ("upserted" in r.json() or r.json().get("skipped")),
              r.text[:200])
    else:
        check("qdrant kapalı: arama pgvector ile sürdü ve ize yazıldı", bool(qd["hits"])
              and qd["extra"]["vector_store"].get("used") == "pgvector"
              and bool(qd["extra"]["vector_store"].get("error")),
              str(qd["extra"]))
        r = await client.post("/api/vector-stores/qdrant/sync")
        check("qdrant kapalı: eşitleme uç noktası 503", r.status_code == 503, f"HTTP {r.status_code}")
    native_pg = await detail(client, CODE, vector_store="pgvector", native_hybrid=True, document_ids=own)
    check("pgvector + native_hybrid: uygulama RRF'ine düşer", bool(native_pg["hits"])
          and native_pg["extra"]["vector_store"].get("native_hybrid") is False)

    if SKIP_LLM:
        return
    section("Sohbet akışı (/api/chat)")
    plain = await chat(client, "Sevkiyatlar hangi sıcaklık aralığında taşınır?", {"document_ids": own})
    conversations.append(plain["conversation_id"])
    check("varsayılan seçeneklerle akış: meta, sources, token, done", plain.get("status") == 200
          and [t for t in plain["types"] if t in ("meta", "sources", "token", "done")]
          == ["meta", "sources", "token", "done"]
          and not plain["error"], f"{plain['types']} {plain['error']}")
    check("cevap kaynak içeriyor",
          bool(plain["sources"]) and plain["sources"][0]["filename"] == tr_name and bool(plain["answer"]))
    full = await chat(client, "Sıcaklık 8 derecenin üzerine çıkarsa hangi form doldurulur?",
                      {"document_ids": own, "rerank": True, "query_expansion": "multi_query", "expansion_queries": 2,
                       "vector_store": "qdrant", "top_k": 2})
    conversations.append(full["conversation_id"])
    check("rerank + multi_query + qdrant ile akış",
          "done" in full["types"] and not full["error"] and bool(full["answer"]),
          f"{full['types']} {full['error']}")
    check("cevap formun kodunu içeriyor", CODE in full["answer"], full["answer"][:200])
    if full["trace_id"]:
        trace = (await client.get(f"/api/traces/{full['trace_id']}")).json()
        timings, extra = trace.get("timings", {}), trace.get("extra", {})
        check("iz: expand_ms ve üretilen sorgular", timings.get("expand_ms", 0) > 0
              and len(extra.get("expansion", {}).get("queries", [])) >= 1, str(extra.get("expansion")))
        check("iz: reranker durumu", extra.get("rerank", {}).get("applied") is reranker_up
              and (("rerank_ms" in timings) if reranker_up else True), str(extra.get("rerank")))
        check("iz: kullanılan depo",
              extra.get("vector_store", {}).get("used") == ("qdrant" if qdrant_up else "pgvector"),
              str(extra.get("vector_store")))
        check("iz: seçenekler", trace.get("options", {}).get("rerank") is True
              and trace["options"].get("query_expansion") == "multi_query", str(trace.get("options")))
        if reranker_up:
            check("iz: parçalarda rerank_score", all("rerank_score" in h for h in trace.get("hits", [])))
    else:
        check("iz kaydedildi", False, "done olayında trace_id yok")


async def after_cleanup(client: httpx.AsyncClient, documents: dict[str, str]) -> None:
    if not documents:
        return
    hits = await search(client, CODE, mode="keyword")
    check("silinen belge aramada çıkmıyor", all(RUN not in h["filename"] for h in hits))
    if state["qdrant"]:
        synced = await wait_synced(client)
        check("belge silinince Qdrant'tan da silindi", synced.get("sync", {}).get("in_sync") is True
              and synced["count"] == synced["sync"]["pending"]["postgres_count"], str(synced.get("sync")))
        hits = await search(
            client, "aşı sevkiyatı soğuk zincir karantina", mode="vector", vector_store="qdrant", top_k=10
        )
        check("qdrant araması silinen belgeyi döndürmüyor", all(RUN not in h["filename"] for h in hits))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
