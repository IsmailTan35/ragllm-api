"""End-to-end check of the retrieval area: against a running backend (default: the development instance on 8011).

    docker exec -e API_URL=http://localhost:8000 ragllm-dev-retrieval python tests/smoke_retrieval.py

`API_URL`: the target backend (as seen from inside the container). The script uploads its own small documents
and deletes them at the end; it touches no other data. The reranker and Qdrant are optional services: if up,
their behavior is checked; if down, that search carries on without them (the output says which was checked).
Steps that need the LLM (query expansion, chat) count as FAIL if Ollama has no answer model;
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
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""), flush=True)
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
        raise RuntimeError(f"No document found in the upload response: {r.text[:300]}")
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
    print(f"Target: {API}  (run id {RUN})")
    documents: dict[str, str] = {}
    conversations: list[str] = []
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(300, connect=10)) as client:
        try:
            await run_checks(client, documents, conversations)
        finally:
            section("Cleanup")
            for conversation_id in conversations:
                await client.delete(f"/api/conversations/{conversation_id}")
            for name, document_id in documents.items():
                r = await client.delete(f"/api/documents/{document_id}")
                check(f"{name} deleted", r.status_code in (204, 404), f"HTTP {r.status_code}")
            await after_cleanup(client, documents)

    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed.")
    for name, _, info in failed:
        print(f"  FAIL: {name}" + (f" — {info}" if info else ""))
    return 1 if failed else 0


state: dict = {"qdrant": False}


async def run_checks(client: httpx.AsyncClient, documents: dict[str, str], conversations: list[str]) -> None:
    section("Status and configuration")
    health = (await client.get("/api/health")).json()
    check("backend is up", health.get("status") == "ok")
    check("search router is loaded", "search" not in health.get("router_errors", {}), str(health.get("router_errors")))

    r = await client.get("/api/search/config")
    config = r.json()
    check("GET /api/search/config 200", r.status_code == 200)
    check("configuration: modes", config.get("modes") == ["hybrid", "vector", "keyword"], str(config.get("modes")))
    check("configuration: expansion modes", config.get("query_expansions") == ["none", "multi_query", "hyde"])
    check("configuration: stores", [s["name"] for s in config.get("vector_stores", [])] == ["pgvector", "qdrant"])
    defaults = config.get("defaults", {})
    check("configuration: defaults", all(k in defaults for k in (
        "mode", "top_k", "candidates", "vector_weight", "keyword_weight", "rrf_k", "keyword_ranker", "rerank",
        "rerank_candidates", "query_expansion", "vector_store", "native_hybrid")), str(defaults))
    check("configuration: reranker status", isinstance(config.get("reranker", {}).get("available"), bool))
    reranker_up = bool(config.get("reranker", {}).get("available"))

    r = await client.get("/api/vector-stores")
    stores = {s["name"]: s for s in r.json().get("stores", [])}
    check("GET /api/vector-stores 200", r.status_code == 200 and set(stores) == {"pgvector", "qdrant"})
    check("pgvector: available, index parameters", stores["pgvector"].get("available") is True
          and {"m", "ef_construction", "ef_search"} <= set(stores["pgvector"].get("index", {})),
          str(stores["pgvector"]))
    qdrant_up = state["qdrant"] = bool(stores["qdrant"].get("available"))
    check("qdrant: status record and sync information", "sync" in stores["qdrant"], str(stores["qdrant"]))
    print(f"  (reranker: {'UP' if reranker_up else 'DOWN'}, qdrant: {'UP' if qdrant_up else 'DOWN'})")

    section("Document upload")
    documents["tr"] = await upload(client, f"soguk-zincir-{RUN}.md", DOC_TR)
    documents["en"] = await upload(client, f"forklift-{RUN}.md", DOC_EN)
    statuses = [await wait_ready(client, doc_id) for doc_id in documents.values()]
    if not check("both documents were processed", statuses == ["ready", "ready"], str(statuses)):
        return
    own = list(documents.values())
    tr_name = f"soguk-zincir-{RUN}.md"

    section("The three existing search modes")
    legacy = {"id", "content", "page", "document_id", "filename", "vector_rank", "keyword_rank", "vector_score",
              "keyword_score", "score"}
    for mode in ("hybrid", "vector", "keyword"):
        hits = await search(client, f"{CODE} formu ne zaman doldurulur?", mode=mode, document_ids=own)
        check(f"{mode}: the right document is ranked first", bool(hits) and hits[0]["filename"] == tr_name,
              str([h["filename"] for h in hits]))
        check(f"{mode}: old fields are still there, new fields were added",
              bool(hits) and legacy | {"rerank_score", "rerank_rank"} <= set(hits[0]),
              str(sorted(hits[0]) if hits else []))
    hits = await search(client, CODE, mode="keyword")
    check("keyword: the unique code is found among all documents", bool(hits) and hits[0]["filename"] == tr_name)
    hits = await search(client, "How often is the forklift battery watered?", mode="vector", document_ids=own)
    check("vector: an English question finds the English document",
          bool(hits) and hits[0]["filename"] == f"forklift-{RUN}.md")
    check("default request = hybrid", [h["id"] for h in await search(client, CODE, document_ids=own)]
          == [h["id"] for h in await search(client, CODE, mode="hybrid", document_ids=own)])
    check("empty document filter: no results", await search(client, CODE, document_ids=[]) == [])

    section("Hybrid fusion options")
    vector_ids = [h["id"] for h in await search(client, "sevkiyat sıcaklığı", mode="vector", document_ids=own)]
    zero_kw = await search(client, "sevkiyat sıcaklığı", mode="hybrid", keyword_weight=0, document_ids=own)
    check("keyword_weight=0: same order as vector", [h["id"] for h in zero_kw] == vector_ids)
    # CODE is a short code query; the code boost is turned off to see the wave 0 formula.
    old = await search(client, CODE, rrf_k=60, vector_weight=1, keyword_weight=1, code_boost=False, document_ids=own)
    check("rrf_k=60, 1:1: wave 0 score", bool(old) and old[0]["vector_rank"] and old[0]["keyword_rank"]
          and abs(old[0]["score"] - (1 / (60 + old[0]["vector_rank"]) + 1 / (60 + old[0]["keyword_rank"]))) < 1e-9)
    hits = await search(client, f"{CODE} formu", mode="keyword", keyword_ranker="bm25", document_ids=own)
    check("keyword_ranker=bm25 works",
          bool(hits) and hits[0]["filename"] == tr_name and hits[0]["keyword_score"] > 0)
    for body in ({"mode": "fuzzy"}, {"vector_store": "faiss"}, {"query_expansion": "x"}, {"keyword_ranker": "tfidf"},
                 {"rrf_k": 0}):
        r = await client.post("/api/search", json={"query": "x", **body})
        check(f"invalid {next(iter(body))}: 422", r.status_code == 422, f"HTTP {r.status_code}")

    section("Reranker")
    query = "Sıcaklık sınırı aşılırsa sevkiyata ne olur?"
    off = await detail(client, query, rerank=False, document_ids=own)
    check("rerank off: fields are empty, no timing", all(h["rerank_score"] is None for h in off["hits"])
          and "rerank_ms" not in off["timings"] and "rerank" not in off["extra"])
    on = await detail(client, query, rerank=True, top_k=2, document_ids=own)
    report = on["extra"].get("rerank", {})
    check("rerank on: returns results and respects top_k", 1 <= len(on["hits"]) <= 2, str(len(on["hits"])))
    check("rerank on: the option was written to the trace", on["options"].get("rerank") is True)
    if reranker_up:
        check("rerank was applied (extra.rerank.applied)", report.get("applied") is True, str(report))
        check("rerank_ms was written", on["timings"].get("rerank_ms", 0) > 0, str(on["timings"]))
        scores = [h["rerank_score"] for h in on["hits"]]
        check("rerank_score descending, rerank_rank 1..n", all(isinstance(s, float) for s in scores)
              and scores == sorted(scores, reverse=True)
              and [h["rerank_rank"] for h in on["hits"]] == list(range(1, len(scores) + 1)), str(scores))
        check("rerank: the right document is ranked first", on["hits"][0]["filename"] == tr_name)
    else:
        check("reranker down: search carried on and it was written to the trace",
              report.get("applied") is False and bool(report.get("error"))
              and all(h["rerank_score"] is None for h in on["hits"]), str(report))

    section("Query expansion")
    none = await detail(client, query, query_expansion="none", document_ids=own)
    check("none: a single query, no expansion trace", len(none["queries"]) == 1 and "expansion" not in none["extra"])
    if SKIP_LLM:
        print("  (SMOKE_SKIP_LLM: multi_query, hyde and chat were skipped)")
    else:
        multi = await detail(client, query, query_expansion="multi_query", expansion_queries=2, document_ids=own)
        produced = multi["extra"].get("expansion", {})
        check("multi_query: extra queries were generated and written to the trace", len(multi["queries"]) >= 2
              and len(produced.get("queries", [])) == len(multi["queries"]) - 1 and not produced.get("error"),
              str(produced))
        check("multi_query: expand_ms was written, the result is right", multi["timings"].get("expand_ms", 0) > 0
              and bool(multi["hits"]) and multi["hits"][0]["filename"] == tr_name, str(multi["timings"]))
        hyde = await detail(client, query, query_expansion="hyde", document_ids=own)
        kinds = [q["kind"] for q in hyde["queries"]]
        produced = hyde["extra"].get("expansion", {})
        check("hyde: a hypothetical answer was generated and written to the trace", kinds == ["original", "hyde"]
              and produced.get("queries", [{}])[0].get("kind") == "hyde" and not produced.get("error"), str(produced))
        check("hyde: the hypothetical answer is used only in vector search", hyde["queries"][-1].get("keyword") is False
              and hyde["queries"][-1].get("vector") is True)
        check("hyde: the result is right", bool(hyde["hits"]) and hyde["hits"][0]["filename"] == tr_name)
        skipped = await detail(client, query, query_expansion="hyde", mode="keyword", document_ids=own)
        check("hyde + keyword mode: skipped, search worked", "skipped" in skipped["extra"].get("expansion", {})
              and len(skipped["queries"]) == 1)

    section("Vector stores")
    pg = await detail(client, query, vector_store="pgvector", mode="vector", top_k=3, document_ids=own)
    check("pgvector: search and store trace", bool(pg["hits"]) and pg["extra"]["vector_store"]["used"] == "pgvector")
    efs = await search(client, query, mode="vector", ef_search=200, top_k=3, document_ids=own)
    check("the ef_search option works", [h["id"] for h in efs] == [h["id"] for h in pg["hits"]])
    qd = await detail(client, query, vector_store="qdrant", mode="vector", top_k=3, document_ids=own)
    if qdrant_up:
        synced = await wait_synced(client)
        check("qdrant: new documents were synced automatically", synced.get("sync", {}).get("in_sync") is True
              and synced["count"] == synced["sync"]["pending"]["postgres_count"], str(synced.get("sync")))
        qd = await detail(client, query, vector_store="qdrant", mode="vector", top_k=3, document_ids=own)
        check("qdrant: search came from Qdrant", qd["extra"]["vector_store"].get("used") == "qdrant", str(qd["extra"]))
        check("qdrant and pgvector give the same order", [h["id"] for h in qd["hits"]] == [h["id"] for h in pg["hits"]],
              f"{[h['id'] for h in qd['hits']]} / {[h['id'] for h in pg['hits']]}")
        check("qdrant: similarity scores are equal", all(abs(a["vector_score"] - b["vector_score"]) < 1e-3
              for a, b in zip(qd["hits"], pg["hits"], strict=False)))
        hybrid = await detail(client, f"{CODE} formu", vector_store="qdrant", mode="hybrid", document_ids=own)
        check("qdrant + hybrid (application RRF)", bool(hybrid["hits"]) and hybrid["hits"][0]["filename"] == tr_name
              and hybrid["hits"][0]["keyword_rank"] is not None)
        native = await detail(client, f"{CODE} formu", vector_store="qdrant", native_hybrid=True, document_ids=own)
        check("qdrant native hybrid (dense + sparse)", native["extra"]["vector_store"].get("native_hybrid") is True
              and bool(native["hits"]) and native["hits"][0]["filename"] == tr_name
              and native["hits"][0]["keyword_rank"] == 1, str(native["extra"]))
        r = await client.post("/api/vector-stores/qdrant/sync")
        check("POST /api/vector-stores/qdrant/sync",
              r.status_code == 200 and ("upserted" in r.json() or r.json().get("skipped")),
              r.text[:200])
    else:
        check("qdrant down: search carried on with pgvector and it was written to the trace", bool(qd["hits"])
              and qd["extra"]["vector_store"].get("used") == "pgvector"
              and bool(qd["extra"]["vector_store"].get("error")),
              str(qd["extra"]))
        r = await client.post("/api/vector-stores/qdrant/sync")
        check("qdrant down: the sync endpoint returns 503", r.status_code == 503, f"HTTP {r.status_code}")
    native_pg = await detail(client, CODE, vector_store="pgvector", native_hybrid=True, document_ids=own)
    check("pgvector + native_hybrid: falls back to application RRF", bool(native_pg["hits"])
          and native_pg["extra"]["vector_store"].get("native_hybrid") is False)

    if SKIP_LLM:
        return
    section("Chat stream (/api/chat)")
    plain = await chat(client, "Sevkiyatlar hangi sıcaklık aralığında taşınır?", {"document_ids": own})
    conversations.append(plain["conversation_id"])
    check("stream with default options: meta, sources, token, done", plain.get("status") == 200
          and [t for t in plain["types"] if t in ("meta", "sources", "token", "done")]
          == ["meta", "sources", "token", "done"]
          and not plain["error"], f"{plain['types']} {plain['error']}")
    check("the answer has sources",
          bool(plain["sources"]) and plain["sources"][0]["filename"] == tr_name and bool(plain["answer"]))
    full = await chat(client, "Sıcaklık 8 derecenin üzerine çıkarsa hangi form doldurulur?",
                      {"document_ids": own, "rerank": True, "query_expansion": "multi_query", "expansion_queries": 2,
                       "vector_store": "qdrant", "top_k": 2})
    conversations.append(full["conversation_id"])
    check("stream with rerank + multi_query + qdrant",
          "done" in full["types"] and not full["error"] and bool(full["answer"]),
          f"{full['types']} {full['error']}")
    check("the answer contains the form code", CODE in full["answer"], full["answer"][:200])
    if full["trace_id"]:
        trace = (await client.get(f"/api/traces/{full['trace_id']}")).json()
        timings, extra = trace.get("timings", {}), trace.get("extra", {})
        check("trace: expand_ms and the generated queries", timings.get("expand_ms", 0) > 0
              and len(extra.get("expansion", {}).get("queries", [])) >= 1, str(extra.get("expansion")))
        check("trace: reranker status", extra.get("rerank", {}).get("applied") is reranker_up
              and (("rerank_ms" in timings) if reranker_up else True), str(extra.get("rerank")))
        check("trace: the store used",
              extra.get("vector_store", {}).get("used") == ("qdrant" if qdrant_up else "pgvector"),
              str(extra.get("vector_store")))
        check("trace: options", trace.get("options", {}).get("rerank") is True
              and trace["options"].get("query_expansion") == "multi_query", str(trace.get("options")))
        if reranker_up:
            check("trace: rerank_score on the chunks", all("rerank_score" in h for h in trace.get("hits", [])))
    else:
        check("trace was saved", False, "the done event has no trace_id")


async def after_cleanup(client: httpx.AsyncClient, documents: dict[str, str]) -> None:
    if not documents:
        return
    hits = await search(client, CODE, mode="keyword")
    check("the deleted document does not appear in search", all(RUN not in h["filename"] for h in hits))
    if state["qdrant"]:
        synced = await wait_synced(client)
        check("deleting the document also removed it from Qdrant", synced.get("sync", {}).get("in_sync") is True
              and synced["count"] == synced["sync"]["pending"]["postgres_count"], str(synced.get("sync")))
        hits = await search(
            client, "aşı sevkiyatı soğuk zincir karantina", mode="vector", vector_store="qdrant", top_k=10
        )
        check("qdrant search does not return the deleted document", all(RUN not in h["filename"] for h in hits))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
