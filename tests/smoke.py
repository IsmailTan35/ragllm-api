"""End-to-end API smoke test. Runs inside the backend image, on the compose network (see smoke.ps1).

    python /tests/smoke.py main      # items 1,3,4,5,6; leaves a document + conversation behind for persistence
    python /tests/smoke.py persist   # after the backend restarts: is the data still there, then cleanup
"""

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
import psycopg

API = os.environ.get("SMOKE_API", "http://backend:8000")
DB_URL = os.environ["DATABASE_URL"]
HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures"
STATE = HERE / ".smoke-state.json"

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


async def db_count(sql: str, params: tuple) -> int:
    async with await psycopg.AsyncConnection.connect(DB_URL) as conn:
        cur = await conn.execute(sql, params)
        return (await cur.fetchone())[0]


async def upload(client: httpx.AsyncClient, name: str) -> httpx.Response:
    data = (FIXTURES / name).read_bytes()
    return await client.post("/api/documents", files=[("files", (name, data, "application/octet-stream"))])


async def wait_ready(client: httpx.AsyncClient, document_id: str, timeout: float = 300) -> tuple[dict, float]:
    start = time.monotonic()
    while True:
        docs = (await client.get("/api/documents")).json()
        doc = next(d for d in docs if d["id"] == document_id)
        if doc["status"] != "processing" or time.monotonic() - start > timeout:
            return doc, time.monotonic() - start
        await asyncio.sleep(0.2)


async def search(client: httpx.AsyncClient, query: str, top_k: int | None = None, **extra) -> list[dict]:
    body = {"query": query} | ({"top_k": top_k} if top_k else {}) | extra
    r = await client.post("/api/search", json=body)
    r.raise_for_status()
    return r.json()


def rank_of(hits: list[dict], filename: str, needle: str | None = None) -> int | None:
    for i, hit in enumerate(hits, start=1):
        if hit["filename"] == filename and (needle is None or needle.lower() in hit["content"].lower()):
            return i
    return None


async def chat(client: httpx.AsyncClient, message: str, conversation_id: str | None = None,
               options: dict | None = None) -> dict:
    """Reads the NDJSON stream; returns the event order, the answer and the latencies."""
    body = {"message": message} | ({"conversation_id": conversation_id} if conversation_id else {})
    if options:
        body["options"] = options
    out = {"types": [], "answer": "", "sources": [], "query": None, "conversation_id": None,
           "error": None, "t_sources": None, "t_first_token": None, "tokens": 0, "trace_id": None, "done": None}
    start = time.monotonic()
    async with client.stream("POST", "/api/chat", json=body) as r:
        out["status"] = r.status_code
        out["content_type"] = r.headers.get("content-type", "")
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            kind = event["type"]
            if kind != "token" or not out["types"] or out["types"][-1] != "token":
                out["types"].append(kind)
            if kind == "meta":
                out["conversation_id"] = event["conversation_id"]
            elif kind == "sources":
                out["sources"], out["query"] = event["sources"], event.get("query")
                out["t_sources"] = time.monotonic() - start
            elif kind == "token":
                if out["t_first_token"] is None:
                    out["t_first_token"] = time.monotonic() - start
                out["answer"] += event["text"]
                out["tokens"] += 1
            elif kind == "error":
                out["error"] = event["message"]
            elif kind == "done":
                out["done"], out["trace_id"] = event, event.get("trace_id")
    out["t_total"] = time.monotonic() - start
    return out


def show_chat(label: str, c: dict) -> None:
    answer = " ".join(c["answer"].split())
    print(f"  {label}: order={c['types']} sources={len(c['sources'])} "
          f"sources_latency={c['t_sources'] or 0:.2f}s first_token={c['t_first_token'] or 0:.2f}s "
          f"total={c['t_total']:.2f}s token_events={c['tokens']}")
    if c["query"]:
        print(f"    search query: {c['query']}")
    print(f"    answer: {answer[:400]}", flush=True)


# ---------------------------------------------------------------------------- main


async def main_phase(client: httpx.AsyncClient) -> None:
    section("1) Health")
    health = (await client.get("/api/health")).json()
    print(f"  {health}")
    check("health: embed_ready and llm_ready are true", health.get("embed_ready") and health.get("llm_ready"))

    # Clean up test documents left over from earlier interrupted runs (fixture names only).
    names = {p.name for p in FIXTURES.iterdir()}
    for doc in (await client.get("/api/documents")).json():
        if doc["filename"] in names:
            await client.delete(f"/api/documents/{doc['id']}")

    section("3) Document processing")
    expectations = {
        "izin-politikasi.md": {"used_ocr": False, "pages": 1, "chunks": (2, 4)},
        "iade-proseduru.docx": {"used_ocr": False, "pages": 1, "chunks": (1, 3)},
        "server-maintenance.pdf": {"used_ocr": False, "pages": 2, "chunks": (2, 4)},
        "kargo-taranmis.pdf": {"used_ocr": True, "pages": 1, "chunks": (1, 2)},
    }
    ids: dict[str, str] = {}
    for name, want in expectations.items():
        r = await upload(client, name)
        if not check(f"{name}: upload 202", r.status_code == 202, f"HTTP {r.status_code}"):
            print(f"    {r.text[:300]}")
            continue
        ids[name] = r.json()[0]["id"]
        doc, seconds = await wait_ready(client, ids[name])
        lo, hi = want["chunks"]
        ok = (doc["status"] == "ready" and lo <= (doc["chunk_count"] or 0) <= hi
              and doc["used_ocr"] == want["used_ocr"] and doc["page_count"] == want["pages"])
        check(
            f"{name}: ready, chunk count {lo}-{hi}, used_ocr={want['used_ocr']}", ok,
            f"status={doc['status']} chunks={doc['chunk_count']} pages={doc['page_count']} "
            f"used_ocr={doc['used_ocr']} time={seconds:.1f}s error={doc['error']}",
        )
    r = await upload(client, "desteklenmeyen.xyz")
    check("unsupported extension 400", r.status_code == 400, f"HTTP {r.status_code} {r.text[:120]}")

    # Rank and answer expectations are checked only against the documents this test uploaded (document_ids):
    # the expectations stay the same even when other documents (e.g. eval/docs) are loaded. Unfiltered search
    # is checked separately: queries with unique codes, stop-word queries and section "4b".
    corpus = list(ids.values())

    if "kargo-taranmis.pdf" in ids:
        hits = await search(client, "kargo ücretsiz 750 lira", 3, document_ids=corpus)
        ocr_hit = next((h for h in hits if h["filename"] == "kargo-taranmis.pdf"), None)
        text = ocr_hit["content"] if ocr_hit else ""
        check("OCR text has the Turkish characters right", all(w in text for w in ["Siparişler", "ücretsizdir", "İstanbul"]),
              " ".join(text.split())[:160])

    section("4) Search")
    cases = [
        # (label, query, expected file, phrase that must appear in the chunk, worst rank, must keyword_rank be set)
        ("semantic TR (different words)", "Bir personel senede ne kadar tatil yapabilir?", "izin-politikasi.md", "14 iş günü", 2, None),
        ("semantic TR (OCR document)", "Paketim kaç günde elime ulaşır?", "kargo-taranmis.pdf", "teslim edilir", 2, None),
        ("semantic EN", "How often is the data saved to a safe copy?", "server-maintenance.pdf", "backup", 3, None),
        ("cross-language (TR question, EN document)", "Yedekler ne kadar süre saklanıyor?", "server-maintenance.pdf", "35 days", 3, None),
        ("exact code", "ERR-7Q42", "server-maintenance.pdf", "ERR-7Q42", 1, True),
        ("exact code (TR document)", "RMA-4471", "iade-proseduru.docx", "RMA-4471", 1, True),
        ("TR inflection: 'kargo' ~ 'kargoya/kargo'", "kargoların teslimi", "kargo-taranmis.pdf", "kargo", 2, True),
        ("TR inflection: 'izinler' ~ 'izin/izni'", "mazeret izinlerinde verilen günler", "izin-politikasi.md", "mazeret", 2, True),
        ("EN inflection: 'backups retained' ~ 'backup/retain'", "retaining backups", "server-maintenance.pdf", "retained", 2, True),
    ]
    for label, query, filename, needle, worst, need_kw in cases:
        hits = await search(client, query, document_ids=corpus)
        rank = rank_of(hits, filename, needle)
        hit = hits[rank - 1] if rank else {}
        ok = rank is not None and rank <= worst
        if need_kw:
            ok = ok and hit.get("keyword_rank") is not None
        check(f"{label}: «{query}»", ok,
              f"rank={rank} vector_rank={hit.get('vector_rank')} keyword_rank={hit.get('keyword_rank')} "
              f"score={hit.get('score', 0):.4f} ← {hit.get('filename')}")
    hits = await search(client, "ERR-7Q42")
    check("result fields: vector_rank, keyword_rank, score, page, document_id",
          bool(hits) and all(k in hits[0] for k in ["vector_rank", "keyword_rank", "score", "page", "document_id", "content", "filename"])
          and hits[0]["vector_rank"] is not None and hits[0]["keyword_rank"] is not None and hits[0]["page"] == 2,
          f"first result: page={hits[0]['page'] if hits else None}")
    for query, kw_empty in [("ve ile bu ne", True), ("the and of", True), ("Bu ne için and the?", True),
                            ("?!... ---", True), ("a:b & c | !d (e) 'f' \\", False)]:
        r = await client.post("/api/search", json={"query": query})
        body = r.json() if r.status_code == 200 else []
        with_kw = sum(1 for h in body if h["keyword_rank"])
        check(f"stop-word / special-character query does not fail: «{query}»",
              r.status_code == 200 and len(body) > 0 and (with_kw == 0 or not kw_empty),
              f"HTTP {r.status_code}, {len(body)} results (vector only), with keyword_rank set={with_kw}")
    r = await client.post("/api/search", json={"query": ""})
    check("empty query 422", r.status_code == 422, f"HTTP {r.status_code}")

    section("4b) Search mode and document filter")
    default_hits = await search(client, "ERR-7Q42")
    hybrid_hits = await search(client, "ERR-7Q42", mode="hybrid")
    check("hybrid when mode is omitted", [h["id"] for h in default_hits] == [h["id"] for h in hybrid_hits] and bool(default_hits))
    hits = await search(client, "ERR-7Q42", mode="keyword")
    check("keyword mode: exact code ranked 1st, vector_rank empty",
          rank_of(hits, "server-maintenance.pdf", "ERR-7Q42") == 1
          and all(h["vector_rank"] is None and h["keyword_rank"] is not None for h in hits),
          f"{len(hits)} results, first={hits[0]['filename'] if hits else None}")
    hits = await search(client, "How often is the data saved to a safe copy?", mode="vector", document_ids=corpus)
    check("vector mode: semantic question in the top 3, keyword_rank empty, order matches vector_rank",
          (rank_of(hits, "server-maintenance.pdf", "backup") or 99) <= 3
          and all(h["keyword_rank"] is None for h in hits)
          and [h["vector_rank"] for h in hits] == list(range(1, len(hits) + 1)),
          f"rank={rank_of(hits, 'server-maintenance.pdf', 'backup')} vector_rank={[h['vector_rank'] for h in hits]}")
    check("vector_score and keyword_score fields", bool(hits) and all(0 < h["vector_score"] <= 1 and h["keyword_score"] is None for h in hits))
    r = await client.post("/api/search", json={"query": "x", "mode": "fuzzy"})
    check("invalid mode 422", r.status_code == 422, f"HTTP {r.status_code}")
    only = ids["izin-politikasi.md"]
    for mode in ("hybrid", "vector", "keyword"):
        hits = await search(client, "ERR-7Q42 backup izin", 50, mode=mode, document_ids=[only])
        check(f"document_ids filter ({mode}): only the selected document",
              bool(hits) and all(h["document_id"] == only for h in hits),
              f"{len(hits)} results, documents={sorted({h['filename'] for h in hits})}")
    hits = await search(client, "ERR-7Q42", document_ids=[])
    check("empty document_ids: no results", hits == [])

    section("5) Chat")
    scoped = {"document_ids": corpus}
    c1 = await chat(client, "İade talebi nasıl oluşturulur?", options=scoped)
    show_chat("question 1", c1)
    conversation_id = c1["conversation_id"]
    check("NDJSON order is meta, sources, token..., done",
          c1["types"] == ["meta", "sources", "token", "done"] and "ndjson" in c1["content_type"],
          f"{c1['types']} content-type={c1['content_type']}")
    check("answer is grounded in the document (RMA-4471 / Siparişlerim)",
          "RMA-4471" in c1["answer"] or "Siparişlerim" in c1["answer"])
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", c1["answer"])]
    cited_files = {s["filename"] for s in c1["sources"] if s["n"] in cited}
    check("answer cites sources as [n] and the source is the right document",
          bool(cited) and "iade-proseduru.docx" in cited_files, f"citations={sorted(set(cited))} files={sorted(cited_files)}")

    c2 = await chat(client, "peki o ne kadar sürüyor?", conversation_id, options=scoped)
    show_chat("follow-up question", c2)
    check("follow-up question is in the same conversation", c2["conversation_id"] == conversation_id)
    check("follow-up question was rewritten as a standalone query (contains iade)", "iade" in (c2["query"] or "").lower(), c2["query"] or "")
    check("follow-up question: the right context is in the first 2 sources", rank_of(c2["sources"], "iade-proseduru.docx") in (1, 2),
          f"sources={[s['filename'] for s in c2['sources']]}")
    # "O ne kadar sürüyor?" matches two places in the document: the time to resolve the request (14 days) and the
    # return periods by product group (15 / 30 / 7 days). The model may pick either; both are grounded answers.
    check("follow-up answer contains a period from the document (14 gün or 15/30/7 gün)",
          bool(re.search(r"\b(14|15|30|7)\s+gün", c2["answer"])), c2["answer"][:120])

    c3 = await chat(client, "Şirketin genel müdürünün adı nedir ve hangi üniversiteden mezun olmuştur?")
    show_chat("question not in the documents", c3)
    unknown = re.search(r"bulunm[ıau]|yer alm[ıa]|bilgi yok|bilmiyorum|mevcut değil|belirtilm|içermiyor", c3["answer"], re.I)
    check("model says it does not know when the answer is not in the documents", bool(unknown) and c3["error"] is None)

    c4 = await chat(client, "What should I do when I see ERR-7Q42?", options=scoped)
    show_chat("English question", c4)
    check("English question: resync_standby.sh and a citation", "resync_standby" in c4["answer"] and bool(re.search(r"\[\d+\]", c4["answer"])))
    check("English answer to an English question", bool(re.search(r"\b(the|run|script)\b", c4["answer"])) and not re.search(r"[ğışĞİŞ]", c4["answer"]))

    conv = (await client.get(f"/api/conversations/{conversation_id}")).json()
    roles = [m["role"] for m in conv.get("messages", [])]
    check("messages are read back (user, assistant, user, assistant)",
          roles == ["user", "assistant", "user", "assistant"]
          and conv["messages"][1]["content"] == c1["answer"] and len(conv["messages"][1]["sources"]) == len(c1["sources"]),
          f"roles={roles} title={conv.get('title')!r}")
    listed = [c["id"] for c in (await client.get("/api/conversations")).json()]
    check("conversation is in the list", conversation_id in listed)
    r = await client.post("/api/chat", json={"message": "x", "conversation_id": "00000000-0000-0000-0000-000000000000"})
    check("missing conversation 404", r.status_code == 404, f"HTTP {r.status_code}")

    section("5b) Traces and chat options")
    check("done event carries trace_id", all(c["trace_id"] for c in (c1, c2, c3, c4)), f"{c1['done']}")
    t1 = (await client.get(f"/api/traces/{c1['trace_id']}")).json()
    timing_keys = {"embed_ms", "search_ms", "first_token_ms", "llm_ms", "total_ms"}
    check("trace: question, conversation, model, answer message",
          t1.get("question") == "İade talebi nasıl oluşturulur?" and t1.get("conversation_id") == conversation_id
          and t1.get("model") == health["llm_model"] and t1.get("message_id") == conv["messages"][1]["id"]
          and t1.get("error") is None,
          f"model={t1.get('model')} message_id={t1.get('message_id')}")
    check("trace: stage timings (no rewrite on the first question)",
          set(t1.get("timings", {})) == timing_keys and all(v >= 0 for v in t1["timings"].values())
          and t1["timings"]["first_token_ms"] <= t1["timings"]["llm_ms"] <= t1["timings"]["total_ms"],
          f"{t1.get('timings')}")
    check("trace: chunks in the same order as the sources, with ranks and scores",
          [(h["n"], h["document_id"], h["chunk_id"]) for h in t1.get("hits", [])]
          == [(s["n"], s["document_id"], s["chunk_id"]) for s in c1["sources"]]
          and all({"vector_rank", "keyword_rank", "vector_score", "keyword_score", "score", "filename", "page"} <= set(h) for h in t1["hits"])
          and all("content" not in h for h in t1["hits"]),
          f"{len(t1.get('hits', []))} chunks")
    check("trace: options given in the request", t1.get("options", {}).get("document_ids") == corpus, f"{t1.get('options')}")
    t3 = (await client.get(f"/api/traces/{c3['trace_id']}")).json()
    check("trace: defaults when the request gives no options", t3.get("options", {}).get("mode") == "hybrid" and t3["options"].get("top_k") == len(c3["sources"])
          and t3["options"].get("rerank") is False and t3["options"].get("document_ids") is None, f"{t3.get('options')}")
    t2 = (await client.get(f"/api/traces/{c2['trace_id']}")).json()
    check("trace: rewritten query and rewrite_ms on the follow-up question",
          t2.get("rewritten_query") == c2["query"] != t2.get("question") and t2.get("timings", {}).get("rewrite_ms", 0) > 0,
          f"{t2.get('rewritten_query')!r} rewrite_ms={t2.get('timings', {}).get('rewrite_ms')}")

    c5 = await chat(client, "Yıllık izin kaç gündür?", options={"mode": "vector", "top_k": 2, "document_ids": [ids["izin-politikasi.md"]]})
    show_chat("question with options", c5)
    t5 = (await client.get(f"/api/traces/{c5['trace_id']}")).json()
    check("chat options: vector, top_k=2, only the selected document",
          c5["error"] is None and 1 <= len(c5["sources"]) <= 2
          and all(s["filename"] == "izin-politikasi.md" for s in c5["sources"])
          and all(h["keyword_rank"] is None for h in t5.get("hits", []))
          and t5.get("options", {}).get("mode") == "vector" and t5["options"].get("document_ids") == [ids["izin-politikasi.md"]],
          f"sources={[s['filename'] for s in c5['sources']]} options={t5.get('options')}")
    r = await client.post("/api/chat", json={"message": "x", "options": {"mode": "fuzzy"}})
    check("invalid chat option 422", r.status_code == 422, f"HTTP {r.status_code}")

    page = (await client.get("/api/traces", params={"limit": 2})).json()
    mine = (await client.get("/api/traces", params={"conversation_id": conversation_id, "limit": 100})).json()
    check("trace list: paged, newest first, without chunks",
          len(page.get("items", [])) == 2 and page["total"] >= 5 and page["limit"] == 2 and page["offset"] == 0
          and page["items"][0]["created_at"] >= page["items"][1]["created_at"]
          and "hits" not in page["items"][0] and "hit_count" in page["items"][0],
          f"total={page.get('total')} first={page.get('items', [{}])[0].get('question')!r}")
    page2 = (await client.get("/api/traces", params={"limit": 2, "offset": 2})).json()
    check("trace list: the second page has different records",
          not {t["id"] for t in page2.get("items", [])} & {t["id"] for t in page["items"]} and len(page2.get("items", [])) == 2)
    check("trace list: filter by conversation", [t["id"] for t in mine.get("items", [])] == [c2["trace_id"], c1["trace_id"]] and mine["total"] == 2
          and mine["items"][1]["hit_count"] == len(c1["sources"]))
    r = await client.get("/api/traces/00000000-0000-0000-0000-000000000000")
    check("missing trace 404", r.status_code == 404, f"HTTP {r.status_code}")

    section("6) Deletion")
    doc_id = ids["server-maintenance.pdf"]
    before = await db_count("SELECT count(*) FROM chunks WHERE document_id = %s", (doc_id,))
    r = await client.delete(f"/api/documents/{doc_id}")
    after = await db_count("SELECT count(*) FROM chunks WHERE document_id = %s", (doc_id,))
    hits = await search(client, "ERR-7Q42", 50)
    check("deleting a document deletes its chunks", r.status_code == 204 and before > 0 and after == 0
          and rank_of(hits, "server-maintenance.pdf") is None, f"HTTP {r.status_code}, chunks {before} → {after}")
    r = await client.delete(f"/api/documents/{doc_id}")
    check("deleting a deleted document again 404", r.status_code == 404, f"HTTP {r.status_code}")

    for extra in (c3, c4, c5):
        cid = extra["conversation_id"]
        before = await db_count("SELECT count(*) FROM messages WHERE conversation_id = %s", (cid,))
        r = await client.delete(f"/api/conversations/{cid}")
        after = await db_count("SELECT count(*) FROM messages WHERE conversation_id = %s", (cid,))
        gone = (await client.get(f"/api/conversations/{cid}")).status_code
        trace_gone = (await client.get(f"/api/traces/{extra['trace_id']}")).status_code
        check("deleting a conversation deletes its messages and traces",
              r.status_code == 204 and before == 2 and after == 0 and gone == 404 and trace_gone == 404,
              f"HTTP {r.status_code}, messages {before} → {after}, GET afterwards {gone}, trace {trace_gone}")

    # Left behind for item 7
    remaining = {n: i for n, i in ids.items() if n != "server-maintenance.pdf"}
    chunks = await db_count("SELECT count(*) FROM chunks WHERE document_id = ANY(%s::uuid[])", (list(remaining.values()),))
    STATE.write_text(json.dumps({"documents": remaining, "conversation_id": conversation_id, "chunks": chunks,
                                 "messages": len(roles)}), encoding="utf-8")


async def persist_phase(client: httpx.AsyncClient) -> None:
    section("7) Persistence after a restart")
    state = json.loads(STATE.read_text(encoding="utf-8"))
    docs = {d["id"]: d for d in (await client.get("/api/documents")).json()}
    alive = [docs.get(i, {}).get("status") for i in state["documents"].values()]
    check("documents are still there and ready", all(s == "ready" for s in alive), f"{len(alive)} documents: {alive}")
    chunks = await db_count("SELECT count(*) FROM chunks WHERE document_id = ANY(%s::uuid[])", (list(state["documents"].values()),))
    check("chunks are still there", chunks == state["chunks"] > 0, f"{state['chunks']} → {chunks}")
    hits = await search(client, "RMA-4471", document_ids=list(state["documents"].values()))
    check("search works after the restart", rank_of(hits, "iade-proseduru.docx", "RMA-4471") == 1)
    hits = await search(client, "RMA-4471 numaralı iade formu", mode="keyword")
    check("unfiltered search also finds the test document", rank_of(hits, "iade-proseduru.docx", "RMA-4471") == 1,
          f"first={hits[0]['filename'] if hits else None}")
    conv = await client.get(f"/api/conversations/{state['conversation_id']}")
    count = len(conv.json().get("messages", [])) if conv.status_code == 200 else 0
    check("the conversation and its messages are still there", count == state["messages"], f"{state['messages']} → {count} messages")
    uploads = await db_count("SELECT count(*) FROM documents WHERE id = ANY(%s::uuid[])", (list(state["documents"].values()),))
    stored = [Path("/data/uploads") / f"{i}{Path(n).suffix}" for n, i in state["documents"].items()]
    if Path("/data/uploads").exists():
        check("uploaded files are still on disk", all(p.exists() for p in stored) and uploads == len(stored))

    section("Cleanup")
    for doc_id in state["documents"].values():
        await client.delete(f"/api/documents/{doc_id}")
    await client.delete(f"/api/conversations/{state['conversation_id']}")
    check("test files were also deleted from disk", not any(p.exists() for p in stored))
    STATE.unlink(missing_ok=True)


async def run() -> int:
    phase = sys.argv[1] if len(sys.argv) > 1 else "main"
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(600, connect=10)) as client:
        await (main_phase if phase == "main" else persist_phase)(client)
    failed = [name for name, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(run()))
