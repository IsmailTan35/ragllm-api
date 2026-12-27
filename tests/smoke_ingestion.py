"""End-to-end ingestion smoke test. Runs against a running API instance; uses HTTP only.

    docker exec -e API_URL=http://localhost:8000 ragllm-dev-ingestion python tests/smoke_ingestion.py
    docker compose run --rm --no-deps -T -e API_URL=http://backend:8000 -v ./tests:/tests backend python /tests/smoke_ingestion.py

The target address is read from the `API_URL` environment variable (default http://localhost:8012).
Every document it creates carries the `smoke-ingestion` tag and every collection the `smoke-ingestion` prefix;
the cleanup at the start and at the end deletes only those. It does not touch the evaluation documents.
Steps that need the internet (URL import) are marked SKIP (skipped) when there is no network; the test does not fail.
If the development instance reloads because of another file change, the interrupted job is resumed with "retry".
"""
# ruff: noqa: E501 - single-file script; long check lines intentionally not wrapped (same as tests/smoke.py).

import asyncio
import os
import sys
import time
from pathlib import Path

import httpx

API = os.environ.get("API_URL", "http://localhost:8012").rstrip("/")
FIXTURES = Path(__file__).parent / "fixtures"
TAG = "smoke-ingestion"
EVAL_DOCS = [
    "guvenlik-politikasi.md", "gw-500-installation-guide.md", "iade-politikasi.md", "izin-yonetmeligi.md",
    "release-notes.md", "sss.txt", "travel-expense-policy.txt", "warranty-terms.md",
    "xr-2040-teknik-ozellikler.md", "xr-3100-datasheet.md",
]  # fmt: skip
WAVE0_FIELDS = {
    "id", "filename", "size_bytes", "status", "error", "page_count", "chunk_count", "used_ocr", "created_at",
}  # fmt: skip
INTERRUPTED = "interrupted because the server restarted"

results: list[tuple[str, str, str]] = []
client: httpx.AsyncClient


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, "PASS" if ok else "FAIL", detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, detail: str) -> None:
    results.append((name, "SKIP", detail))
    print(f"  [SKIP] {name} — {detail}", flush=True)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


async def call(method: str, path: str, **kwargs) -> httpx.Response:
    """Sends a request; on connection errors while the instance is reloading, waits and retries."""
    for attempt in range(60):
        try:
            return await client.request(method, path, **kwargs)
        except httpx.TransportError:
            if attempt == 59:
                raise
            await asyncio.sleep(1)
    raise AssertionError("unreachable")


async def get(path: str, **params) -> httpx.Response:
    return await call("GET", path, params=params or None)


async def post(path: str, body: dict | None = None) -> httpx.Response:
    return await call("POST", path, json=body)


async def upload(name: str, content: bytes | None = None, **fields) -> httpx.Response:
    data = (FIXTURES / name).read_bytes() if content is None else content
    form = {"tags": TAG, "on_duplicate": "allow"} | {key: str(value) for key, value in fields.items()}
    return await call(
        "POST", "/api/documents", files=[("files", (name, data, "application/octet-stream"))], data=form
    )


async def settle(document_id: str, restart=None, timeout: float = 300, watch: list | None = None) -> dict:
    """Waits until the document leaves `processing`; each (stage, percent, detail) seen on the way is added to `watch`.

    If the job was interrupted because the server reloaded, restarts it: "retry" for the first processing,
    `restart` (a function that repeats the same request) for reindexing.
    """
    start = time.monotonic()
    restarts = 0
    while True:
        document = (await get(f"/api/documents/{document_id}")).json()
        if watch is not None:
            watch.append((document.get("stage"), document.get("progress"), document.get("stage_detail")))
        if document.get("status") != "processing":
            interrupted = INTERRUPTED in (document.get("error") or "") + (document.get("reindex_error") or "")
            if not interrupted or restarts >= 5:
                return document
            restarts += 1
            print(f"    (job was interrupted, restarting: {document['filename']})", flush=True)
            if document["status"] == "failed":
                await post(f"/api/documents/{document_id}/retry")
            elif restart is not None:
                await restart()
            else:
                return document
        if time.monotonic() - start > timeout:
            return document
        await asyncio.sleep(0.1)


async def reindex(document_id: str, **body) -> dict:
    async def start():
        return await post(f"/api/documents/{document_id}/reindex", body)

    response = await start()
    assert response.status_code == 202, f"reindex {response.status_code}: {response.text}"
    return await settle(document_id, restart=start)


async def chunks_of(document_id: str) -> list[dict]:
    items: list[dict] = []
    while True:
        page = (await get(f"/api/documents/{document_id}/chunks", limit=200, offset=len(items))).json()
        items.extend(page["items"])
        if len(items) >= page["total"] or not page["items"]:
            return items


async def search(query: str, **extra) -> list[dict]:
    response = await post("/api/search", {"query": query, "top_k": 5} | extra)
    response.raise_for_status()
    return response.json()


async def found(query: str, document_id: str, needle: str) -> tuple[bool, str]:
    hits = await search(query)
    for rank, hit in enumerate(hits, start=1):
        if str(hit["document_id"]) == document_id and needle.lower() in hit["content"].lower():
            return True, f"at rank {rank}"
    return False, "not in the top 5: " + ", ".join(f"{h['filename']}" for h in hits)


async def cleanup() -> tuple[int, int]:
    documents = (await get("/api/documents", tag=TAG)).json()
    for document in documents:
        await call("DELETE", f"/api/documents/{document['id']}")
    removed = 0
    for collection in (await get("/api/collections")).json():
        if collection["name"].startswith(TAG):
            await call("DELETE", f"/api/collections/{collection['id']}", params={"documents": "delete"})
            removed += 1
    return len(documents), removed


# ---------------------------------------------------------------------------- sections


async def test_new_types() -> None:
    section("1) New source types: processed to ready and found by search")
    cases = [
        ("urun-sayfasi.html", 1, "Vega K-900 kireç çözme kaç fincanda bir yapılır", "250 fincan"),
        ("yangin-egitimi.pptx", 3, "Yangın tatbikatında toplanma alanı neresi", "B otoparkı"),
        ("stok-listesi.xlsx", 2, "ZR-5520 lazer mesafe ölçer hangi rafta", "B-22"),
        ("vardiya-plani.csv", 1, "Gülşen Arıkan hangi vardiyada çalışıyor", "Gece"),
        ("aricilik-el-kitabi.epub", 2, "Kış için kovanda kaç kilogram bal bırakılmalı", "18 kilogram"),
        ("denetim-takvimi.eml", 1, "Tedarikçi denetiminde hangi denetim formu kullanılacak", "QF-218"),
    ]
    for name, pages, query, needle in cases:
        response = await upload(name)
        if not check(f"{name}: upload 202", response.status_code == 202, response.text[:200]):
            continue
        document = await settle(response.json()[0]["id"])
        detail = f"pages={document.get('page_count')} chunks={document.get('chunk_count')} type={document.get('file_type')}"
        ok = document["status"] == "ready" and document["page_count"] == pages and document["stage"] == "done"
        check(f"{name}: ready", ok, detail if ok else f"{detail} error={document.get('error')}")
        hit, where = await found(query, document["id"], needle)
        check(f"{name}: search finds \"{needle}\"", hit, where)

    html = next(d for d in (await get("/api/documents", tag=TAG, type="html")).json())
    text = (await get(f"/api/documents/{html['id']}/text")).json()["text"]
    noise = [word for word in ("Ana Sayfa", "Telif hakkı", "çerez", "Benzer ürünler") if word in text]
    check("HTML: navigation/footer noise removed", not noise and "1450 watt" in text, f"remaining noise: {noise}")

    response = await upload("desteklenmeyen.xyz")
    check("unsupported extension 400", response.status_code == 400, response.text[:120])


async def test_text_and_url() -> None:
    section("2) Pasted text and import from URL")
    body = {
        "text": "# Zeplin Hangarı\n\nMor kanatlı zeplin 4821 numaralı hangarda bakım bekliyor.",
        "title": "Zeplin notu",
        "format": "markdown",
        "tags": [TAG],
        "on_duplicate": "allow",
    }
    response = await post("/api/documents/text", body)
    check("text: 202", response.status_code == 202, response.text[:200])
    document = await settle(response.json()["id"])
    ok = document["status"] == "ready" and document["source_type"] == "text" and document["filename"] == "Zeplin notu.md"
    check("text: ready, source_type=text", ok, f"{document['filename']} {document['status']} {document.get('error')}")
    hit, where = await found("mor kanatlı zeplin hangi hangarda", document["id"], "4821")
    check("text: found by search", hit, where)
    response = await post("/api/documents/text", {"text": "   ", "tags": [TAG]})
    check("empty text is rejected", response.status_code in (400, 422), str(response.status_code))

    blocked = [
        "http://localhost",
        "http://localhost:8000/api/health",
        "http://127.0.0.1",
        "http://127.0.0.1:8000/api/documents",
        "http://169.254.169.254",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://172.16.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://2130706433/",  # decimal notation of 127.0.0.1
        "http://postgres:5432/",  # service name on the compose network (resolves to a private IP)
        "http://ollama:11434/api/tags",
        "ftp://example.com/",
        "file:///etc/passwd",
        "http://kullanici:parola@example.com/",
    ]
    for url in blocked:
        response = await post("/api/documents/url", {"url": url, "tags": [TAG]})
        check(f"blocked: {url}", response.status_code == 400, f"{response.status_code} {response.json().get('detail')}")

    response = await post("/api/documents/url", {"url": "https://example.com/", "tags": [TAG], "on_duplicate": "allow"})
    if response.status_code in (502, 504):
        skip("URL: public page", f"no network or the site is unreachable: {response.text[:150]}")
    elif check("URL: https://example.com 202", response.status_code == 202, response.text[:200]):
        document = await settle(response.json()["id"])
        ok = document["status"] == "ready" and document["source_type"] == "url" and document["file_type"] == "html"
        check("URL: ready, source_type=url", ok, f"{document['filename']} source={document.get('source_url')}")
        text = (await get(f"/api/documents/{document['id']}/text")).json().get("text", "")
        check("URL: main text extracted", "Example Domain" in text, text[:80].replace("\n", " "))
        hit, where = await found("Example Domain documentation examples", document["id"], "example")
        check("URL: found by search", hit, where)

    # Redirect from a public address to a private IP (the redirect is done by an external service).
    redirectors = [
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F", "169.254.169.254"),
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2F10.0.0.5%2F", "10.0.0.5"),
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2Flocalhost%3A8000%2Fapi%2Fhealth", "localhost"),
    ]
    for url, target in redirectors:
        response = await post("/api/documents/url", {"url": url, "tags": [TAG]})
        name = f"redirect to a private address blocked: {target}"
        if response.status_code in (502, 504):
            skip(name, f"redirect service unreachable: {response.text[:120]}")
        else:
            check(name, response.status_code == 400, f"{response.status_code} {response.json().get('detail')}")
    # A domain whose name looks innocent but resolves to a private IP (nip.io resolves every name to the IP inside it).
    response = await post("/api/documents/url", {"url": "http://127.0.0.1.nip.io:8000/api/health", "tags": [TAG]})
    if response.status_code in (502, 504):
        skip("domain resolving to a private IP", f"DNS unreachable: {response.text[:120]}")
    else:
        check("domain resolving to a private IP blocked", response.status_code == 400, f"{response.status_code}")


async def test_duplicates() -> None:
    section("3) Duplicate detection")
    payload = f"Kopya testi {time.time_ns()}: turkuaz kapılı arşiv odası 3. kattadır.".encode()
    first = (await upload("kopya-asil.txt", payload)).json()[0]
    await settle(first["id"])
    check("first upload is not a duplicate", first["duplicate"] is False and first["content_hash"], first.get("content_hash", "")[:16])

    response = await call("POST", "/api/documents", files=[("files", ("baska-ad.txt", payload, "text/plain"))])
    again = response.json()[0]
    ok = again["duplicate"] is True and again["id"] == first["id"] and again["duplicate_of"] == first["id"]
    check("same content (different name) caught, existing document returned", ok, f"returned={again['filename']} same id={again['id'] == first['id']}")

    forced = (await upload("kopya-zorla.txt", payload)).json()[0]  # on_duplicate=allow
    check("uploaded anyway with on_duplicate=allow", forced["duplicate"] is False and forced["id"] != first["id"])
    await settle(forced["id"])
    same = [d for d in (await get("/api/documents", tag=TAG)).json() if d["content_hash"] == first["content_hash"]]
    check("two documents with the same hash", len(same) == 2, f"{len(same)} documents")

    different = (await upload("kopya-farkli.txt", payload + b" ")).json()[0]
    check("content differing by one byte is not a duplicate", different["duplicate"] is False and different["id"] != first["id"])
    await settle(different["id"])

    response = await post("/api/documents/text", {"text": payload.decode(), "tags": [TAG]})
    check("the same pasted text is caught as a duplicate too", response.json().get("duplicate") is True)


async def test_chunking() -> dict:
    section("4) Chunking strategies and re-indexing")
    document = (await upload("izin-politikasi.md", strategy="recursive", chunk_size=1200, chunk_overlap=200)).json()[0]
    document = await settle(document["id"])
    document_id = document["id"]
    text = (await get(f"/api/documents/{document_id}/text")).json()["text"]
    before = await chunks_of(document_id)
    check("upload settings stored on the document", document["chunking"]["strategy"] == "recursive" and document["chunking"]["size"] == 1200,
          str(document["chunking"]))

    spans: dict[str, tuple] = {}
    previous_ids = {c["id"] for c in before}
    for strategy in ("recursive", "markdown", "sentence", "semantic"):
        document = await reindex(document_id, strategy=strategy, chunk_size=600, chunk_overlap=100)
        chunks = await chunks_of(document_id)
        ids = {c["id"] for c in chunks}
        spans[strategy] = tuple((c["char_start"], c["char_end"]) for c in chunks)
        exact = all(c["content"] == text[c["char_start"] : c["char_end"]] for c in chunks)
        ok = (
            document["status"] == "ready"
            and document["chunking"]["strategy"] == strategy
            and document["chunk_count"] == len(chunks)
            and not (ids & previous_ids)
            and [c["idx"] for c in chunks] == list(range(len(chunks)))
        )
        check(f"{strategy}: {len(chunks)} chunks, no old chunk left", ok,
              f"lengths={[c['char_count'] for c in chunks]} error={document.get('reindex_error')}")
        check(f"{strategy}: every chunk is the char_start:char_end range of the full text", exact)
        previous_ids = ids
    check("re-indexing changed the chunk count", len(before) != len(spans["recursive"]),
          f"{len(before)} (1200/200) → {len(spans['recursive'])} (600/100)")
    check("the four strategies produced different chunks", len(set(spans.values())) == 4,
          ", ".join(f"{k}={len(v)}" for k, v in spans.items()))

    document = await reindex(document_id, strategy="markdown", chunk_size=1200)
    chunks = await chunks_of(document_id)
    paths = [tuple(c["heading_path"]) for c in chunks]
    check("markdown: every chunk starts with a heading and carries a heading path",
          all(c["content"].startswith("#") for c in chunks) and all(p and p[0] == "Yıllık İzin Politikası" for p in paths),
          " | ".join(" > ".join(p) for p in paths))
    check("markdown: subheading path has two levels", ("Yıllık İzin Politikası", "Hastalık İzni") in paths)

    plain_ids = {c["id"] for c in chunks}
    document = await reindex(document_id, contextual=True)
    contextual = await chunks_of(document_id)
    ok = (
        document["chunking"]["contextual"] is True
        and document["chunking"]["strategy"] == "markdown"  # fields not given come from the current setting
        and [c["content"] for c in contextual] == [c["content"] for c in chunks]
        and not ({c["id"] for c in contextual} & plain_ids)
    )
    check("contextual chunk: stored text unchanged, embedding renewed, strategy kept", ok, str(document["chunking"]))
    hit, where = await found("Hastalık izninde sağlık raporu ne zaman zorunlu", document_id, "sağlık raporu")
    check("re-indexed document found by search", hit, where)

    response = await post(f"/api/documents/{document_id}/reindex", {"strategy": "yok"})
    check("invalid strategy 422", response.status_code == 422, str(response.status_code))
    response = await post(f"/api/documents/{document_id}/reindex", {"chunk_size": 400, "chunk_overlap": 300})
    check("overlap above half the size 400", response.status_code == 400, response.text[:120])
    response = await post("/api/documents/00000000-0000-0000-0000-00000000dead/reindex", {})
    check("missing document 404", response.status_code == 404)
    still = await chunks_of(document_id)
    check("chunks still in place after the rejected requests", [c["id"] for c in still] == [c["id"] for c in contextual])

    other = (await upload("server-maintenance.pdf")).json()[0]
    await settle(other["id"])
    body = {
        "document_ids": [document_id, other["id"], "00000000-0000-0000-0000-00000000dead"],
        "strategy": "sentence", "chunk_size": 500, "chunk_overlap": 0,
    }  # fmt: skip
    response = await post("/api/documents/reindex", body)
    outcome = {r["document_id"]: r["result"] for r in response.json()["results"]}
    check("bulk re-index: 2 queued, the missing one not_found",
          response.status_code == 202 and response.json()["queued"] == 2
          and outcome["00000000-0000-0000-0000-00000000dead"] == "not_found", str(sorted(outcome.values())))
    for target in (document_id, other["id"]):
        settled = await settle(target, restart=lambda t=target: post(f"/api/documents/{t}/reindex", body))
        check(f"bulk: {settled['filename']} ready with sentence/500",
              settled["status"] == "ready" and settled["chunking"]["strategy"] == "sentence" and settled["chunking"]["size"] == 500,
              f"{settled['chunk_count']} chunks")
    pdf_chunks = await chunks_of(other["id"])
    check("PDF: chunks carry a page number and do not cross the page boundary", {c["page"] for c in pdf_chunks} == {1, 2})
    response = await post("/api/documents/reindex", {"strategy": "sentence"})
    check("bulk operation without a document list is rejected (422)", response.status_code == 422)
    return {"markdown": document_id, "pdf": other["id"]}


async def test_progress() -> None:
    section("5) Progress, concurrency limit, retry")
    limit = (await get("/api/documents/options")).json()["limits"]["ingest_concurrency"]
    scanned = (FIXTURES / "sayim-tutanagi-taranmis.pdf").read_bytes()
    count = limit + 3
    ids = []
    for i in range(count):
        ids.append((await upload(f"tarama-{i + 1}.pdf", scanned)).json()[0]["id"])

    watch: dict[str, list] = {i: [] for i in ids}
    peak_active = peak_queued = 0
    start = time.monotonic()
    while time.monotonic() - start < 300:
        documents = {d["id"]: d for d in (await get("/api/documents", tag=TAG, status="processing")).json()}
        mine = [documents[i] for i in ids if i in documents]
        for d in mine:
            watch[d["id"]].append((d["stage"], d["progress"], d["stage_detail"]))
        peak_active = max(peak_active, sum(1 for d in mine if d["stage"] != "queued"))
        peak_queued = max(peak_queued, sum(1 for d in mine if d["stage"] == "queued"))
        if not mine:
            break
        await asyncio.sleep(0.05)
    # If the dev instance reloaded in the meantime, jobs are interrupted: the observation criteria are not binding then.
    stopped = (await get("/api/documents", tag=TAG, status="failed")).json()
    interrupted = any(d["id"] in ids and INTERRUPTED in (d["error"] or "") for d in stopped)
    if interrupted:
        print("    (the instance reloaded during the test; retrying the interrupted jobs)", flush=True)
    final = [await settle(i) for i in ids]

    check(f"{count} scanned PDFs are ready too (with OCR)", all(d["status"] == "ready" and d["used_ocr"] for d in final),
          str([(d["status"], d["page_count"], d.get("error")) for d in final]))
    check(f"at most {limit} documents processed at once", 0 < peak_active <= limit, f"peak {peak_active} active")
    check("documents over the limit waited in the queued stage", peak_queued >= 1 or interrupted, f"peak {peak_queued} waiting")
    seen = [entry for entries in watch.values() for entry in entries]
    stages = {stage for stage, _p, _d in seen}
    details = sorted({detail for stage, _p, detail in seen if stage == "ocr" and detail})
    check("stages are visible on the document record", {"queued", "ocr"} <= stages or interrupted, f"seen: {sorted(stages)}")
    check("OCR advances page by page", len(details) >= 2, f"{details}")
    monotonic = all(
        all(a[1] <= b[1] for a, b in zip(entries, entries[1:], strict=False)) for entries in watch.values()
    )
    check("percentage never goes backwards", monotonic or interrupted)
    hits = await search("Sayımda kaç adet palet etiketi eksik bulundu")
    ocr_hit = next((h for h in hits if str(h["document_id"]) in ids and "37" in h["content"]), None)
    check("text read with OCR found by search", ocr_hit is not None,
          f"{ocr_hit['filename']} page {ocr_hit['page']}" if ocr_hit else str([h["filename"] for h in hits]))
    for document_id in ids[1:]:
        await call("DELETE", f"/api/documents/{document_id}")

    broken = (await upload("bozuk.pptx", b"bu bir sunum dosyasi degil")).json()[0]
    failed = await settle(broken["id"])
    check("broken file failed, error text on the record", failed["status"] == "failed" and failed["error"] and failed["stage"] == "failed",
          str(failed.get("error"))[:100])
    response = await post(f"/api/documents/{broken['id']}/retry")
    check("retry 202 and the document is processing again", response.status_code == 202 and response.json()["status"] == "processing",
          f"{response.status_code}")
    again = await settle(broken["id"])
    check("retry ends in failed again (the file really is broken)", again["status"] == "failed")
    response = await post(f"/api/documents/{ids[0]}/retry")
    check("retry on a ready document 409", response.status_code == 409, response.text[:100])


async def test_reading(ids: dict) -> None:
    section("6) Read endpoints")
    document_id = ids["pdf"]
    page = (await get(f"/api/documents/{document_id}/chunks", limit=2, offset=1)).json()
    total = page["total"]
    check("chunks are paginated", len(page["items"]) == 2 and page["items"][0]["idx"] == 1 and total >= 3 and page["limit"] == 2,
          f"total={total}")
    check("chunk fields", {"id", "idx", "page", "content", "heading_path", "char_start", "char_end", "char_count",
                              "token_estimate"} <= set(page["items"][0]) and "embedding" not in page["items"][0])
    only_second = (await get(f"/api/documents/{document_id}/chunks", page=2)).json()
    check("page filter", only_second["total"] > 0 and all(c["page"] == 2 for c in only_second["items"]))
    matching = (await get(f"/api/documents/{document_id}/chunks", q="ERR-7Q42")).json()
    check("text filter", matching["total"] >= 1 and all("ERR-7Q42" in c["content"] for c in matching["items"]))

    middle = page["items"][0]
    single = (await get(f"/api/chunks/{middle['id']}", neighbors=1)).json()
    ok = (
        single["chunk"]["id"] == middle["id"]
        and [c["idx"] for c in single["previous"]] == [0]
        and [c["idx"] for c in single["next"]] == [2]
        and single["document"]["id"] == document_id
    )
    check("single chunk and its neighbours (previous/next)", ok)
    first = (await get(f"/api/documents/{document_id}/chunks", limit=1)).json()["items"][0]
    edge = (await get(f"/api/chunks/{first['id']}", neighbors=2)).json()
    check("first chunk: nothing before, two chunks after", edge["previous"] == [] and [c["idx"] for c in edge["next"]] == [1, 2])
    check("missing chunk 404", (await get("/api/chunks/999999999")).status_code == 404)

    text = (await get(f"/api/documents/{document_id}/text")).json()
    ok = (
        text["char_count"] == len(text["text"])
        and [p["page"] for p in text["pages"]] == [1, 2]
        and "ERR-7Q42" in text["text"][text["pages"][1]["char_start"] : text["pages"][1]["char_end"]]
    )
    check("extracted full text and page ranges", ok, f"{text['char_count']} characters, ~{text['token_estimate']} token")

    download = await get(f"/api/documents/{document_id}/file")
    original = (FIXTURES / "server-maintenance.pdf").read_bytes()
    check("original file downloads (byte for byte identical)", download.status_code == 200 and download.content == original,
          f"{download.headers.get('content-type')} {download.headers.get('content-disposition')}")

    renamed = await call("PATCH", f"/api/documents/{document_id}", json={"filename": "Sunucu Bakım El Kitabı.pdf"})
    check("document name changed", renamed.status_code == 200 and renamed.json()["filename"] == "Sunucu Bakım El Kitabı.pdf")
    hits = await search("ERR-7Q42 replication slot", document_ids=[document_id])
    check("search shows the new name", bool(hits) and hits[0]["filename"] == "Sunucu Bakım El Kitabı.pdf")
    response = await call("PATCH", f"/api/documents/{document_id}", json={"filename": "  /  "})
    check("empty name is rejected", response.status_code in (400, 422), str(response.status_code))

    stats = (await get(f"/api/documents/{document_id}/stats")).json()
    lengths = stats["chunk_length"]
    ok = (
        stats["chunk_count"] == total
        and sum(b["count"] for b in stats["histogram"]) == total
        and lengths["min"] <= lengths["median"] <= lengths["max"]
        and stats["char_count"] == text["char_count"]
        and stats["token_estimate"] == -(-text["char_count"] // 4)
    )
    check("statistics: length distribution, characters and tokens", ok,
          f"min/median/max={lengths['min']}/{lengths['median']}/{lengths['max']} characters={stats['char_count']} token≈{stats['token_estimate']}")
    check("missing document 404", (await get("/api/documents/00000000-0000-0000-0000-00000000dead/stats")).status_code == 404)


async def test_collections_and_tags(ids: dict) -> None:
    section("7) Collections")
    collections = (await get("/api/collections")).json()
    default = next(c for c in collections if c["is_default"])
    check("default collection exists and comes first", collections[0]["is_default"], f"{default['name']}: {default['document_count']} documents")

    a = (await post("/api/collections", {"name": f"{TAG} A", "description": "smoke"})).json()
    b = (await post("/api/collections", {"name": f"{TAG} B"})).json()
    check("collection created", a["document_count"] == 0 and a["is_default"] is False)
    response = await post("/api/collections", {"name": f"{TAG} a"})
    check("same name (differing only in case) 409", response.status_code == 409, response.text[:100])

    in_a = (await upload("vardiya-plani.csv", collection_id=a["id"])).json()[0]
    await settle(in_a["id"])
    check("upload into a collection", in_a["collection_id"] == a["id"] and in_a["collection_name"] == f"{TAG} A")
    response = await upload("vardiya-plani.csv", collection_id="00000000-0000-0000-0000-00000000dead")
    check("upload into a missing collection 404", response.status_code == 404)

    moved = (await post(f"/api/collections/{a['id']}/documents",
                        {"document_ids": [ids["markdown"], "00000000-0000-0000-0000-00000000dead"]})).json()
    check("moving documents (unknown id is in missing)", moved["moved"] == 1 and len(moved["missing"]) == 1, str(moved))
    listed = {c["id"]: c for c in (await get("/api/collections")).json()}
    expected_chunks = len(await chunks_of(in_a["id"])) + len(await chunks_of(ids["markdown"]))
    check("document and chunk counts in the list", listed[a["id"]]["document_count"] == 2 and listed[a["id"]]["chunk_count"] == expected_chunks,
          f"{listed[a['id']]['document_count']} documents, {listed[a['id']]['chunk_count']} chunks")
    filtered = (await get("/api/documents", collection_id=a["id"])).json()
    check("filter by collection", {d["id"] for d in filtered} == {in_a["id"], ids["markdown"]})
    hits = await search("vardiya amiri", document_ids=[d["id"] for d in filtered])
    check("search with the collection's document ids returns results only from those documents",
          bool(hits) and {str(h["document_id"]) for h in hits} <= {in_a["id"], ids["markdown"]})

    renamed = await call("PATCH", f"/api/collections/{a['id']}", json={"name": f"{TAG} Arşiv"})
    check("rename", renamed.status_code == 200 and renamed.json()["name"] == f"{TAG} Arşiv")
    response = await call("PATCH", f"/api/collections/{b['id']}", json={"name": f"{TAG} arşiv"})
    check("rename to an existing name 409", response.status_code == 409)

    response = await call("DELETE", f"/api/collections/{a['id']}")
    check("non-empty collection cannot be deleted without a choice (409)", response.status_code == 409, response.json().get("detail", "")[:90])
    response = await call("DELETE", f"/api/collections/{default['id']}", params={"documents": "move"})
    check("default collection cannot be deleted (409)", response.status_code == 409)
    response = await call("DELETE", f"/api/collections/{a['id']}", params={"documents": "move", "target_collection_id": b["id"]})
    result = response.json()
    check("documents=move: documents moved to the target collection", response.status_code == 200 and result["documents_moved"] == 2, str(result))
    in_b = (await get("/api/documents", collection_id=b["id"])).json()
    check("moved documents are still there", {d["id"] for d in in_b} == {in_a["id"], ids["markdown"]})
    await post(f"/api/collections/{default['id']}/documents", {"document_ids": [ids["markdown"]]})
    response = await call("DELETE", f"/api/collections/{b['id']}", params={"documents": "delete"})
    result = response.json()
    check("documents=delete: collection deleted with its documents", response.status_code == 200 and result["documents_deleted"] == 1, str(result))
    check("deleted document is gone, the one moved to default is still there",
          (await get(f"/api/documents/{in_a['id']}")).status_code == 404
          and (await get(f"/api/documents/{ids['markdown']}")).json()["collection_id"] == default["id"])
    check("deleted collection 404", (await get(f"/api/collections/{b['id']}")).status_code == 404)

    section("8) Tags, metadata, filtering, pagination, sorting")
    target = ids["markdown"]
    updated = await call("PATCH", f"/api/documents/{target}",
                         json={"tags": [TAG, "İK", "politika", "ik"], "metadata": {"yazar": "Ayşe Kara", "yıl": 2026, "taslak": False}})
    document = updated.json()
    check("tags and metadata updated (repeated tag dropped)",
          document["tags"] == [TAG, "İK", "politika"] and document["metadata"] == {"yazar": "Ayşe Kara", "yıl": 2026, "taslak": False},
          f"{document['tags']} {document['metadata']}")
    response = await call("PATCH", f"/api/documents/{target}", json={"metadata": {"iç": {"içe": 1}}})
    check("nested metadata is rejected (400)", response.status_code == 400)
    with_metadata = (await upload("stok-listesi.xlsx", tags=f"{TAG},envanter", metadata='{"departman": "Depo"}')).json()[0]
    await settle(with_metadata["id"])
    check("tags and metadata on upload", with_metadata["tags"] == [TAG, "envanter"] and with_metadata["metadata"] == {"departman": "Depo"})

    by_tag = (await get("/api/documents", tag="politika")).json()
    check("filter by tag", [d["id"] for d in by_tag] == [target])
    both = await call("GET", "/api/documents", params=[("tag", TAG), ("tag", "ik")])
    check("documents carrying both tags (case-insensitive)", [d["id"] for d in both.json()] == [target])
    mine = (await get("/api/documents", tag=TAG)).json()
    by_type = (await get("/api/documents", tag=TAG, type="xlsx")).json()
    check("filter by type", by_type and all(d["file_type"] == "xlsx" for d in by_type) and len(by_type) < len(mine),
          f"{len(by_type)}/{len(mine)}")
    two_types = await call("GET", "/api/documents", params=[("tag", TAG), ("type", "xlsx"), ("type", "pptx")])
    check("several types", {d["file_type"] for d in two_types.json()} == {"xlsx", "pptx"})
    failed = (await get("/api/documents", tag=TAG, status="failed")).json()
    ready = (await get("/api/documents", tag=TAG, status="ready")).json()
    check("filter by status", [d["filename"] for d in failed] == ["bozuk.pptx"] and all(d["status"] == "ready" for d in ready)
          and len(failed) + len(ready) == len(mine), f"failed={len(failed)} ready={len(ready)} total={len(mine)}")
    by_source = (await get("/api/documents", tag=TAG, source_type="text")).json()
    check("filter by source", by_source and all(d["source_type"] == "text" for d in by_source))
    by_name = (await get("/api/documents", tag=TAG, q="Bakım El")).json()
    check("search by name", [d["id"] for d in by_name] == [ids["pdf"]])

    page1 = (await get("/api/documents", tag=TAG, sort="filename", order="asc", limit=3, offset=0)).json()
    page2 = (await get("/api/documents", tag=TAG, sort="filename", order="asc", limit=3, offset=3)).json()
    names = [d["filename"] for d in page1["items"] + page2["items"]]
    ok = (
        page1["total"] == len(mine) and page1["limit"] == 3 and len(page1["items"]) == 3
        and names == sorted(names, key=str.lower) and len(set(d["id"] for d in page1["items"] + page2["items"])) == 6
    )  # fmt: skip
    check("pagination and sorting by name", ok, f"total={page1['total']} first 6: {names}")
    largest = (await get("/api/documents", tag=TAG, sort="size_bytes", order="desc", limit=2)).json()["items"]
    check("sorting by size, descending",
          [d["size_bytes"] for d in largest] == sorted((d["size_bytes"] for d in mine), reverse=True)[:2])
    check("invalid sort field 422", (await get("/api/documents", sort="rastgele")).status_code == 422)

    tags = {t["tag"]: t["count"] for t in (await get("/api/documents/tags")).json()}
    check("tag list with counts", tags.get(TAG) == len(mine) and tags.get("politika") == 1 and tags.get("envanter") == 1)

    everything = (await get("/api/documents")).json()
    created = [d["created_at"] for d in everything]
    ok = isinstance(everything, list) and all(WAVE0_FIELDS <= set(d) for d in everything) and created == sorted(created, reverse=True)
    check("default GET /api/documents: flat list, wave 0 fields, newest first", ok, f"{len(everything)} documents")


async def test_cleanup_and_eval() -> None:
    section("9) Cleanup and evaluation documents")
    documents, collections = await cleanup()
    print(f"  deleted test documents: {documents}, collections: {collections}")
    left = (await get("/api/documents", tag=TAG)).json()
    left_collections = [c for c in (await get("/api/collections")).json() if c["name"].startswith(TAG)]
    check("test documents and collections deleted", not left and not left_collections)

    everything = {d["filename"]: d for d in (await get("/api/documents")).json()}
    present = [name for name in EVAL_DOCS if name in everything]
    if not present:
        skip("evaluation documents", "the eval/docs documents are not loaded in this database")
        return
    evals = [everything[name] for name in EVAL_DOCS if name in everything]
    counts = [(await get(f"/api/documents/{d['id']}/chunks", limit=1)).json()["total"] for d in evals]
    ok = len(evals) == 10 and all(d["status"] == "ready" and d["chunk_count"] == 3 for d in evals) and counts == [3] * 10
    check("eval/docs: 10 documents ready, 3 chunks each (30 in total)", ok, f"{len(evals)} documents, chunks={sum(counts)}")
    wave0 = {"strategy": "recursive", "size": 1200, "overlap": 200, "contextual": False}
    untouched = all(
        d["reindex_error"] is None and (d["chunking"] is None or wave0.items() <= d["chunking"].items()) for d in evals
    )
    check("eval/docs documents were not re-indexed with other settings", untouched)


async def main() -> int:
    global client
    print(f"Target: {API}")
    async with httpx.AsyncClient(base_url=API, timeout=120) as session:
        client = session
        section("0) Health and pre-cleanup")
        health = (await get("/api/health")).json()
        check("health: embedding model ready", bool(health.get("embed_ready")), str(health.get("embed_model")))
        errors = {k: v for k, v in health.get("router_errors", {}).items() if k in ("documents", "chunks", "collections")}
        check("document routers loaded", not errors, str(errors))
        options = (await get("/api/documents/options")).json()
        check("options: 4 strategies and the new extensions",
              options["strategies"] == ["recursive", "markdown", "sentence", "semantic"]
              and {".html", ".pptx", ".xlsx", ".csv", ".epub", ".eml"} <= set(options["extensions"]))
        documents, collections = await cleanup()
        if documents or collections:
            print(f"  deleted {documents} documents, {collections} collections left over from a previous run")
        try:
            await test_new_types()
            await test_text_and_url()
            await test_duplicates()
            ids = await test_chunking()
            await test_progress()
            await test_reading(ids)
            await test_collections_and_tags(ids)
        finally:
            await test_cleanup_and_eval()

    failed = [r for r in results if r[1] == "FAIL"]
    skipped = [r for r in results if r[1] == "SKIP"]
    print(f"\n{len(results) - len(failed) - len(skipped)} passed, {len(failed)} failed, {len(skipped)} skipped")
    for name, _state, detail in failed:
        print(f"  FAIL: {name} — {detail}")
    print("SMOKE INGESTION: " + ("FAIL" if failed else "PASS"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
