"""End-to-end ingestion smoke test. Runs against a running API instance; uses HTTP only.

    docker exec -e API_URL=http://localhost:8000 ragllm-dev-ingestion python tests/smoke_ingestion.py
    docker compose run --rm --no-deps -T -e API_URL=http://backend:8000 -v ./tests:/tests backend python /tests/smoke_ingestion.py

The target address is read from the `API_URL` environment variable (default http://localhost:8012).
Every document it creates carries the `smoke-ingestion` tag and every collection the `smoke-ingestion` prefix;
the cleanup at the start and at the end deletes only those. It does not touch the evaluation documents.
Steps that need the internet (URL import) are marked ATLANDI (skipped) when there is no network; the test does not fail.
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
INTERRUPTED = "yarıda kaldı"

results: list[tuple[str, str, str]] = []
client: httpx.AsyncClient


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, "GEÇTİ" if ok else "KALDI", detail))
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, detail: str) -> None:
    results.append((name, "ATLANDI", detail))
    print(f"  [ATLANDI] {name} — {detail}", flush=True)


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
    raise AssertionError("ulaşılamaz")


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
            print(f"    (iş yarıda kalmış, yeniden başlatılıyor: {document['filename']})", flush=True)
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
            return True, f"{rank}. sırada"
    return False, "ilk 5'te yok: " + ", ".join(f"{h['filename']}" for h in hits)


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
    section("1) Yeni kaynak türleri: işlenip ready oluyor ve aramada bulunuyor")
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
        if not check(f"{name}: yükleme 202", response.status_code == 202, response.text[:200]):
            continue
        document = await settle(response.json()[0]["id"])
        detail = f"sayfa={document.get('page_count')} parça={document.get('chunk_count')} tür={document.get('file_type')}"
        ok = document["status"] == "ready" and document["page_count"] == pages and document["stage"] == "done"
        check(f"{name}: ready", ok, detail if ok else f"{detail} hata={document.get('error')}")
        hit, where = await found(query, document["id"], needle)
        check(f"{name}: aramada \"{needle}\" bulunuyor", hit, where)

    html = next(d for d in (await get("/api/documents", tag=TAG, type="html")).json())
    text = (await get(f"/api/documents/{html['id']}/text")).json()["text"]
    noise = [word for word in ("Ana Sayfa", "Telif hakkı", "çerez", "Benzer ürünler") if word in text]
    check("HTML: gezinme/altbilgi gürültüsü ayıklanmış", not noise and "1450 watt" in text, f"kalan gürültü: {noise}")

    response = await upload("desteklenmeyen.xyz")
    check("desteklenmeyen uzantı 400", response.status_code == 400, response.text[:120])


async def test_text_and_url() -> None:
    section("2) Yapıştırılan metin ve URL'den içe aktarma")
    body = {
        "text": "# Zeplin Hangarı\n\nMor kanatlı zeplin 4821 numaralı hangarda bakım bekliyor.",
        "title": "Zeplin notu",
        "format": "markdown",
        "tags": [TAG],
        "on_duplicate": "allow",
    }
    response = await post("/api/documents/text", body)
    check("metin: 202", response.status_code == 202, response.text[:200])
    document = await settle(response.json()["id"])
    ok = document["status"] == "ready" and document["source_type"] == "text" and document["filename"] == "Zeplin notu.md"
    check("metin: ready, source_type=text", ok, f"{document['filename']} {document['status']} {document.get('error')}")
    hit, where = await found("mor kanatlı zeplin hangi hangarda", document["id"], "4821")
    check("metin: aramada bulunuyor", hit, where)
    response = await post("/api/documents/text", {"text": "   ", "tags": [TAG]})
    check("boş metin reddediliyor", response.status_code in (400, 422), str(response.status_code))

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
        check(f"engellendi: {url}", response.status_code == 400, f"{response.status_code} {response.json().get('detail')}")

    response = await post("/api/documents/url", {"url": "https://example.com/", "tags": [TAG], "on_duplicate": "allow"})
    if response.status_code in (502, 504):
        skip("URL: herkese açık sayfa", f"ağ yok ya da site ulaşılamıyor: {response.text[:150]}")
    elif check("URL: https://example.com 202", response.status_code == 202, response.text[:200]):
        document = await settle(response.json()["id"])
        ok = document["status"] == "ready" and document["source_type"] == "url" and document["file_type"] == "html"
        check("URL: ready, source_type=url", ok, f"{document['filename']} kaynak={document.get('source_url')}")
        text = (await get(f"/api/documents/{document['id']}/text")).json().get("text", "")
        check("URL: ana metin çıkarılmış", "Example Domain" in text, text[:80].replace("\n", " "))
        hit, where = await found("Example Domain documentation examples", document["id"], "example")
        check("URL: aramada bulunuyor", hit, where)

    # Redirect from a public address to a private IP (the redirect is done by an external service).
    redirectors = [
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2F169.254.169.254%2Flatest%2Fmeta-data%2F", "169.254.169.254"),
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2F10.0.0.5%2F", "10.0.0.5"),
        ("https://postman-echo.com/redirect-to?url=http%3A%2F%2Flocalhost%3A8000%2Fapi%2Fhealth", "localhost"),
    ]
    for url, target in redirectors:
        response = await post("/api/documents/url", {"url": url, "tags": [TAG]})
        name = f"özel adrese yönlendirme engellendi: {target}"
        if response.status_code in (502, 504):
            skip(name, f"yönlendirme servisi ulaşılamıyor: {response.text[:120]}")
        else:
            check(name, response.status_code == 400, f"{response.status_code} {response.json().get('detail')}")
    # A domain whose name looks innocent but resolves to a private IP (nip.io resolves every name to the IP inside it).
    response = await post("/api/documents/url", {"url": "http://127.0.0.1.nip.io:8000/api/health", "tags": [TAG]})
    if response.status_code in (502, 504):
        skip("özel IP'ye çözülen alan adı", f"DNS ulaşılamıyor: {response.text[:120]}")
    else:
        check("özel IP'ye çözülen alan adı engellendi", response.status_code == 400, f"{response.status_code}")


async def test_duplicates() -> None:
    section("3) Kopya tespiti")
    payload = f"Kopya testi {time.time_ns()}: turkuaz kapılı arşiv odası 3. kattadır.".encode()
    first = (await upload("kopya-asil.txt", payload)).json()[0]
    await settle(first["id"])
    check("ilk yükleme kopya değil", first["duplicate"] is False and first["content_hash"], first.get("content_hash", "")[:16])

    response = await call("POST", "/api/documents", files=[("files", ("baska-ad.txt", payload, "text/plain"))])
    again = response.json()[0]
    ok = again["duplicate"] is True and again["id"] == first["id"] and again["duplicate_of"] == first["id"]
    check("aynı içerik (farklı adla) yakalandı, var olan belge döndü", ok, f"dönen={again['filename']} id eşit={again['id'] == first['id']}")

    forced = (await upload("kopya-zorla.txt", payload)).json()[0]  # on_duplicate=allow
    check("on_duplicate=allow ile yine yüklendi", forced["duplicate"] is False and forced["id"] != first["id"])
    await settle(forced["id"])
    same = [d for d in (await get("/api/documents", tag=TAG)).json() if d["content_hash"] == first["content_hash"]]
    check("aynı özetli iki belge var", len(same) == 2, f"{len(same)} belge")

    different = (await upload("kopya-farkli.txt", payload + b" ")).json()[0]
    check("bir bayt farklı içerik kopya sayılmadı", different["duplicate"] is False and different["id"] != first["id"])
    await settle(different["id"])

    response = await post("/api/documents/text", {"text": payload.decode(), "tags": [TAG]})
    check("yapıştırılan aynı metin de kopya olarak yakalandı", response.json().get("duplicate") is True)


async def test_chunking() -> dict:
    section("4) Parçalama stratejileri ve yeniden indeksleme")
    document = (await upload("izin-politikasi.md", strategy="recursive", chunk_size=1200, chunk_overlap=200)).json()[0]
    document = await settle(document["id"])
    document_id = document["id"]
    text = (await get(f"/api/documents/{document_id}/text")).json()["text"]
    before = await chunks_of(document_id)
    check("yükleme ayarları belgede saklı", document["chunking"]["strategy"] == "recursive" and document["chunking"]["size"] == 1200,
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
        check(f"{strategy}: {len(chunks)} parça, eski parça kalmadı", ok,
              f"uzunluklar={[c['char_count'] for c in chunks]} hata={document.get('reindex_error')}")
        check(f"{strategy}: her parça tam metnin char_start:char_end aralığı", exact)
        previous_ids = ids
    check("yeniden indeksleme parça sayısını değiştirdi", len(before) != len(spans["recursive"]),
          f"{len(before)} (1200/200) → {len(spans['recursive'])} (600/100)")
    check("dört strateji farklı parçalar üretti", len(set(spans.values())) == 4,
          ", ".join(f"{k}={len(v)}" for k, v in spans.items()))

    document = await reindex(document_id, strategy="markdown", chunk_size=1200)
    chunks = await chunks_of(document_id)
    paths = [tuple(c["heading_path"]) for c in chunks]
    check("markdown: her parça bir başlıkla başlıyor ve başlık yolu taşıyor",
          all(c["content"].startswith("#") for c in chunks) and all(p and p[0] == "Yıllık İzin Politikası" for p in paths),
          " | ".join(" > ".join(p) for p in paths))
    check("markdown: alt başlık yolu iki düzeyli", ("Yıllık İzin Politikası", "Hastalık İzni") in paths)

    plain_ids = {c["id"] for c in chunks}
    document = await reindex(document_id, contextual=True)
    contextual = await chunks_of(document_id)
    ok = (
        document["chunking"]["contextual"] is True
        and document["chunking"]["strategy"] == "markdown"  # fields not given come from the current setting
        and [c["content"] for c in contextual] == [c["content"] for c in chunks]
        and not ({c["id"] for c in contextual} & plain_ids)
    )
    check("bağlamsal parça: saklanan metin aynı, embedding yenilendi, strateji korundu", ok, str(document["chunking"]))
    hit, where = await found("Hastalık izninde sağlık raporu ne zaman zorunlu", document_id, "sağlık raporu")
    check("yeniden indekslenen belge aramada bulunuyor", hit, where)

    response = await post(f"/api/documents/{document_id}/reindex", {"strategy": "yok"})
    check("geçersiz strateji 422", response.status_code == 422, str(response.status_code))
    response = await post(f"/api/documents/{document_id}/reindex", {"chunk_size": 400, "chunk_overlap": 300})
    check("boyutun yarısını aşan örtüşme 400", response.status_code == 400, response.text[:120])
    response = await post("/api/documents/00000000-0000-0000-0000-00000000dead/reindex", {})
    check("olmayan belge 404", response.status_code == 404)
    still = await chunks_of(document_id)
    check("reddedilen isteklerden sonra parçalar yerinde", [c["id"] for c in still] == [c["id"] for c in contextual])

    other = (await upload("server-maintenance.pdf")).json()[0]
    await settle(other["id"])
    body = {
        "document_ids": [document_id, other["id"], "00000000-0000-0000-0000-00000000dead"],
        "strategy": "sentence", "chunk_size": 500, "chunk_overlap": 0,
    }  # fmt: skip
    response = await post("/api/documents/reindex", body)
    outcome = {r["document_id"]: r["result"] for r in response.json()["results"]}
    check("toplu yeniden indeksleme: 2 kuyrukta, olmayan not_found",
          response.status_code == 202 and response.json()["queued"] == 2
          and outcome["00000000-0000-0000-0000-00000000dead"] == "not_found", str(sorted(outcome.values())))
    for target in (document_id, other["id"]):
        settled = await settle(target, restart=lambda t=target: post(f"/api/documents/{t}/reindex", body))
        check(f"toplu: {settled['filename']} sentence/500 ile ready",
              settled["status"] == "ready" and settled["chunking"]["strategy"] == "sentence" and settled["chunking"]["size"] == 500,
              f"{settled['chunk_count']} parça")
    pdf_chunks = await chunks_of(other["id"])
    check("PDF: parçalar sayfa numarası taşıyor ve sayfa sınırını aşmıyor", {c["page"] for c in pdf_chunks} == {1, 2})
    response = await post("/api/documents/reindex", {"strategy": "sentence"})
    check("toplu işlem belge listesi olmadan reddediliyor (422)", response.status_code == 422)
    return {"markdown": document_id, "pdf": other["id"]}


async def test_progress() -> None:
    section("5) İlerleme, eşzamanlılık sınırı, yeniden dene")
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
        print("    (örnek test sırasında yeniden yüklendi; yarıda kalan işler yeniden deneniyor)", flush=True)
    final = [await settle(i) for i in ids]

    check(f"{count} taranmış PDF de ready (OCR ile)", all(d["status"] == "ready" and d["used_ocr"] for d in final),
          str([(d["status"], d["page_count"], d.get("error")) for d in final]))
    check(f"aynı anda en fazla {limit} belge işlendi", 0 < peak_active <= limit, f"en çok {peak_active} etkin")
    check("sınırı aşan belgeler queued aşamasında bekledi", peak_queued >= 1 or interrupted, f"en çok {peak_queued} bekleyen")
    seen = [entry for entries in watch.values() for entry in entries]
    stages = {stage for stage, _p, _d in seen}
    details = sorted({detail for stage, _p, detail in seen if stage == "ocr" and detail})
    check("aşamalar belge kaydında görünüyor", {"queued", "ocr"} <= stages or interrupted, f"görülen: {sorted(stages)}")
    check("OCR sayfa sayfa ilerliyor", len(details) >= 2, f"{details}")
    monotonic = all(
        all(a[1] <= b[1] for a, b in zip(entries, entries[1:], strict=False)) for entries in watch.values()
    )
    check("yüzde geri gitmiyor", monotonic or interrupted)
    hits = await search("Sayımda kaç adet palet etiketi eksik bulundu")
    ocr_hit = next((h for h in hits if str(h["document_id"]) in ids and "37" in h["content"]), None)
    check("OCR ile okunan metin aramada bulunuyor", ocr_hit is not None,
          f"{ocr_hit['filename']} sayfa {ocr_hit['page']}" if ocr_hit else str([h["filename"] for h in hits]))
    for document_id in ids[1:]:
        await call("DELETE", f"/api/documents/{document_id}")

    broken = (await upload("bozuk.pptx", b"bu bir sunum dosyasi degil")).json()[0]
    failed = await settle(broken["id"])
    check("bozuk dosya failed, hata metni kayıtta", failed["status"] == "failed" and failed["error"] and failed["stage"] == "failed",
          str(failed.get("error"))[:100])
    response = await post(f"/api/documents/{broken['id']}/retry")
    check("yeniden dene 202 ve belge yeniden processing", response.status_code == 202 and response.json()["status"] == "processing",
          f"{response.status_code}")
    again = await settle(broken["id"])
    check("yeniden deneme sonucu yine failed (dosya gerçekten bozuk)", again["status"] == "failed")
    response = await post(f"/api/documents/{ids[0]}/retry")
    check("ready belgede yeniden dene 409", response.status_code == 409, response.text[:100])


async def test_reading(ids: dict) -> None:
    section("6) Okuma uç noktaları")
    document_id = ids["pdf"]
    page = (await get(f"/api/documents/{document_id}/chunks", limit=2, offset=1)).json()
    total = page["total"]
    check("parçalar sayfalı", len(page["items"]) == 2 and page["items"][0]["idx"] == 1 and total >= 3 and page["limit"] == 2,
          f"toplam={total}")
    check("parça alanları", {"id", "idx", "page", "content", "heading_path", "char_start", "char_end", "char_count",
                              "token_estimate"} <= set(page["items"][0]) and "embedding" not in page["items"][0])
    only_second = (await get(f"/api/documents/{document_id}/chunks", page=2)).json()
    check("sayfa süzgeci", only_second["total"] > 0 and all(c["page"] == 2 for c in only_second["items"]))
    matching = (await get(f"/api/documents/{document_id}/chunks", q="ERR-7Q42")).json()
    check("metin süzgeci", matching["total"] >= 1 and all("ERR-7Q42" in c["content"] for c in matching["items"]))

    middle = page["items"][0]
    single = (await get(f"/api/chunks/{middle['id']}", neighbors=1)).json()
    ok = (
        single["chunk"]["id"] == middle["id"]
        and [c["idx"] for c in single["previous"]] == [0]
        and [c["idx"] for c in single["next"]] == [2]
        and single["document"]["id"] == document_id
    )
    check("tek parça ve komşuları (önceki/sonraki)", ok)
    first = (await get(f"/api/documents/{document_id}/chunks", limit=1)).json()["items"][0]
    edge = (await get(f"/api/chunks/{first['id']}", neighbors=2)).json()
    check("ilk parçanın öncesi boş, sonrası iki parça", edge["previous"] == [] and [c["idx"] for c in edge["next"]] == [1, 2])
    check("olmayan parça 404", (await get("/api/chunks/999999999")).status_code == 404)

    text = (await get(f"/api/documents/{document_id}/text")).json()
    ok = (
        text["char_count"] == len(text["text"])
        and [p["page"] for p in text["pages"]] == [1, 2]
        and "ERR-7Q42" in text["text"][text["pages"][1]["char_start"] : text["pages"][1]["char_end"]]
    )
    check("çıkarılmış tam metin ve sayfa aralıkları", ok, f"{text['char_count']} karakter, ~{text['token_estimate']} token")

    download = await get(f"/api/documents/{document_id}/file")
    original = (FIXTURES / "server-maintenance.pdf").read_bytes()
    check("özgün dosya indiriliyor (bayt bayt aynı)", download.status_code == 200 and download.content == original,
          f"{download.headers.get('content-type')} {download.headers.get('content-disposition')}")

    renamed = await call("PATCH", f"/api/documents/{document_id}", json={"filename": "Sunucu Bakım El Kitabı.pdf"})
    check("belge adı değişti", renamed.status_code == 200 and renamed.json()["filename"] == "Sunucu Bakım El Kitabı.pdf")
    hits = await search("ERR-7Q42 replication slot", document_ids=[document_id])
    check("aramada yeni ad görünüyor", bool(hits) and hits[0]["filename"] == "Sunucu Bakım El Kitabı.pdf")
    response = await call("PATCH", f"/api/documents/{document_id}", json={"filename": "  /  "})
    check("boş ad reddediliyor", response.status_code in (400, 422), str(response.status_code))

    stats = (await get(f"/api/documents/{document_id}/stats")).json()
    lengths = stats["chunk_length"]
    ok = (
        stats["chunk_count"] == total
        and sum(b["count"] for b in stats["histogram"]) == total
        and lengths["min"] <= lengths["median"] <= lengths["max"]
        and stats["char_count"] == text["char_count"]
        and stats["token_estimate"] == -(-text["char_count"] // 4)
    )
    check("istatistikler: uzunluk dağılımı, karakter ve token", ok,
          f"min/medyan/maks={lengths['min']}/{lengths['median']}/{lengths['max']} karakter={stats['char_count']} token≈{stats['token_estimate']}")
    check("olmayan belge 404", (await get("/api/documents/00000000-0000-0000-0000-00000000dead/stats")).status_code == 404)


async def test_collections_and_tags(ids: dict) -> None:
    section("7) Koleksiyonlar")
    collections = (await get("/api/collections")).json()
    default = next(c for c in collections if c["is_default"])
    check("varsayılan koleksiyon var ve ilk sırada", collections[0]["is_default"], f"{default['name']}: {default['document_count']} belge")

    a = (await post("/api/collections", {"name": f"{TAG} A", "description": "smoke"})).json()
    b = (await post("/api/collections", {"name": f"{TAG} B"})).json()
    check("koleksiyon oluşturuldu", a["document_count"] == 0 and a["is_default"] is False)
    response = await post("/api/collections", {"name": f"{TAG} a"})
    check("aynı ad (büyük/küçük harf farkıyla) 409", response.status_code == 409, response.text[:100])

    in_a = (await upload("vardiya-plani.csv", collection_id=a["id"])).json()[0]
    await settle(in_a["id"])
    check("koleksiyona yükleme", in_a["collection_id"] == a["id"] and in_a["collection_name"] == f"{TAG} A")
    response = await upload("vardiya-plani.csv", collection_id="00000000-0000-0000-0000-00000000dead")
    check("olmayan koleksiyona yükleme 404", response.status_code == 404)

    moved = (await post(f"/api/collections/{a['id']}/documents",
                        {"document_ids": [ids["markdown"], "00000000-0000-0000-0000-00000000dead"]})).json()
    check("belge taşıma (olmayan kimlik missing içinde)", moved["moved"] == 1 and len(moved["missing"]) == 1, str(moved))
    listed = {c["id"]: c for c in (await get("/api/collections")).json()}
    expected_chunks = len(await chunks_of(in_a["id"])) + len(await chunks_of(ids["markdown"]))
    check("listede belge ve parça sayıları", listed[a["id"]]["document_count"] == 2 and listed[a["id"]]["chunk_count"] == expected_chunks,
          f"{listed[a['id']]['document_count']} belge, {listed[a['id']]['chunk_count']} parça")
    filtered = (await get("/api/documents", collection_id=a["id"])).json()
    check("koleksiyona göre süzme", {d["id"] for d in filtered} == {in_a["id"], ids["markdown"]})
    hits = await search("vardiya amiri", document_ids=[d["id"] for d in filtered])
    check("koleksiyonun belge kimlikleriyle arama yalnızca o belgelerden sonuç veriyor",
          bool(hits) and {str(h["document_id"]) for h in hits} <= {in_a["id"], ids["markdown"]})

    renamed = await call("PATCH", f"/api/collections/{a['id']}", json={"name": f"{TAG} Arşiv"})
    check("yeniden adlandırma", renamed.status_code == 200 and renamed.json()["name"] == f"{TAG} Arşiv")
    response = await call("PATCH", f"/api/collections/{b['id']}", json={"name": f"{TAG} arşiv"})
    check("var olan ada yeniden adlandırma 409", response.status_code == 409)

    response = await call("DELETE", f"/api/collections/{a['id']}")
    check("dolu koleksiyon, seçim yapılmadan silinemiyor (409)", response.status_code == 409, response.json().get("detail", "")[:90])
    response = await call("DELETE", f"/api/collections/{default['id']}", params={"documents": "move"})
    check("varsayılan koleksiyon silinemiyor (409)", response.status_code == 409)
    response = await call("DELETE", f"/api/collections/{a['id']}", params={"documents": "move", "target_collection_id": b["id"]})
    result = response.json()
    check("documents=move: belgeler hedef koleksiyona taşındı", response.status_code == 200 and result["documents_moved"] == 2, str(result))
    in_b = (await get("/api/documents", collection_id=b["id"])).json()
    check("taşınan belgeler duruyor", {d["id"] for d in in_b} == {in_a["id"], ids["markdown"]})
    await post(f"/api/collections/{default['id']}/documents", {"document_ids": [ids["markdown"]]})
    response = await call("DELETE", f"/api/collections/{b['id']}", params={"documents": "delete"})
    result = response.json()
    check("documents=delete: koleksiyon belgeleriyle silindi", response.status_code == 200 and result["documents_deleted"] == 1, str(result))
    check("silinen belge yok, varsayılana alınan duruyor",
          (await get(f"/api/documents/{in_a['id']}")).status_code == 404
          and (await get(f"/api/documents/{ids['markdown']}")).json()["collection_id"] == default["id"])
    check("silinen koleksiyon 404", (await get(f"/api/collections/{b['id']}")).status_code == 404)

    section("8) Etiketler, üstveri, süzme, sayfalama, sıralama")
    target = ids["markdown"]
    updated = await call("PATCH", f"/api/documents/{target}",
                         json={"tags": [TAG, "İK", "politika", "ik"], "metadata": {"yazar": "Ayşe Kara", "yıl": 2026, "taslak": False}})
    document = updated.json()
    check("etiket ve üstveri güncellendi (tekrar eden etiket atıldı)",
          document["tags"] == [TAG, "İK", "politika"] and document["metadata"] == {"yazar": "Ayşe Kara", "yıl": 2026, "taslak": False},
          f"{document['tags']} {document['metadata']}")
    response = await call("PATCH", f"/api/documents/{target}", json={"metadata": {"iç": {"içe": 1}}})
    check("iç içe üstveri reddediliyor (400)", response.status_code == 400)
    with_metadata = (await upload("stok-listesi.xlsx", tags=f"{TAG},envanter", metadata='{"departman": "Depo"}')).json()[0]
    await settle(with_metadata["id"])
    check("yüklemede etiket ve üstveri", with_metadata["tags"] == [TAG, "envanter"] and with_metadata["metadata"] == {"departman": "Depo"})

    by_tag = (await get("/api/documents", tag="politika")).json()
    check("etikete göre süzme", [d["id"] for d in by_tag] == [target])
    both = await call("GET", "/api/documents", params=[("tag", TAG), ("tag", "ik")])
    check("iki etiketin ikisini de taşıyanlar (büyük/küçük harf ayırmadan)", [d["id"] for d in both.json()] == [target])
    mine = (await get("/api/documents", tag=TAG)).json()
    by_type = (await get("/api/documents", tag=TAG, type="xlsx")).json()
    check("türe göre süzme", by_type and all(d["file_type"] == "xlsx" for d in by_type) and len(by_type) < len(mine),
          f"{len(by_type)}/{len(mine)}")
    two_types = await call("GET", "/api/documents", params=[("tag", TAG), ("type", "xlsx"), ("type", "pptx")])
    check("birden çok tür", {d["file_type"] for d in two_types.json()} == {"xlsx", "pptx"})
    failed = (await get("/api/documents", tag=TAG, status="failed")).json()
    ready = (await get("/api/documents", tag=TAG, status="ready")).json()
    check("duruma göre süzme", [d["filename"] for d in failed] == ["bozuk.pptx"] and all(d["status"] == "ready" for d in ready)
          and len(failed) + len(ready) == len(mine), f"failed={len(failed)} ready={len(ready)} toplam={len(mine)}")
    by_source = (await get("/api/documents", tag=TAG, source_type="text")).json()
    check("kaynağa göre süzme", by_source and all(d["source_type"] == "text" for d in by_source))
    by_name = (await get("/api/documents", tag=TAG, q="Bakım El")).json()
    check("ada göre arama", [d["id"] for d in by_name] == [ids["pdf"]])

    page1 = (await get("/api/documents", tag=TAG, sort="filename", order="asc", limit=3, offset=0)).json()
    page2 = (await get("/api/documents", tag=TAG, sort="filename", order="asc", limit=3, offset=3)).json()
    names = [d["filename"] for d in page1["items"] + page2["items"]]
    ok = (
        page1["total"] == len(mine) and page1["limit"] == 3 and len(page1["items"]) == 3
        and names == sorted(names, key=str.lower) and len(set(d["id"] for d in page1["items"] + page2["items"])) == 6
    )  # fmt: skip
    check("sayfalama ve ada göre sıralama", ok, f"toplam={page1['total']} ilk 6: {names}")
    largest = (await get("/api/documents", tag=TAG, sort="size_bytes", order="desc", limit=2)).json()["items"]
    check("boyuta göre azalan sıralama",
          [d["size_bytes"] for d in largest] == sorted((d["size_bytes"] for d in mine), reverse=True)[:2])
    check("geçersiz sıralama alanı 422", (await get("/api/documents", sort="rastgele")).status_code == 422)

    tags = {t["tag"]: t["count"] for t in (await get("/api/documents/tags")).json()}
    check("etiket listesi sayılarıyla", tags.get(TAG) == len(mine) and tags.get("politika") == 1 and tags.get("envanter") == 1)

    everything = (await get("/api/documents")).json()
    created = [d["created_at"] for d in everything]
    ok = isinstance(everything, list) and all(WAVE0_FIELDS <= set(d) for d in everything) and created == sorted(created, reverse=True)
    check("varsayılan GET /api/documents: düz liste, dalga 0 alanları, yeniden eskiye", ok, f"{len(everything)} belge")


async def test_cleanup_and_eval() -> None:
    section("9) Temizlik ve değerlendirme belgeleri")
    documents, collections = await cleanup()
    print(f"  silinen test belgesi: {documents}, koleksiyon: {collections}")
    left = (await get("/api/documents", tag=TAG)).json()
    left_collections = [c for c in (await get("/api/collections")).json() if c["name"].startswith(TAG)]
    check("test belgeleri ve koleksiyonları silindi", not left and not left_collections)

    everything = {d["filename"]: d for d in (await get("/api/documents")).json()}
    present = [name for name in EVAL_DOCS if name in everything]
    if not present:
        skip("değerlendirme belgeleri", "bu veritabanında eval/docs belgeleri yüklü değil")
        return
    evals = [everything[name] for name in EVAL_DOCS if name in everything]
    counts = [(await get(f"/api/documents/{d['id']}/chunks", limit=1)).json()["total"] for d in evals]
    ok = len(evals) == 10 and all(d["status"] == "ready" and d["chunk_count"] == 3 for d in evals) and counts == [3] * 10
    check("eval/docs: 10 belge ready, her biri 3 parça (toplam 30)", ok, f"{len(evals)} belge, parçalar={sum(counts)}")
    wave0 = {"strategy": "recursive", "size": 1200, "overlap": 200, "contextual": False}
    untouched = all(
        d["reindex_error"] is None and (d["chunking"] is None or wave0.items() <= d["chunking"].items()) for d in evals
    )
    check("eval/docs belgeleri başka ayarla yeniden indekslenmemiş", untouched)


async def main() -> int:
    global client
    print(f"Hedef: {API}")
    async with httpx.AsyncClient(base_url=API, timeout=120) as session:
        client = session
        section("0) Sağlık ve ön temizlik")
        health = (await get("/api/health")).json()
        check("health: embedding modeli hazır", bool(health.get("embed_ready")), str(health.get("embed_model")))
        errors = {k: v for k, v in health.get("router_errors", {}).items() if k in ("documents", "chunks", "collections")}
        check("belge router'ları yüklü", not errors, str(errors))
        options = (await get("/api/documents/options")).json()
        check("options: 4 strateji ve yeni uzantılar",
              options["strategies"] == ["recursive", "markdown", "sentence", "semantic"]
              and {".html", ".pptx", ".xlsx", ".csv", ".epub", ".eml"} <= set(options["extensions"]))
        documents, collections = await cleanup()
        if documents or collections:
            print(f"  önceki çalıştırmadan kalan {documents} belge, {collections} koleksiyon silindi")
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

    failed = [r for r in results if r[1] == "KALDI"]
    skipped = [r for r in results if r[1] == "ATLANDI"]
    print(f"\n{len(results) - len(failed) - len(skipped)} geçti, {len(failed)} kaldı, {len(skipped)} atlandı")
    for name, _state, detail in failed:
        print(f"  KALDI: {name} — {detail}")
    print("SMOKE INGESTION: " + ("KALDI" if failed else "GEÇTİ"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
