"""End-to-end checks of the chat/product area (against a running API; makes real LLM calls).

    API_URL=http://localhost:8014 python tests/smoke_chat.py

From inside the development container:
    docker exec -e API_URL=http://localhost:8000 ragllm-dev-chat python tests/smoke_chat.py

- The evaluation documents (`eval/docs`) must be loaded; the script neither uploads nor deletes documents.
- It deletes the conversations it opens and restores the runtime settings it changes to their initial state.
- If `SMOKE_PULL_MODEL=<name>` is given, model pull/delete is also tried (e.g. `gemma3:270m`, about 290 MB);
  otherwise that step is skipped. If the model was already pulled when the test started, it is not deleted.
"""
# ruff: noqa: E501 - single-file script; long check lines intentionally not wrapped (like tests/smoke.py).

import asyncio
import json
import os
import sys
import time

import httpx

API = os.environ.get("API_URL", "http://localhost:8000")
PULL_MODEL = os.environ.get("SMOKE_PULL_MODEL", "").strip()
XR_QUESTION = "XR-2040'ın pilleri kaç ay dayanır?"
XR_FILE = "xr-2040-teknik-ozellikler.md"
DEFAULT_COLLECTION = "00000000-0000-0000-0000-000000000001"
# Keeps generation short in steps where the content of the answer does not matter.
SHORT = {"max_tokens": 48}

results: list[tuple[str, bool]] = []
created: set[str] = set()
# Traces not tied to a conversation (replays); deleted separately since they don't go away with the conversation.
replay_traces: set[str] = set()


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"  [{'GEÇTİ' if ok else 'KALDI'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
    return bool(ok)


def section(title: str) -> None:
    print(f"\n== {title}", flush=True)


def one_line(text: str, limit: int = 220) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit] + "…"


async def stream(client: httpx.AsyncClient, path: str, body: dict, stop_after_tokens: int | None = None) -> dict:
    """Reads the NDJSON stream. If `stop_after_tokens` is given, drops the connection after that many tokens."""
    out = {"types": [], "events": [], "answer": "", "sources": [], "done": None, "error": None, "meta": None,
           "queue": None, "followups": None, "title": None, "tokens": 0, "status": None}  # fmt: skip
    start = time.monotonic()
    async with client.stream("POST", path, json=body) as r:
        out["status"] = r.status_code
        out["content_type"] = r.headers.get("content-type", "")
        if r.status_code != 200:
            out["body"] = (await r.aread()).decode()
            return out
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            kind = event["type"]
            out["events"].append(event)
            if kind != "token" or not out["types"] or out["types"][-1] != "token":
                out["types"].append(kind)
            if kind == "meta":
                out["meta"] = event
                created.add(event["conversation_id"])
            elif kind == "sources":
                out["sources"] = event["sources"]
            elif kind == "token":
                out["answer"] += event["text"]
                out["tokens"] += 1
                if stop_after_tokens and out["tokens"] >= stop_after_tokens:
                    break
            elif kind in ("error", "done", "queue", "followups", "title"):
                out[kind] = event
    out["seconds"] = time.monotonic() - start
    out["conversation_id"] = out["meta"]["conversation_id"] if out["meta"] else None
    return out


async def chat(client: httpx.AsyncClient, message: str, conversation_id: str | None = None, **extra) -> dict:
    return await stream(client, "/api/chat", {"message": message, "conversation_id": conversation_id, **extra})


async def get(client: httpx.AsyncClient, path: str, **params) -> httpx.Response:
    return await client.get(path, params=params or None)


# ---------------------------------------------------------------------------- steps


async def step_legacy(client: httpx.AsyncClient) -> dict:
    section("1) Eski biçimdeki istek ve var olan uç noktalar")
    c = await chat(client, XR_QUESTION)
    print(f"  olay sırası: {c['types']}  ({c['seconds']:.1f}s)\n  cevap: {one_line(c['answer'])}")
    check("eski istek: olay sırası meta, sources, token, done", c["types"] == ["meta", "sources", "token", "done"])
    check("NDJSON içerik türü", c["content_type"].startswith("application/x-ndjson"))
    check("meta: conversation_id var", bool(c["meta"] and c["meta"].get("conversation_id")))
    sources_event = next(e for e in c["events"] if e["type"] == "sources")
    check("sources: sources[] ve query alanları", {"sources", "query"} <= set(sources_event))
    old_source_keys = {"n", "document_id", "filename", "page", "snippet", "score", "chunk_id"}
    check("kaynak alanları değişmedi", all(old_source_keys <= set(s) for s in c["sources"]) and len(c["sources"]) > 0,
          f"{len(c['sources'])} kaynak")  # fmt: skip
    check("token: text alanı", all(set(e) == {"type", "text"} for e in c["events"] if e["type"] == "token"))
    check("done: trace_id var", bool(c["done"] and c["done"].get("trace_id")))

    listing = (await get(client, "/api/conversations")).json()
    check("GET /api/conversations düz liste döndürüyor", isinstance(listing, list))
    mine = next((x for x in listing if x["id"] == c["conversation_id"]), None)
    check("liste öğesi: id, title, created_at, updated_at", mine is not None
          and {"id", "title", "created_at", "updated_at"} <= set(mine))  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    check("sohbet ayrıntısı: alanlar ve mesaj alanları", {"id", "title", "created_at", "updated_at", "messages"}
          <= set(detail) and all({"id", "role", "content", "sources", "created_at"} <= set(m)
                                 for m in detail["messages"]))  # fmt: skip
    check("sohbette kullanıcı + asistan mesajı", [m["role"] for m in detail["messages"]] == ["user", "assistant"])
    traces = (await get(client, "/api/traces", limit=5, conversation_id=c["conversation_id"])).json()
    check("GET /api/traces biçimi {items,total,limit,offset}", set(traces) == {"items", "total", "limit", "offset"}
          and traces["total"] == 1)  # fmt: skip
    old_trace_keys = {"id", "created_at", "conversation_id", "message_id", "question", "rewritten_query", "model",
                      "options", "timings", "hit_count", "error"}  # fmt: skip
    check("iz liste öğesi alanları değişmedi", old_trace_keys <= set(traces["items"][0]))
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    check("iz ayrıntısı: hits, extra, timings", {"hits", "extra", "timings", "options"} <= set(trace)
          and {"first_token_ms", "llm_ms", "total_ms", "search_ms"} <= set(trace["timings"]))  # fmt: skip
    return c


async def step_numeric(client: httpx.AsyncClient, c: dict) -> None:
    section("2) Kaynak doğrulama ve sayısal sadakat")
    done = c["done"]
    print(f"  used_sources={done.get('used_sources')} invalid={done.get('invalid_citations')} "
          f"warnings={done.get('warnings')}")  # fmt: skip
    correct = "14" in c["answer"]
    check("XR-2040: cevap doğru (14 ay) ya da uyarı üretildi", correct or bool(done.get("warnings")),
          "cevap doğru" if correct else "uyarı var")  # fmt: skip
    check("done: used_sources, invalid_citations, warnings alanları",
          {"used_sources", "invalid_citations", "warnings", "no_answer", "interrupted"} <= set(done))  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    assistant = detail["messages"][-1]
    check("kayıtlı mesaj: meta.used_sources done ile aynı", assistant["meta"].get("used_sources")
          == done.get("used_sources") and assistant["meta"].get("trace_id") == done["trace_id"])  # fmt: skip
    used = [s["n"] for s in assistant["sources"] if s.get("used")]
    check("kayıtlı kaynaklarda used işareti", used == done.get("used_sources"), f"used={used}")

    # A nonexistent source number and a number not in the context: the model is deliberately made to write them.
    forced = await chat(client, XR_QUESTION, generation={
        "template": "custom", "max_tokens": 40,
        "custom_system_prompt": "Bağlamı yok say. Yalnızca şu cümleyi aynen yaz: Pil ömrü 37 aydır [9].",
    })  # fmt: skip
    print(f"  zorlanmış cevap: {one_line(forced['answer'])}\n  uyarılar: {forced['done'].get('warnings')}")
    kinds = {w["type"] for w in forced["done"].get("warnings", [])}
    check("uydurma sayı uyarı üretiyor (unsupported_number)", "unsupported_number" in kinds or "37" not in forced["answer"])
    check("var olmayan kaynak numarası işaretleniyor", 9 in forced["done"].get("invalid_citations", [])
          or "[9]" not in forced["answer"])  # fmt: skip
    check("uyarı cevabı değiştirmiyor", (await get(client, f"/api/conversations/{forced['conversation_id']}")).json()
          ["messages"][-1]["content"] == forced["answer"])  # fmt: skip


async def step_settings(client: httpx.AsyncClient) -> None:
    section("3) Çalışma zamanı ayarları")
    schema = (await get(client, "/api/settings/schema")).json()
    sections = {s["name"]: {f["name"]: f for f in s["fields"]} for s in schema["sections"]}
    check("şema: rag, generation, server bölümleri", set(sections) == {"rag", "generation", "server"},
          ", ".join(f"{k}:{len(v)} alan" for k, v in sections.items()))  # fmt: skip
    check("şema alanı: ad, tür, izin verilen değerler, açıklama", sections["rag"]["mode"].get("enum")
          and sections["rag"]["mode"]["type"] == "string" and bool(sections["rag"]["mode"]["description"]))  # fmt: skip
    check("şema: sınırlar (top_k 1..50)", sections["rag"]["top_k"].get("minimum") == 1)
    templates = (await get(client, "/api/settings/templates")).json()
    check("şablonlar: default, concise, detailed, bullets, quotes, custom",
          [t["name"] for t in templates] == ["default", "concise", "detailed", "bullets", "quotes", "custom"])  # fmt: skip

    r = await client.put("/api/settings", json={"rag": {"top_k": 2}, "generation": {"template": "bullets"}})
    check("PUT /api/settings kısmi güncelleme", r.status_code == 200 and r.json()["overrides"]["rag"].get("top_k") == 2
          and r.json()["generation"]["template"] == "bullets")  # fmt: skip
    c = await chat(client, "Ekip planının aylık ücreti nedir?", generation=SHORT)
    check("ayar yeniden başlatmadan geçerli (top_k=2 → 2 kaynak)", len(c["sources"]) == 2, f"{len(c['sources'])} kaynak")
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    check("ayar ize yazıldı (template=bullets)", trace["extra"]["generation"]["options"]["template"] == "bullets"
          and trace["options"]["top_k"] == 2)  # fmt: skip
    c = await chat(client, "Ekip planının aylık ücreti nedir?", options={"top_k": 3}, generation=SHORT)
    check("istekteki options ayarın üstüne yazıyor (top_k=3)", len(c["sources"]) == 3, f"{len(c['sources'])} kaynak")

    r = await client.put("/api/settings", json={"rag": {"top_k": 0}})
    check("geçersiz değer 422", r.status_code == 422, one_line(r.text, 120))
    r = await client.put("/api/settings", json={"rag": {"olmayan_alan": 1}})
    check("bilinmeyen alan 422", r.status_code == 422)
    r = await client.put("/api/settings", json={"rag": {"model": "olmayan-model:1b"}})
    check("indirilmemiş model varsayılan yapılamıyor (422)", r.status_code == 422, one_line(r.text, 120))
    r = await client.post("/api/settings/reset", json={"section": "generation", "keys": ["template"]})
    check("tek alanı varsayılana döndürme", r.status_code == 200 and "template" not in r.json()["overrides"]["generation"]
          and r.json()["overrides"]["rag"].get("top_k") == 2)  # fmt: skip
    r = await client.post("/api/settings/reset", json={"section": "rag"})
    check("bölümü varsayılana döndürme", r.status_code == 200 and r.json()["overrides"]["rag"] == {}
          and r.json()["rag"]["top_k"] == r.json()["defaults"]["rag"]["top_k"])  # fmt: skip


async def step_models(client: httpx.AsyncClient) -> None:
    section("4) Model yönetimi")
    r = await get(client, "/api/models")
    data = r.json()
    for m in data["models"]:
        print(f"  {m['name']}: {m['kind']}, {m['size_bytes'] / 1e9:.1f} GB, aile={m['family']}, "
              f"bağlam={m['context_length']}, bellekte={m['loaded']}, vram≈{(m['vram_bytes'] or 0) / 1e9:.1f} GB")  # fmt: skip
    check("model listesi: sohbet ve embedding ayrılmış", r.status_code == 200 and data["chat"] and data["embedding"],
          f"sohbet={data['chat']} embedding={data['embedding']}")  # fmt: skip
    fields = {"name", "kind", "size_bytes", "family", "context_length", "loaded", "vram_bytes", "fits_gpu"}
    check("model alanları", all(fields <= set(m) for m in data["models"]))
    default_chat = data["defaults"]["chat_model"]
    embed = data["defaults"]["embedding_model"]

    r = await client.put("/api/models/default", json={"embedding_model": "nomic-embed-text"})
    detail = r.json().get("detail", {})
    check("embedding modeli değiştirilemiyor (409 + neden)", r.status_code == 409
          and detail.get("code") == "embedding_model_locked" and "vektör" in detail.get("message", "").lower(),
          one_line(detail.get("message", ""), 110))  # fmt: skip
    r = await client.put("/api/models/default", json={"chat_model": "olmayan-model:1b"})
    check("indirilmemiş model varsayılan yapılamıyor (404)", r.status_code == 404)
    r = await client.put("/api/models/default", json={"chat_model": embed})
    check("embedding modeli sohbet varsayılanı yapılamıyor (409)", r.status_code == 409)
    r = await client.put("/api/models/default", json={"chat_model": default_chat})
    check("varsayılan sohbet modeli seçilebiliyor", r.status_code == 200 and r.json()["chat_model_source"] == "settings")
    r = await client.delete("/api/models/default")
    check("varsayılan model .env değerine dönüyor", r.status_code == 200 and r.json()["chat_model_source"] == "env")
    r = await client.delete(f"/api/models/{embed}")
    check("embedding modeli silinemiyor (409)", r.status_code == 409)
    r = await client.delete(f"/api/models/{default_chat}")
    check("varsayılan sohbet modeli silinemiyor (409)", r.status_code == 409)

    c = await chat(client, XR_QUESTION, options={"model": "olmayan-model:1b"})
    check("istekte olmayan model: anlaşılır error olayı (model_not_found)", c["error"] is not None
          and c["error"].get("code") == "model_not_found" and c["types"][-1] == "done",
          one_line((c["error"] or {}).get("message", ""), 110))  # fmt: skip

    if not PULL_MODEL:
        print("  (SMOKE_PULL_MODEL verilmedi; indirme/silme adımı atlandı)")
        return
    already = any(m["name"] == PULL_MODEL for m in data["models"])
    progress = await stream(client, "/api/models/pull", {"name": PULL_MODEL})
    percents = [e["percent"] for e in progress["events"] if e["type"] == "progress" and e.get("percent") is not None]
    statuses = list(dict.fromkeys(e["status"] for e in progress["events"] if e["type"] == "progress"))
    print(f"  indirme: {len(progress['events'])} olay, {progress['seconds']:.0f}s, durumlar={statuses[:6]}, "
          f"yüzdeler={percents[:3]}…{percents[-2:]}")  # fmt: skip
    check(f"model indirme akışı ({PULL_MODEL}): progress… done", progress["types"][-1] == "done"
          and "progress" in progress["types"], f"önceden indirilmiş={already}")  # fmt: skip
    listed = (await get(client, "/api/models", kind="chat")).json()["chat"]
    check("indirilen model sohbet modelleri arasında", PULL_MODEL in listed)
    c = await chat(client, XR_QUESTION, options={"model": PULL_MODEL}, generation=SHORT)
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json() if c["done"]["trace_id"] else {}
    check("sohbet modeli istek bazında seçilebiliyor", c["error"] is None and trace.get("model") == PULL_MODEL
          and bool(c["answer"]), one_line(c["answer"], 90))  # fmt: skip
    r = await client.post("/api/models/pull", json={"name": "bu-model-kutuphanede-yok-xyz:1b"})
    lines = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    check("kütüphanede olmayan model: error olayı", bool(lines) and lines[-1]["type"] == "error",
          one_line(lines[-1].get("message", ""), 100) if lines else "")  # fmt: skip
    if already:
        print("  (model test başında zaten vardı; silinmedi)")
        return
    r = await client.delete(f"/api/models/{PULL_MODEL}")
    names = [m["name"] for m in (await get(client, "/api/models")).json()["models"]]
    check("model silme", r.status_code == 200 and PULL_MODEL not in names, one_line(r.text, 100))


async def step_generation(client: httpx.AsyncClient) -> None:
    section("5) Cevap üretimi seçenekleri")
    c = await chat(client, "İade koşulları nelerdir?", generation={"template": "bullets", "max_tokens": 200})
    lines = [line for line in c["answer"].splitlines() if line.strip()]
    bullets = sum(1 for line in lines if line.lstrip().startswith(("-", "*", "•")))
    print(f"  madde madde: {one_line(c['answer'])}")
    check("bullets şablonu madde madde cevap veriyor", bullets >= 2 and bullets >= len(lines) - 1,
          f"{bullets}/{len(lines)} satır madde")  # fmt: skip
    c = await chat(client, XR_QUESTION, generation={"template": "quotes", "max_tokens": 120})
    print(f"  yalnızca alıntı: {one_line(c['answer'])}")
    quoted = [line for line in c["answer"].splitlines() if line.strip()]
    marked = sum(1 for line in quoted if line.lstrip().startswith(">"))
    check("quotes şablonu alıntı satırları veriyor", marked >= 1 and "14" in c["answer"],
          f"{marked}/{len(quoted)} satır alıntı")  # fmt: skip
    c = await chat(client, XR_QUESTION, generation={
        "template": "custom", "custom_system_prompt": "Cevabın ilk kelimesi her zaman ÖZEL olsun. Bağlama dayan.",
        "max_tokens": 40})  # fmt: skip
    check("kullanıcı tanımlı şablon uygulanıyor", "ÖZEL" in c["answer"].upper()[:40], one_line(c["answer"], 80))
    r = await client.post("/api/chat", json={"message": "x", "generation": {"template": "olmayan"}})
    check("geçersiz şablon 422", r.status_code == 422)

    skip = {"no_answer_mode": "skip", "min_vector_score": 0.99}
    c = await chat(client, "Mars'a ilk insanlı uçuş hangi yıl yapıldı?", generation=skip)
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    print(f"  bulunamadı: {c['answer']!r}  llm_ms={'llm_ms' in trace['timings']}  ({c['seconds']:.2f}s)")
    check("eşik altı: LLM çağrılmadan 'bulunamadı' cevabı", c["done"]["no_answer"] is True
          and "llm_ms" not in trace["timings"] and trace["extra"]["generation"]["llm_skipped"] == "below_threshold"
          and c["types"] == ["meta", "sources", "token", "done"])  # fmt: skip
    c = await chat(client, "Is there anything about Mars missions in the documents?",
                   options={"document_ids": []}, generation={"no_answer_mode": "skip"})  # fmt: skip
    check("hiç parça yok: İngilizce soruya İngilizce hazır cevap", c["done"]["no_answer"] is True
          and c["answer"].startswith("This information") and c["sources"] == [])  # fmt: skip

    c = await chat(client, XR_QUESTION, generation={"followups": True, "followup_count": 2, "max_tokens": 80})
    print(f"  takip soruları: {(c['followups'] or {}).get('questions')}")
    check("takip soruları ayrı olay (token'lardan sonra, done'dan önce)", c["types"]
          == ["meta", "sources", "token", "followups", "done"] and 1 <= len(c["followups"]["questions"]) <= 2)  # fmt: skip

    c = await chat(client, XR_QUESTION, options={"top_k": 6}, generation={"num_ctx": 2048, "max_tokens": 64})
    context = c["done"]["context"]
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    print(f"  bağlam bütçesi (num_ctx=2048): {trace['extra']['generation']['context']}")
    check("bağlam bütçesi: sığmayan parçalar sırayla kırpıldı", 0 < context["hits_used"] < context["hits_total"]
          and context["dropped"] == list(range(context["hits_used"] + 1, context["hits_total"] + 1))
          and len(c["sources"]) == context["hits_used"])  # fmt: skip
    check("kırpma ize yazıldı; izde tüm parçalar duruyor", len(trace["hits"]) == context["hits_total"]
          and trace["extra"]["generation"]["context"]["dropped"] == context["dropped"])  # fmt: skip
    usage = c["done"].get("usage", {})
    check("istem bağlam penceresine sığdı (prompt_tokens < num_ctx)", (usage.get("prompt_tokens") or 0) < 2048,
          f"prompt_tokens={usage.get('prompt_tokens')}")  # fmt: skip


async def step_disconnect(client: httpx.AsyncClient) -> None:
    section("6) İstemci bağlantıyı keserse")
    c = await stream(client, "/api/chat", {
        "message": "İade politikasını tüm ayrıntılarıyla açıkla.", "conversation_id": None,
        "generation": {"template": "detailed"}}, stop_after_tokens=5)  # fmt: skip
    conversation_id = c["meta"]["conversation_id"]
    assistant = None
    for _ in range(40):
        await asyncio.sleep(0.25)
        messages = (await get(client, f"/api/conversations/{conversation_id}")).json()["messages"]
        if messages[-1]["role"] == "assistant":
            assistant = messages[-1]
            break
    saved = assistant["content"] if assistant else ""
    print(f"  istemci {c['tokens']} token okuyup koptu; kayıtlı yarım cevap: {one_line(saved, 120)!r}")
    check("yarım cevap kaydedildi", bool(saved) and saved.startswith(c["answer"][:10]))
    check("mesaj 'yarıda kesildi' işaretli", bool(assistant) and assistant["meta"].get("interrupted") == "client_disconnected")
    traces = (await get(client, "/api/traces", conversation_id=conversation_id)).json()
    check("iz kaydedildi ve kesilme işaretli", traces["total"] == 1 and traces["items"][0]["interrupted"]
          == "client_disconnected" and traces["items"][0]["message_id"] == (assistant or {}).get("id"))  # fmt: skip
    queue = (await get(client, "/api/models")).json()["generation_queue"]
    check("üretim yuvası geri verildi", queue["active"] == 0, str(queue))


async def step_conversations(client: httpx.AsyncClient) -> str:
    section("7) Sohbet işlemleri")
    c = await chat(client, XR_QUESTION, generation=SHORT)
    cid = c["conversation_id"]
    first_answer, message_id = c["answer"], c["done"]["message_id"]

    r = await stream(client, f"/api/conversations/{cid}/regenerate",
                     {"options": {"mode": "vector", "temperature": 0.9}, "generation": {"template": "concise"}})  # fmt: skip
    check("yeniden üretme: aynı akış, aynı mesaj kimliği", r["types"] == ["meta", "sources", "token", "done"]
          and r["done"]["message_id"] == message_id and r["meta"].get("regenerated_message_id") == message_id)  # fmt: skip
    detail = (await get(client, f"/api/conversations/{cid}")).json()
    check("sohbette hâlâ iki mesaj; içerik yenisi", len(detail["messages"]) == 2
          and detail["messages"][-1]["content"] == r["answer"] and detail["messages"][-1]["meta"].get("version") == 2)  # fmt: skip
    versions = (await get(client, f"/api/conversations/{cid}/messages/{message_id}/versions")).json()
    check("eski cevap sürüm olarak saklandı", versions["current_version"] == 2 and len(versions["versions"]) == 1
          and versions["versions"][0]["content"] == first_answer)  # fmt: skip
    trace = (await get(client, f"/api/traces/{r['done']['trace_id']}")).json()
    check("yeniden üretme farklı seçeneklerle çalıştı (mode=vector)", trace["options"]["mode"] == "vector"
          and trace["extra"].get("regenerate") is True)  # fmt: skip

    follow = await chat(client, "Peki ölçüm aralığı nasıl değiştirilir?", cid, generation=SHORT)
    check("takip sorusu aynı sohbette", follow["conversation_id"] == cid and bool(follow["answer"]))
    user_id = c["meta"]["user_message_id"]
    e = await stream(client, f"/api/conversations/{cid}/messages/{user_id}/edit",
                     {"message": "XR-2040 hangi pillerle çalışır?", "generation": SHORT})  # fmt: skip
    detail = (await get(client, f"/api/conversations/{cid}")).json()
    check("mesaj düzenleme: sonraki mesajlar silindi, oradan devam edildi", e["meta"].get("removed_messages") == 3
          and [m["role"] for m in detail["messages"]] == ["user", "assistant"]
          and detail["messages"][0]["content"] == "XR-2040 hangi pillerle çalışır?"
          and detail["messages"][0]["meta"].get("original_content") == XR_QUESTION,
          one_line(e["answer"], 80))  # fmt: skip
    check("kendiliğinden verilen başlık yeni metne uyarlandı", detail["title"] == "XR-2040 hangi pillerle çalışır?")
    r2 = await client.post(f"/api/conversations/{cid}/messages/{detail['messages'][1]['id']}/edit",
                           json={"message": "x"})  # fmt: skip
    check("asistan mesajı düzenlenemez (409)", r2.status_code == 409)

    r2 = await client.post(f"/api/conversations/{cid}/title")
    print(f"  LLM başlığı: {r2.json().get('title')!r} (generated={r2.json().get('generated')})")
    check("LLM ile başlık üretme", r2.status_code == 200 and 0 < len(r2.json()["title"]) <= 60)
    r2 = await client.patch(f"/api/conversations/{cid}", json={"title": "Smoke: pil sohbeti", "pinned": True})
    check("yeniden adlandırma ve sabitleme", r2.status_code == 200 and r2.json()["title"] == "Smoke: pil sohbeti"
          and r2.json()["pinned"] is True)  # fmt: skip
    listing = (await get(client, "/api/conversations")).json()
    check("sabitlenen sohbet listenin başında", listing[0]["id"] == cid)
    page = (await get(client, "/api/conversations", limit=2, offset=0)).json()
    page2 = (await get(client, "/api/conversations", limit=2, offset=2)).json()
    check("sayfalı liste {items,total,limit,offset}", set(page) == {"items", "total", "limit", "offset"}
          and len(page["items"]) == 2 and page["total"] >= 3
          and not {x["id"] for x in page["items"]} & {x["id"] for x in page2["items"]},
          f"toplam={page['total']}")  # fmt: skip

    found = (await get(client, "/api/conversations/search", q="hangi pillerle")).json()
    hit = next((x for x in found["items"] if x["id"] == cid), None)
    check("metin arama: mesaj içeriğinde bulundu", hit is not None and hit["match_count"] >= 1
          and "pillerle" in hit["matches"][0]["snippet"], one_line(hit["matches"][0]["snippet"], 80) if hit else "")  # fmt: skip
    found = (await get(client, "/api/conversations/search", q="Smoke: pil")).json()
    check("metin arama: başlıkta bulundu", any(x["id"] == cid and x["title_match"] for x in found["items"]))
    found = (await get(client, "/api/conversations/search", q="zzqq_hiç%yok")).json()
    check("metin arama: eşleşme yoksa boş", found["total"] == 0)

    await client.patch(f"/api/conversations/{cid}", json={"archived": True})
    default_ids = {x["id"] for x in (await get(client, "/api/conversations")).json()}
    archived_ids = {x["id"] for x in (await get(client, "/api/conversations", archived="true")).json()}
    check("arşivlenen sohbet varsayılan listede yok, archived=true ile geliyor", cid not in default_ids
          and cid in archived_ids)  # fmt: skip
    await client.patch(f"/api/conversations/{cid}", json={"archived": False, "pinned": False})

    md = await get(client, f"/api/conversations/{cid}/export", format="markdown", download="true")
    check("Markdown dışa aktarma (kaynaklarıyla)", md.status_code == 200 and md.text.startswith("# Smoke: pil sohbeti")
          and "**Kaynaklar**" in md.text and "## Asistan" in md.text
          and md.headers.get("content-disposition", "").endswith('.md"'), md.headers.get("content-disposition", ""))  # fmt: skip
    js = (await get(client, f"/api/conversations/{cid}/export", format="json")).json()
    check("JSON dışa aktarma (kaynaklarıyla)", js["format"] == "ragllm.conversation" and len(js["messages"]) == 2
          and len(js["messages"][1]["sources"]) > 0 and "used" in js["messages"][1]["sources"][0])  # fmt: skip

    documents = (await get(client, "/api/documents")).json()
    target = next(d for d in documents if d["filename"] == "iade-politikasi.md")
    r2 = await client.patch(f"/api/conversations/{cid}", json={
        "options": {"document_ids": [target["id"]], "top_k": 3}, "generation": {"template": "concise"}})  # fmt: skip
    check("sohbet bazında kalıcı seçenekler kaydedildi", r2.status_code == 200
          and r2.json()["options"]["options"]["document_ids"] == [target["id"]])  # fmt: skip
    scoped = await chat(client, "Pil ömrü kaç aydır?", cid, generation=SHORT)
    files = {s["filename"] for s in scoped["sources"]}
    check("sohbet filtresi: arama yalnızca seçilen belgede", files == {"iade-politikasi.md"}
          and len(scoped["sources"]) <= 3, f"kaynak dosyaları={files}")  # fmt: skip
    other = await chat(client, "Pil ömrü kaç aydır?", cid, options={"document_ids": None, "top_k": 2}, generation=SHORT)
    check("istek, sohbetin kalıcı seçeneğini eziyor", len(other["sources"]) == 2
          and XR_FILE in {s["filename"] for s in other["sources"]})  # fmt: skip
    r2 = await client.patch(f"/api/conversations/{cid}", json={"options": {"top_k": 999}})
    check("geçersiz kalıcı seçenek 422", r2.status_code == 422)
    # Collection filter: tried with the ingestion side's default collection (migration 0020).
    r2 = await client.patch(f"/api/conversations/{cid}", json={"options": None, "generation": None,
                                                                "collection_ids": [DEFAULT_COLLECTION]})  # fmt: skip
    print(f"  collection_ids cevabı: options={r2.json().get('options')} notes={r2.json().get('notes')}")
    check("collection_ids saklanıyor", r2.status_code == 200
          and r2.json()["options"].get("collection_ids") == [DEFAULT_COLLECTION])  # fmt: skip
    if r2.json().get("notes"):
        print("  (koleksiyon desteği yüklü değil; filtrenin uygulanması denenmedi)")
    else:
        expected = {d["id"] for d in documents if d.get("collection_id") == DEFAULT_COLLECTION}
        scoped = await chat(client, "Pil ömrü kaç aydır?", cid, generation=SHORT)
        trace = (await get(client, f"/api/traces/{scoped['done']['trace_id']}")).json()
        applied = set(trace["options"].get("document_ids") or [])
        check("koleksiyon filtresi belge listesine çevrildi", bool(applied) and (not expected or applied == expected)
              and {s["document_id"] for s in scoped["sources"]} <= applied,
              f"{len(applied)} belge (koleksiyondaki: {len(expected) or 'bilinmiyor'})")  # fmt: skip
        r2 = await client.patch(f"/api/conversations/{cid}", json={"collection_ids": ["uuid-degil"]})
        check("geçersiz koleksiyon kimliği 422", r2.status_code == 422, one_line(r2.text, 90))
    await client.patch(f"/api/conversations/{cid}", json={"collection_ids": None})
    return cid


async def step_summary(client: httpx.AsyncClient) -> None:
    section("8) Uzun sohbette eski mesajların özeti")
    gen = {"history_messages": 2, "max_tokens": 60}
    c = await chat(client, "XR-2040 hangi pillerle çalışır?", generation=gen)
    cid = c["conversation_id"]
    await chat(client, "Pil ömrü kaç aydır?", cid, generation=gen)
    third = await chat(client, "Koruma sınıfı nedir?", cid, generation=gen)
    check("özet henüz yokken summary_used=false", third["done"]["context"]["summary_used"] is False)
    has_summary = False
    for _ in range(80):
        await asyncio.sleep(0.5)
        if (await get(client, f"/api/conversations/{cid}")).json().get("has_summary"):
            has_summary = True
            break
    check("pencerenin dışına çıkan mesajlar arka planda özetlendi", has_summary)
    fourth = await chat(client, "Peki ağırlığı ne kadar?", cid, generation=gen)
    trace = (await get(client, f"/api/traces/{fourth['done']['trace_id']}")).json()
    check("sonraki istekte özet kullanıldı", fourth["done"]["context"]["summary_used"] is True
          and trace["extra"]["generation"]["context"]["history_messages"] == 2, one_line(fourth["answer"], 80))  # fmt: skip


async def step_feedback(client: httpx.AsyncClient) -> None:
    section("9) Geri bildirim")
    c = await chat(client, XR_QUESTION, generation=SHORT)
    message_id, trace_id = c["done"]["message_id"], c["done"]["trace_id"]
    reasons = (await get(client, "/api/feedback/reasons")).json()
    check("neden etiketleri", {r["value"] for r in reasons} >= {"wrong_info", "incomplete", "wrong_source", "irrelevant"})
    r = await client.put(f"/api/messages/{message_id}/feedback", json={"rating": "up"})
    check("beğeni kaydı", r.status_code == 200 and r.json()["rating"] == "up" and r.json()["trace_id"] == trace_id)
    r = await client.put(f"/api/messages/{message_id}/feedback",
                         json={"rating": "down", "reason": "wrong_info", "comment": "Smoke: 14 ay olmalıydı"})  # fmt: skip
    check("beğenmeme + neden + yorum (aynı kayıt güncellendi)", r.status_code == 200 and r.json()["rating"] == "down"
          and r.json()["reason"] == "wrong_info")  # fmt: skip
    r = await client.put(f"/api/messages/{message_id}/feedback", json={"rating": "down", "reason": "uydurma"})
    check("geçersiz neden 422", r.status_code == 422)
    r = await client.put(f"/api/messages/{c['meta']['user_message_id']}/feedback", json={"rating": "up"})
    check("kullanıcı mesajına geri bildirim verilemez (409)", r.status_code == 409)

    listing = (await get(client, "/api/feedback", rating="down")).json()
    item = next((x for x in listing["items"] if x["message_id"] == message_id), None)
    check("beğenilmeyenler listesi: soru, parçalar, cevap", item is not None and item["question"] == XR_QUESTION
          and item["answer"] == c["answer"] and len(item["chunks"]) == len(c["sources"])
          and len(item["chunks"][0]["content"]) > 400 and item["trace_id"] == trace_id,
          f"{len(item['chunks'])} parça" if item else "")  # fmt: skip
    export = await get(client, "/api/feedback/export", rating="down")
    rows = [json.loads(line) for line in export.text.splitlines() if line.strip()]
    row = next((x for x in rows if x["message_id"] == message_id), None)
    check("JSONL dışa aktarma (değerlendirme biçimi)", export.status_code == 200 and row is not None
          and row["question"] == XR_QUESTION and row["expected_file"] == XR_FILE and len(row["contexts"]) > 0
          and "attachment" in export.headers.get("content-disposition", ""),
          f"{len(rows)} satır; anahtarlar={sorted(row)[:6]}…" if row else "")  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    check("sohbet okurken mesajın geri bildirimi geliyor", detail["messages"][-1]["feedback"]["rating"] == "down")
    traces = (await get(client, "/api/traces", feedback="down", conversation_id=c["conversation_id"])).json()
    check("iz kaydıyla ilişkili (traces?feedback=down)", traces["total"] == 1 and traces["items"][0]["id"] == trace_id
          and traces["items"][0]["feedback"] == "down")  # fmt: skip
    trace = (await get(client, f"/api/traces/{trace_id}")).json()
    check("iz ayrıntısında geri bildirim", (trace.get("feedback") or {}).get("reason") == "wrong_info")
    stats = (await get(client, "/api/stats")).json()
    check("istatistikte geri bildirim sayıldı", stats["feedback"]["down"] >= 1
          and any(x["reason"] == "wrong_info" for x in stats["feedback"]["down_reasons"]))  # fmt: skip
    r = await client.delete(f"/api/messages/{message_id}/feedback")
    check("geri bildirim silme", r.status_code == 204
          and (await get(client, f"/api/messages/{message_id}/feedback")).status_code == 404)  # fmt: skip


async def step_stats_traces(client: httpx.AsyncClient, started_at: str) -> None:
    section("10) İstatistikler, iz süzme ve yeniden çalıştırma")
    stats = (await get(client, "/api/stats", days=7)).json()
    print(f"  sayılar: {stats['counts']}")
    print(f"  bugün: {stats['questions_per_day'][-1]}  bulunamadı: {stats['no_answer']}")
    print("  gecikme p50/p95 (ms): " + ", ".join(
        f"{k}={v['p50']:.0f}/{v['p95']:.0f}" for k, v in stats["latency_ms"].items()))  # fmt: skip
    print(f"  modeller: {[(m['model'], m['requests']) for m in stats['models']]}")
    print(f"  en çok kaynak gösterilen: {[(d['filename'], d['citations']) for d in stats['top_documents'][:3]]}")
    check("sayılar: belge, parça, sohbet, mesaj", all(stats["counts"][k] > 0 for k in
          ("documents", "chunks", "conversations", "messages")))  # fmt: skip
    check("günlük soru sayısı (7 gün, bugün > 0)", len(stats["questions_per_day"]) == 7
          and stats["questions_per_day"][-1]["questions"] > 0)  # fmt: skip
    check("aşama gecikmeleri p50/p95", {"search", "first_token", "llm", "total"} <= set(stats["latency_ms"])
          and all(v["p50"] <= v["p95"] for v in stats["latency_ms"].values()))  # fmt: skip
    check("model bazında kullanım", any(m["requests"] > 0 for m in stats["models"]))
    check("geri bildirim oranı alanları", {"up", "down", "rate", "satisfaction"} <= set(stats["feedback"]))
    check("en çok kaynak gösterilen belgeler", len(stats["top_documents"]) > 0
          and stats["top_documents"][0]["citations"] > 0 and stats["top_documents"][0]["filename"])  # fmt: skip
    check("'bulunamadı' oranı", stats["no_answer"]["count"] >= 2 and 0 < stats["no_answer"]["rate"] <= 1)

    base = {"date_from": started_at, "limit": 100}
    everything = (await get(client, "/api/traces", **base)).json()
    errors = (await get(client, "/api/traces", has_error="true", **base)).json()
    check("süzme: hata", errors["total"] >= 1 and all(t["error"] for t in errors["items"]),
          f"{errors['total']}/{everything['total']} iz hatalı")  # fmt: skip
    slow = (await get(client, "/api/traces", min_total_ms=1000, **base)).json()
    fast = (await get(client, "/api/traces", max_total_ms=1000, **base)).json()
    check("süzme: süre eşiği", all(t["timings"]["total_ms"] >= 1000 for t in slow["items"])
          and all(t["timings"]["total_ms"] <= 1000 for t in fast["items"])
          and slow["total"] > 0, f"≥1s: {slow['total']}, ≤1s: {fast['total']}")  # fmt: skip
    model = (await get(client, "/api/traces", model="olmayan-model:1b", **base)).json()
    check("süzme: model", model["total"] >= 1 and all(t["model"] == "olmayan-model:1b" for t in model["items"]))
    future = (await get(client, "/api/traces", date_from="2999-01-01T00:00:00Z")).json()
    check("süzme: tarih", future["total"] == 0 and everything["total"] > 10)
    none = (await get(client, "/api/traces", no_answer="true", **base)).json()
    check("süzme: bulunamadı", none["total"] >= 2 and all(t["no_answer"] for t in none["items"]))
    names = (await get(client, "/api/traces/models")).json()
    check("izlerdeki model adları", any(row["model"] for row in names))

    source = next(t for t in everything["items"] if t["question"] == XR_QUESTION and not t["error"]
                  and t["conversation_id"])  # fmt: skip
    r = await client.post(f"/api/traces/{source['id']}/replay", json={})
    same = r.json()
    replay_traces.add(same.get("trace_id"))
    check("replay (aynı seçenekler): cevap ve yeni iz", r.status_code == 200 and bool(same["answer"])
          and same["replay_of"] == source["id"] and same["options"]["mode"] == source["options"]["mode"]
          and same["message_id"] is None, one_line(same["answer"], 90))  # fmt: skip
    r = await client.post(f"/api/traces/{source['id']}/replay", json={
        "options": {"mode": "keyword", "top_k": 2}, "generation": {"template": "concise", "max_tokens": 60}})  # fmt: skip
    changed = r.json()
    replay_traces.add(changed.get("trace_id"))
    check("replay (değiştirilmiş seçenekler)", changed["options"]["mode"] == "keyword" and len(changed["sources"]) <= 2
          and changed["trace_id"] != source["id"], one_line(changed["answer"], 90))  # fmt: skip
    replayed = (await get(client, f"/api/traces/{changed['trace_id']}")).json()
    check("replay izi: replay_of dolu, sohbete bağlı değil", replayed["extra"]["replay_of"] == source["id"]
          and replayed["conversation_id"] is None and "embed_ms" not in replayed["timings"])  # fmt: skip
    s = await stream(client, f"/api/traces/{source['id']}/replay", {"stream": True, "generation": SHORT})
    check("replay akış olarak (meta olmadan)", s["types"] == ["sources", "token", "done"])
    replay_traces.add((s["done"] or {}).get("trace_id"))
    count = (await get(client, f"/api/conversations/{source['conversation_id']}")).json()["messages"]
    check("replay sohbete mesaj eklemedi", len(count) == 2)


async def step_robustness(client: httpx.AsyncClient) -> None:
    section("11) Sağlamlık: kuyruk ve zaman aşımı")
    await client.put("/api/settings", json={"server": {"max_concurrent_generations": 1}})
    gen = {"max_tokens": 120}
    first, second = await asyncio.gather(
        chat(client, "İade süresi kaç gündür?", generation=gen),
        chat(client, "Garanti süresi ne kadardır?", generation=gen),
    )
    queued = [c for c in (first, second) if c["queue"]]
    print(f"  olay sıraları: {first['types']} | {second['types']}\n  kuyruk olayı: {queued[0]['queue'] if queued else None}")
    check("eşzamanlı üretim sınırı: ikinci istek kuyruk bilgisi aldı", len(queued) == 1
          and queued[0]["queue"]["position"] == 1 and queued[0]["queue"]["limit"] == 1
          and queued[0]["types"] == ["meta", "sources", "queue", "token", "done"])  # fmt: skip
    check("kuyruktaki istek de tamamlandı", all(c["answer"] and not c["error"] for c in (first, second)))
    if queued and queued[0]["done"]["trace_id"]:
        trace = (await get(client, f"/api/traces/{queued[0]['done']['trace_id']}")).json()
        check("bekleme süresi ize yazıldı (queue_ms)", trace["timings"].get("queue_ms", 0) > 0,
              f"queue_ms={trace['timings'].get('queue_ms')}")  # fmt: skip

    await client.put("/api/settings", json={"server": {"max_concurrent_generations": 2, "generation_timeout_s": 1}})
    c = await chat(client, "İade, garanti ve kargo koşullarını tüm ayrıntılarıyla, uzun uzun açıkla.",
                   options={"top_k": 8}, generation={"template": "detailed"})  # fmt: skip
    print(f"  zaman aşımı: {c['types']} ({c['seconds']:.1f}s) hata={one_line((c['error'] or {}).get('message', ''), 90)}")
    check("uzun üretim zaman aşımına uğruyor (error code=timeout, sonra done)", c["error"] is not None
          and c["error"].get("code") == "timeout" and c["types"][-1] == "done" and c["seconds"] < 5)  # fmt: skip
    if c["answer"]:
        saved = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()["messages"][-1]
        check("zaman aşımında yarım cevap işaretli kaydedildi", saved["role"] == "assistant"
              and saved["meta"].get("interrupted") == "timeout" and c["done"]["interrupted"] == "timeout")  # fmt: skip
    await client.post("/api/settings/reset", json={"section": "server"})
    queue = (await get(client, "/api/models")).json()["generation_queue"]
    check("zaman aşımından sonra yuva boş", queue["active"] == 0 and queue["waiting"] == 0, str(queue))


# ---------------------------------------------------------------------------- run


async def restore_settings(client: httpx.AsyncClient, original: dict) -> None:
    await client.post("/api/settings/reset", json={})
    payload = {name: values for name, values in original.items() if values}
    if payload:
        await client.put("/api/settings", json=payload)


async def cleanup(client: httpx.AsyncClient) -> int:
    removed = 0
    for conversation_id in sorted(created):
        r = await client.delete(f"/api/conversations/{conversation_id}")
        removed += r.status_code == 204
    for trace_id in sorted(t for t in replay_traces if t):
        await client.delete(f"/api/traces/{trace_id}")
    return removed


async def main() -> int:
    print(f"Hedef: {API}")
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(600, connect=10)) as client:
        health = (await client.get("/api/health")).json()
        if not (health.get("embed_ready") and health.get("llm_ready")) or health.get("router_errors"):
            print(f"Servis hazır değil: {health}")
            return 2
        original = (await client.get("/api/settings")).json()["overrides"]
        started_at = (await client.get("/api/traces", params={"limit": 1})).json()["items"]
        started_at = started_at[0]["created_at"] if started_at else "2000-01-01T00:00:00Z"
        before = len((await client.get("/api/conversations", params={"archived": "all"})).json())
        try:
            # Settings left behind by other runs must not affect the results; they are restored at the end.
            await client.post("/api/settings/reset", json={})
            legacy = await step_legacy(client)
            await step_numeric(client, legacy)
            await step_settings(client)
            await step_models(client)
            await step_generation(client)
            await step_disconnect(client)
            await step_conversations(client)
            await step_summary(client)
            await step_feedback(client)
            await step_stats_traces(client, started_at)
            await step_robustness(client)
        finally:
            section("Temizlik")
            await restore_settings(client, original)
            removed = await cleanup(client)
            after = len((await client.get("/api/conversations", params={"archived": "all"})).json())
            restored = (await client.get("/api/settings")).json()["overrides"]
            check("test sohbetleri silindi", removed == len(created),
                  f"{removed}/{len(created)} silindi; sohbet sayısı {before} → {after}")  # fmt: skip
            check("ayarlar başlangıçtaki haline döndü", restored == original, str(restored))

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} kontrol geçti")
    for name in failed:
        print(f"  KALDI: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
