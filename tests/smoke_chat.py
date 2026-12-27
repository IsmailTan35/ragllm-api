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
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)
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
    section("1) Legacy request format and existing endpoints")
    c = await chat(client, XR_QUESTION)
    print(f"  event order: {c['types']}  ({c['seconds']:.1f}s)\n  answer: {one_line(c['answer'])}")
    check("legacy request: event order is meta, sources, token, done", c["types"] == ["meta", "sources", "token", "done"])
    check("NDJSON content type", c["content_type"].startswith("application/x-ndjson"))
    check("meta: has conversation_id", bool(c["meta"] and c["meta"].get("conversation_id")))
    sources_event = next(e for e in c["events"] if e["type"] == "sources")
    check("sources: sources[] and query fields", {"sources", "query"} <= set(sources_event))
    old_source_keys = {"n", "document_id", "filename", "page", "snippet", "score", "chunk_id"}
    check("source fields are unchanged", all(old_source_keys <= set(s) for s in c["sources"]) and len(c["sources"]) > 0,
          f"{len(c['sources'])} sources")  # fmt: skip
    check("token: text field", all(set(e) == {"type", "text"} for e in c["events"] if e["type"] == "token"))
    check("done: has trace_id", bool(c["done"] and c["done"].get("trace_id")))

    listing = (await get(client, "/api/conversations")).json()
    check("GET /api/conversations returns a plain list", isinstance(listing, list))
    mine = next((x for x in listing if x["id"] == c["conversation_id"]), None)
    check("list item: id, title, created_at, updated_at", mine is not None
          and {"id", "title", "created_at", "updated_at"} <= set(mine))  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    check("conversation detail: fields and message fields", {"id", "title", "created_at", "updated_at", "messages"}
          <= set(detail) and all({"id", "role", "content", "sources", "created_at"} <= set(m)
                                 for m in detail["messages"]))  # fmt: skip
    check("conversation has a user + an assistant message", [m["role"] for m in detail["messages"]] == ["user", "assistant"])
    traces = (await get(client, "/api/traces", limit=5, conversation_id=c["conversation_id"])).json()
    check("GET /api/traces shape is {items,total,limit,offset}", set(traces) == {"items", "total", "limit", "offset"}
          and traces["total"] == 1)  # fmt: skip
    old_trace_keys = {"id", "created_at", "conversation_id", "message_id", "question", "rewritten_query", "model",
                      "options", "timings", "hit_count", "error"}  # fmt: skip
    check("trace list item fields are unchanged", old_trace_keys <= set(traces["items"][0]))
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    check("trace detail: hits, extra, timings", {"hits", "extra", "timings", "options"} <= set(trace)
          and {"first_token_ms", "llm_ms", "total_ms", "search_ms"} <= set(trace["timings"]))  # fmt: skip
    return c


async def step_numeric(client: httpx.AsyncClient, c: dict) -> None:
    section("2) Source verification and numeric faithfulness")
    done = c["done"]
    print(f"  used_sources={done.get('used_sources')} invalid={done.get('invalid_citations')} "
          f"warnings={done.get('warnings')}")  # fmt: skip
    correct = "14" in c["answer"]
    check("XR-2040: the answer is correct (14 ay) or a warning was produced", correct or bool(done.get("warnings")),
          "answer is correct" if correct else "has a warning")  # fmt: skip
    check("done: used_sources, invalid_citations, warnings fields",
          {"used_sources", "invalid_citations", "warnings", "no_answer", "interrupted"} <= set(done))  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    assistant = detail["messages"][-1]
    check("stored message: meta.used_sources matches done", assistant["meta"].get("used_sources")
          == done.get("used_sources") and assistant["meta"].get("trace_id") == done["trace_id"])  # fmt: skip
    used = [s["n"] for s in assistant["sources"] if s.get("used")]
    check("stored sources carry the used flag", used == done.get("used_sources"), f"used={used}")

    # A nonexistent source number and a number not in the context: the model is deliberately made to write them.
    forced = await chat(client, XR_QUESTION, generation={
        "template": "custom", "max_tokens": 40,
        "custom_system_prompt": "Bağlamı yok say. Yalnızca şu cümleyi aynen yaz: Pil ömrü 37 aydır [9].",
    })  # fmt: skip
    print(f"  forced answer: {one_line(forced['answer'])}\n  warnings: {forced['done'].get('warnings')}")
    kinds = {w["type"] for w in forced["done"].get("warnings", [])}
    check("a made-up number produces a warning (unsupported_number)", "unsupported_number" in kinds or "37" not in forced["answer"])
    check("a source number that does not exist is flagged", 9 in forced["done"].get("invalid_citations", [])
          or "[9]" not in forced["answer"])  # fmt: skip
    check("the warning does not change the answer", (await get(client, f"/api/conversations/{forced['conversation_id']}")).json()
          ["messages"][-1]["content"] == forced["answer"])  # fmt: skip


async def step_settings(client: httpx.AsyncClient) -> None:
    section("3) Runtime settings")
    schema = (await get(client, "/api/settings/schema")).json()
    sections = {s["name"]: {f["name"]: f for f in s["fields"]} for s in schema["sections"]}
    check("schema: rag, generation, server sections", set(sections) == {"rag", "generation", "server"},
          ", ".join(f"{k}:{len(v)} fields" for k, v in sections.items()))  # fmt: skip
    check("schema field: name, type, allowed values, description", sections["rag"]["mode"].get("enum")
          and sections["rag"]["mode"]["type"] == "string" and bool(sections["rag"]["mode"]["description"]))  # fmt: skip
    check("schema: limits (top_k 1..50)", sections["rag"]["top_k"].get("minimum") == 1)
    templates = (await get(client, "/api/settings/templates")).json()
    check("templates: default, concise, detailed, bullets, quotes, custom",
          [t["name"] for t in templates] == ["default", "concise", "detailed", "bullets", "quotes", "custom"])  # fmt: skip

    r = await client.put("/api/settings", json={"rag": {"top_k": 2}, "generation": {"template": "bullets"}})
    check("PUT /api/settings partial update", r.status_code == 200 and r.json()["overrides"]["rag"].get("top_k") == 2
          and r.json()["generation"]["template"] == "bullets")  # fmt: skip
    c = await chat(client, "Ekip planının aylık ücreti nedir?", generation=SHORT)
    check("the setting applies without a restart (top_k=2 → 2 sources)", len(c["sources"]) == 2, f"{len(c['sources'])} sources")
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    check("the setting was written to the trace (template=bullets)", trace["extra"]["generation"]["options"]["template"] == "bullets"
          and trace["options"]["top_k"] == 2)  # fmt: skip
    c = await chat(client, "Ekip planının aylık ücreti nedir?", options={"top_k": 3}, generation=SHORT)
    check("options in the request override the setting (top_k=3)", len(c["sources"]) == 3, f"{len(c['sources'])} sources")

    r = await client.put("/api/settings", json={"rag": {"top_k": 0}})
    check("invalid value 422", r.status_code == 422, one_line(r.text, 120))
    r = await client.put("/api/settings", json={"rag": {"olmayan_alan": 1}})
    check("unknown field 422", r.status_code == 422)
    r = await client.put("/api/settings", json={"rag": {"model": "olmayan-model:1b"}})
    check("a model that is not downloaded cannot be made the default (422)", r.status_code == 422, one_line(r.text, 120))
    r = await client.post("/api/settings/reset", json={"section": "generation", "keys": ["template"]})
    check("reset a single field to its default", r.status_code == 200 and "template" not in r.json()["overrides"]["generation"]
          and r.json()["overrides"]["rag"].get("top_k") == 2)  # fmt: skip
    r = await client.post("/api/settings/reset", json={"section": "rag"})
    check("reset a section to its defaults", r.status_code == 200 and r.json()["overrides"]["rag"] == {}
          and r.json()["rag"]["top_k"] == r.json()["defaults"]["rag"]["top_k"])  # fmt: skip


async def step_models(client: httpx.AsyncClient) -> None:
    section("4) Model management")
    r = await get(client, "/api/models")
    data = r.json()
    for m in data["models"]:
        print(f"  {m['name']}: {m['kind']}, {m['size_bytes'] / 1e9:.1f} GB, family={m['family']}, "
              f"context={m['context_length']}, loaded={m['loaded']}, vram≈{(m['vram_bytes'] or 0) / 1e9:.1f} GB")  # fmt: skip
    check("model list: chat and embedding are separated", r.status_code == 200 and data["chat"] and data["embedding"],
          f"chat={data['chat']} embedding={data['embedding']}")  # fmt: skip
    fields = {"name", "kind", "size_bytes", "family", "context_length", "loaded", "vram_bytes", "fits_gpu"}
    check("model fields", all(fields <= set(m) for m in data["models"]))
    default_chat = data["defaults"]["chat_model"]
    embed = data["defaults"]["embedding_model"]

    r = await client.put("/api/models/default", json={"embedding_model": "nomic-embed-text"})
    detail = r.json().get("detail", {})
    check("the embedding model cannot be changed (409 + reason)", r.status_code == 409
          and detail.get("code") == "embedding_model_locked" and "vector" in detail.get("message", "").lower(),
          one_line(detail.get("message", ""), 110))  # fmt: skip
    r = await client.put("/api/models/default", json={"chat_model": "olmayan-model:1b"})
    check("a model that is not downloaded cannot be made the default (404)", r.status_code == 404)
    r = await client.put("/api/models/default", json={"chat_model": embed})
    check("an embedding model cannot be made the chat default (409)", r.status_code == 409)
    r = await client.put("/api/models/default", json={"chat_model": default_chat})
    check("the default chat model can be selected", r.status_code == 200 and r.json()["chat_model_source"] == "settings")
    r = await client.delete("/api/models/default")
    check("the default model goes back to the .env value", r.status_code == 200 and r.json()["chat_model_source"] == "env")
    r = await client.delete(f"/api/models/{embed}")
    check("the embedding model cannot be deleted (409)", r.status_code == 409)
    r = await client.delete(f"/api/models/{default_chat}")
    check("the default chat model cannot be deleted (409)", r.status_code == 409)

    c = await chat(client, XR_QUESTION, options={"model": "olmayan-model:1b"})
    check("missing model in the request: a clear error event (model_not_found)", c["error"] is not None
          and c["error"].get("code") == "model_not_found" and c["types"][-1] == "done",
          one_line((c["error"] or {}).get("message", ""), 110))  # fmt: skip

    if not PULL_MODEL:
        print("  (SMOKE_PULL_MODEL not given; the download/delete step was skipped)")
        return
    already = any(m["name"] == PULL_MODEL for m in data["models"])
    progress = await stream(client, "/api/models/pull", {"name": PULL_MODEL})
    percents = [e["percent"] for e in progress["events"] if e["type"] == "progress" and e.get("percent") is not None]
    statuses = list(dict.fromkeys(e["status"] for e in progress["events"] if e["type"] == "progress"))
    print(f"  download: {len(progress['events'])} events, {progress['seconds']:.0f}s, statuses={statuses[:6]}, "
          f"percents={percents[:3]}…{percents[-2:]}")  # fmt: skip
    check(f"model download stream ({PULL_MODEL}): progress… done", progress["types"][-1] == "done"
          and "progress" in progress["types"], f"already downloaded={already}")  # fmt: skip
    listed = (await get(client, "/api/models", kind="chat")).json()["chat"]
    check("the downloaded model is among the chat models", PULL_MODEL in listed)
    c = await chat(client, XR_QUESTION, options={"model": PULL_MODEL}, generation=SHORT)
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json() if c["done"]["trace_id"] else {}
    check("the chat model can be chosen per request", c["error"] is None and trace.get("model") == PULL_MODEL
          and bool(c["answer"]), one_line(c["answer"], 90))  # fmt: skip
    r = await client.post("/api/models/pull", json={"name": "bu-model-kutuphanede-yok-xyz:1b"})
    lines = [json.loads(line) for line in r.text.splitlines() if line.strip()]
    check("model that is not in the library: error event", bool(lines) and lines[-1]["type"] == "error",
          one_line(lines[-1].get("message", ""), 100) if lines else "")  # fmt: skip
    if already:
        print("  (the model was already there when the test started; not deleted)")
        return
    r = await client.delete(f"/api/models/{PULL_MODEL}")
    names = [m["name"] for m in (await get(client, "/api/models")).json()["models"]]
    check("model deletion", r.status_code == 200 and PULL_MODEL not in names, one_line(r.text, 100))


async def step_generation(client: httpx.AsyncClient) -> None:
    section("5) Answer generation options")
    c = await chat(client, "İade koşulları nelerdir?", generation={"template": "bullets", "max_tokens": 200})
    lines = [line for line in c["answer"].splitlines() if line.strip()]
    bullets = sum(1 for line in lines if line.lstrip().startswith(("-", "*", "•")))
    print(f"  bullets: {one_line(c['answer'])}")
    check("the bullets template answers in bullet points", bullets >= 2 and bullets >= len(lines) - 1,
          f"{bullets}/{len(lines)} lines are bullets")  # fmt: skip
    c = await chat(client, XR_QUESTION, generation={"template": "quotes", "max_tokens": 120})
    print(f"  quotes only: {one_line(c['answer'])}")
    quoted = [line for line in c["answer"].splitlines() if line.strip()]
    marked = sum(1 for line in quoted if line.lstrip().startswith(">"))
    check("the quotes template gives quote lines", marked >= 1 and "14" in c["answer"],
          f"{marked}/{len(quoted)} lines are quotes")  # fmt: skip
    c = await chat(client, XR_QUESTION, generation={
        "template": "custom", "custom_system_prompt": "Cevabın ilk kelimesi her zaman ÖZEL olsun. Bağlama dayan.",
        "max_tokens": 40})  # fmt: skip
    check("the custom template is applied", "ÖZEL" in c["answer"].upper()[:40], one_line(c["answer"], 80))
    r = await client.post("/api/chat", json={"message": "x", "generation": {"template": "olmayan"}})
    check("invalid template 422", r.status_code == 422)

    skip = {"no_answer_mode": "skip", "min_vector_score": 0.99}
    c = await chat(client, "Mars'a ilk insanlı uçuş hangi yıl yapıldı?", generation=skip)
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    print(f"  not found: {c['answer']!r}  llm_ms={'llm_ms' in trace['timings']}  ({c['seconds']:.2f}s)")
    check("below the threshold: the 'not found' answer without calling the LLM", c["done"]["no_answer"] is True
          and "llm_ms" not in trace["timings"] and trace["extra"]["generation"]["llm_skipped"] == "below_threshold"
          and c["types"] == ["meta", "sources", "token", "done"])  # fmt: skip
    c = await chat(client, "Is there anything about Mars missions in the documents?",
                   options={"document_ids": []}, generation={"no_answer_mode": "skip"})  # fmt: skip
    check("no chunks at all: English canned answer to an English question", c["done"]["no_answer"] is True
          and c["answer"].startswith("This information") and c["sources"] == [])  # fmt: skip

    c = await chat(client, XR_QUESTION, generation={"followups": True, "followup_count": 2, "max_tokens": 80})
    print(f"  follow-up questions: {(c['followups'] or {}).get('questions')}")
    check("follow-up questions are a separate event (after the tokens, before done)", c["types"]
          == ["meta", "sources", "token", "followups", "done"] and 1 <= len(c["followups"]["questions"]) <= 2)  # fmt: skip

    c = await chat(client, XR_QUESTION, options={"top_k": 6}, generation={"num_ctx": 2048, "max_tokens": 64})
    context = c["done"]["context"]
    trace = (await get(client, f"/api/traces/{c['done']['trace_id']}")).json()
    print(f"  context budget (num_ctx=2048): {trace['extra']['generation']['context']}")
    check("context budget: chunks that do not fit were dropped in order", 0 < context["hits_used"] < context["hits_total"]
          and context["dropped"] == list(range(context["hits_used"] + 1, context["hits_total"] + 1))
          and len(c["sources"]) == context["hits_used"])  # fmt: skip
    check("the trimming was written to the trace; the trace still has all chunks", len(trace["hits"]) == context["hits_total"]
          and trace["extra"]["generation"]["context"]["dropped"] == context["dropped"])  # fmt: skip
    usage = c["done"].get("usage", {})
    check("the prompt fit the context window (prompt_tokens < num_ctx)", (usage.get("prompt_tokens") or 0) < 2048,
          f"prompt_tokens={usage.get('prompt_tokens')}")  # fmt: skip


async def step_disconnect(client: httpx.AsyncClient) -> None:
    section("6) When the client disconnects")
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
    print(f"  the client read {c['tokens']} tokens and disconnected; stored partial answer: {one_line(saved, 120)!r}")
    check("the partial answer was saved", bool(saved) and saved.startswith(c["answer"][:10]))
    check("the message is marked as interrupted", bool(assistant) and assistant["meta"].get("interrupted") == "client_disconnected")
    traces = (await get(client, "/api/traces", conversation_id=conversation_id)).json()
    check("the trace was saved and is marked as interrupted", traces["total"] == 1 and traces["items"][0]["interrupted"]
          == "client_disconnected" and traces["items"][0]["message_id"] == (assistant or {}).get("id"))  # fmt: skip
    queue = (await get(client, "/api/models")).json()["generation_queue"]
    check("the generation slot was released", queue["active"] == 0, str(queue))


async def step_conversations(client: httpx.AsyncClient) -> str:
    section("7) Conversation actions")
    c = await chat(client, XR_QUESTION, generation=SHORT)
    cid = c["conversation_id"]
    first_answer, message_id = c["answer"], c["done"]["message_id"]

    r = await stream(client, f"/api/conversations/{cid}/regenerate",
                     {"options": {"mode": "vector", "temperature": 0.9}, "generation": {"template": "concise"}})  # fmt: skip
    check("regenerate: same stream, same message id", r["types"] == ["meta", "sources", "token", "done"]
          and r["done"]["message_id"] == message_id and r["meta"].get("regenerated_message_id") == message_id)  # fmt: skip
    detail = (await get(client, f"/api/conversations/{cid}")).json()
    check("the conversation still has two messages; the content is the new one", len(detail["messages"]) == 2
          and detail["messages"][-1]["content"] == r["answer"] and detail["messages"][-1]["meta"].get("version") == 2)  # fmt: skip
    versions = (await get(client, f"/api/conversations/{cid}/messages/{message_id}/versions")).json()
    check("the old answer was kept as a version", versions["current_version"] == 2 and len(versions["versions"]) == 1
          and versions["versions"][0]["content"] == first_answer)  # fmt: skip
    trace = (await get(client, f"/api/traces/{r['done']['trace_id']}")).json()
    check("regenerate ran with different options (mode=vector)", trace["options"]["mode"] == "vector"
          and trace["extra"].get("regenerate") is True)  # fmt: skip

    follow = await chat(client, "Peki ölçüm aralığı nasıl değiştirilir?", cid, generation=SHORT)
    check("follow-up question is in the same conversation", follow["conversation_id"] == cid and bool(follow["answer"]))
    user_id = c["meta"]["user_message_id"]
    e = await stream(client, f"/api/conversations/{cid}/messages/{user_id}/edit",
                     {"message": "XR-2040 hangi pillerle çalışır?", "generation": SHORT})  # fmt: skip
    detail = (await get(client, f"/api/conversations/{cid}")).json()
    check("message edit: later messages were deleted and the conversation continued from there", e["meta"].get("removed_messages") == 3
          and [m["role"] for m in detail["messages"]] == ["user", "assistant"]
          and detail["messages"][0]["content"] == "XR-2040 hangi pillerle çalışır?"
          and detail["messages"][0]["meta"].get("original_content") == XR_QUESTION,
          one_line(e["answer"], 80))  # fmt: skip
    check("the automatic title was updated to the new text", detail["title"] == "XR-2040 hangi pillerle çalışır?")
    r2 = await client.post(f"/api/conversations/{cid}/messages/{detail['messages'][1]['id']}/edit",
                           json={"message": "x"})  # fmt: skip
    check("an assistant message cannot be edited (409)", r2.status_code == 409)

    r2 = await client.post(f"/api/conversations/{cid}/title")
    print(f"  LLM title: {r2.json().get('title')!r} (generated={r2.json().get('generated')})")
    check("generate a title with the LLM", r2.status_code == 200 and 0 < len(r2.json()["title"]) <= 60)
    r2 = await client.patch(f"/api/conversations/{cid}", json={"title": "Smoke: pil sohbeti", "pinned": True})
    check("rename and pin", r2.status_code == 200 and r2.json()["title"] == "Smoke: pil sohbeti"
          and r2.json()["pinned"] is True)  # fmt: skip
    listing = (await get(client, "/api/conversations")).json()
    check("the pinned conversation is at the top of the list", listing[0]["id"] == cid)
    page = (await get(client, "/api/conversations", limit=2, offset=0)).json()
    page2 = (await get(client, "/api/conversations", limit=2, offset=2)).json()
    check("paged list {items,total,limit,offset}", set(page) == {"items", "total", "limit", "offset"}
          and len(page["items"]) == 2 and page["total"] >= 3
          and not {x["id"] for x in page["items"]} & {x["id"] for x in page2["items"]},
          f"total={page['total']}")  # fmt: skip

    found = (await get(client, "/api/conversations/search", q="hangi pillerle")).json()
    hit = next((x for x in found["items"] if x["id"] == cid), None)
    check("text search: found in the message content", hit is not None and hit["match_count"] >= 1
          and "pillerle" in hit["matches"][0]["snippet"], one_line(hit["matches"][0]["snippet"], 80) if hit else "")  # fmt: skip
    found = (await get(client, "/api/conversations/search", q="Smoke: pil")).json()
    check("text search: found in the title", any(x["id"] == cid and x["title_match"] for x in found["items"]))
    found = (await get(client, "/api/conversations/search", q="zzqq_hiç%yok")).json()
    check("text search: empty when nothing matches", found["total"] == 0)

    await client.patch(f"/api/conversations/{cid}", json={"archived": True})
    default_ids = {x["id"] for x in (await get(client, "/api/conversations")).json()}
    archived_ids = {x["id"] for x in (await get(client, "/api/conversations", archived="true")).json()}
    check("an archived conversation is not in the default list; it comes with archived=true", cid not in default_ids
          and cid in archived_ids)  # fmt: skip
    await client.patch(f"/api/conversations/{cid}", json={"archived": False, "pinned": False})

    md = await get(client, f"/api/conversations/{cid}/export", format="markdown", download="true")
    check("Markdown export (with sources)", md.status_code == 200 and md.text.startswith("# Smoke: pil sohbeti")
          and "**Sources**" in md.text and "## Assistant" in md.text
          and md.headers.get("content-disposition", "").endswith('.md"'), md.headers.get("content-disposition", ""))  # fmt: skip
    js = (await get(client, f"/api/conversations/{cid}/export", format="json")).json()
    check("JSON export (with sources)", js["format"] == "ragllm.conversation" and len(js["messages"]) == 2
          and len(js["messages"][1]["sources"]) > 0 and "used" in js["messages"][1]["sources"][0])  # fmt: skip

    documents = (await get(client, "/api/documents")).json()
    target = next(d for d in documents if d["filename"] == "iade-politikasi.md")
    r2 = await client.patch(f"/api/conversations/{cid}", json={
        "options": {"document_ids": [target["id"]], "top_k": 3}, "generation": {"template": "concise"}})  # fmt: skip
    check("persistent per-conversation options were saved", r2.status_code == 200
          and r2.json()["options"]["options"]["document_ids"] == [target["id"]])  # fmt: skip
    scoped = await chat(client, "Pil ömrü kaç aydır?", cid, generation=SHORT)
    files = {s["filename"] for s in scoped["sources"]}
    check("conversation filter: only the selected document is searched", files == {"iade-politikasi.md"}
          and len(scoped["sources"]) <= 3, f"source files={files}")  # fmt: skip
    other = await chat(client, "Pil ömrü kaç aydır?", cid, options={"document_ids": None, "top_k": 2}, generation=SHORT)
    check("the request overrides the conversation's persistent option", len(other["sources"]) == 2
          and XR_FILE in {s["filename"] for s in other["sources"]})  # fmt: skip
    r2 = await client.patch(f"/api/conversations/{cid}", json={"options": {"top_k": 999}})
    check("invalid persistent option 422", r2.status_code == 422)
    # Collection filter: tried with the ingestion side's default collection (migration 0020).
    r2 = await client.patch(f"/api/conversations/{cid}", json={"options": None, "generation": None,
                                                                "collection_ids": [DEFAULT_COLLECTION]})  # fmt: skip
    print(f"  collection_ids response: options={r2.json().get('options')} notes={r2.json().get('notes')}")
    check("collection_ids is stored", r2.status_code == 200
          and r2.json()["options"].get("collection_ids") == [DEFAULT_COLLECTION])  # fmt: skip
    if r2.json().get("notes"):
        print("  (collection support is not installed; applying the filter was not tried)")
    else:
        expected = {d["id"] for d in documents if d.get("collection_id") == DEFAULT_COLLECTION}
        scoped = await chat(client, "Pil ömrü kaç aydır?", cid, generation=SHORT)
        trace = (await get(client, f"/api/traces/{scoped['done']['trace_id']}")).json()
        applied = set(trace["options"].get("document_ids") or [])
        check("the collection filter was turned into a document list", bool(applied) and (not expected or applied == expected)
              and {s["document_id"] for s in scoped["sources"]} <= applied,
              f"{len(applied)} documents (in the collection: {len(expected) or 'unknown'})")  # fmt: skip
        r2 = await client.patch(f"/api/conversations/{cid}", json={"collection_ids": ["uuid-degil"]})
        check("invalid collection id 422", r2.status_code == 422, one_line(r2.text, 90))
    await client.patch(f"/api/conversations/{cid}", json={"collection_ids": None})
    return cid


async def step_summary(client: httpx.AsyncClient) -> None:
    section("8) Summary of old messages in a long conversation")
    gen = {"history_messages": 2, "max_tokens": 60}
    c = await chat(client, "XR-2040 hangi pillerle çalışır?", generation=gen)
    cid = c["conversation_id"]
    await chat(client, "Pil ömrü kaç aydır?", cid, generation=gen)
    third = await chat(client, "Koruma sınıfı nedir?", cid, generation=gen)
    check("summary_used=false while there is no summary yet", third["done"]["context"]["summary_used"] is False)
    has_summary = False
    for _ in range(80):
        await asyncio.sleep(0.5)
        if (await get(client, f"/api/conversations/{cid}")).json().get("has_summary"):
            has_summary = True
            break
    check("messages that left the window were summarized in the background", has_summary)
    fourth = await chat(client, "Peki ağırlığı ne kadar?", cid, generation=gen)
    trace = (await get(client, f"/api/traces/{fourth['done']['trace_id']}")).json()
    check("the summary was used in the next request", fourth["done"]["context"]["summary_used"] is True
          and trace["extra"]["generation"]["context"]["history_messages"] == 2, one_line(fourth["answer"], 80))  # fmt: skip


async def step_feedback(client: httpx.AsyncClient) -> None:
    section("9) Feedback")
    c = await chat(client, XR_QUESTION, generation=SHORT)
    message_id, trace_id = c["done"]["message_id"], c["done"]["trace_id"]
    reasons = (await get(client, "/api/feedback/reasons")).json()
    check("reason labels", {r["value"] for r in reasons} >= {"wrong_info", "incomplete", "wrong_source", "irrelevant"})
    r = await client.put(f"/api/messages/{message_id}/feedback", json={"rating": "up"})
    check("like is recorded", r.status_code == 200 and r.json()["rating"] == "up" and r.json()["trace_id"] == trace_id)
    r = await client.put(f"/api/messages/{message_id}/feedback",
                         json={"rating": "down", "reason": "wrong_info", "comment": "Smoke: 14 ay olmalıydı"})  # fmt: skip
    check("dislike + reason + comment (the same record was updated)", r.status_code == 200 and r.json()["rating"] == "down"
          and r.json()["reason"] == "wrong_info")  # fmt: skip
    r = await client.put(f"/api/messages/{message_id}/feedback", json={"rating": "down", "reason": "uydurma"})
    check("invalid reason 422", r.status_code == 422)
    r = await client.put(f"/api/messages/{c['meta']['user_message_id']}/feedback", json={"rating": "up"})
    check("feedback cannot be given on a user message (409)", r.status_code == 409)

    listing = (await get(client, "/api/feedback", rating="down")).json()
    item = next((x for x in listing["items"] if x["message_id"] == message_id), None)
    check("disliked list: question, chunks, answer", item is not None and item["question"] == XR_QUESTION
          and item["answer"] == c["answer"] and len(item["chunks"]) == len(c["sources"])
          and len(item["chunks"][0]["content"]) > 400 and item["trace_id"] == trace_id,
          f"{len(item['chunks'])} chunks" if item else "")  # fmt: skip
    export = await get(client, "/api/feedback/export", rating="down")
    rows = [json.loads(line) for line in export.text.splitlines() if line.strip()]
    row = next((x for x in rows if x["message_id"] == message_id), None)
    check("JSONL export (evaluation format)", export.status_code == 200 and row is not None
          and row["question"] == XR_QUESTION and row["expected_file"] == XR_FILE and len(row["contexts"]) > 0
          and "attachment" in export.headers.get("content-disposition", ""),
          f"{len(rows)} rows; keys={sorted(row)[:6]}…" if row else "")  # fmt: skip
    detail = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()
    check("reading the conversation returns the message's feedback", detail["messages"][-1]["feedback"]["rating"] == "down")
    traces = (await get(client, "/api/traces", feedback="down", conversation_id=c["conversation_id"])).json()
    check("linked to the trace (traces?feedback=down)", traces["total"] == 1 and traces["items"][0]["id"] == trace_id
          and traces["items"][0]["feedback"] == "down")  # fmt: skip
    trace = (await get(client, f"/api/traces/{trace_id}")).json()
    check("feedback in the trace detail", (trace.get("feedback") or {}).get("reason") == "wrong_info")
    stats = (await get(client, "/api/stats")).json()
    check("feedback is counted in the statistics", stats["feedback"]["down"] >= 1
          and any(x["reason"] == "wrong_info" for x in stats["feedback"]["down_reasons"]))  # fmt: skip
    r = await client.delete(f"/api/messages/{message_id}/feedback")
    check("feedback deletion", r.status_code == 204
          and (await get(client, f"/api/messages/{message_id}/feedback")).status_code == 404)  # fmt: skip


async def step_stats_traces(client: httpx.AsyncClient, started_at: str) -> None:
    section("10) Statistics, trace filters and replay")
    stats = (await get(client, "/api/stats", days=7)).json()
    print(f"  counts: {stats['counts']}")
    print(f"  today: {stats['questions_per_day'][-1]}  not found: {stats['no_answer']}")
    print("  latency p50/p95 (ms): " + ", ".join(
        f"{k}={v['p50']:.0f}/{v['p95']:.0f}" for k, v in stats["latency_ms"].items()))  # fmt: skip
    print(f"  models: {[(m['model'], m['requests']) for m in stats['models']]}")
    print(f"  most cited: {[(d['filename'], d['citations']) for d in stats['top_documents'][:3]]}")
    check("counts: documents, chunks, conversations, messages", all(stats["counts"][k] > 0 for k in
          ("documents", "chunks", "conversations", "messages")))  # fmt: skip
    check("questions per day (7 days, today > 0)", len(stats["questions_per_day"]) == 7
          and stats["questions_per_day"][-1]["questions"] > 0)  # fmt: skip
    check("stage latencies p50/p95", {"search", "first_token", "llm", "total"} <= set(stats["latency_ms"])
          and all(v["p50"] <= v["p95"] for v in stats["latency_ms"].values()))  # fmt: skip
    check("usage per model", any(m["requests"] > 0 for m in stats["models"]))
    check("feedback rate fields", {"up", "down", "rate", "satisfaction"} <= set(stats["feedback"]))
    check("most cited documents", len(stats["top_documents"]) > 0
          and stats["top_documents"][0]["citations"] > 0 and stats["top_documents"][0]["filename"])  # fmt: skip
    check("'not found' rate", stats["no_answer"]["count"] >= 2 and 0 < stats["no_answer"]["rate"] <= 1)

    base = {"date_from": started_at, "limit": 100}
    everything = (await get(client, "/api/traces", **base)).json()
    errors = (await get(client, "/api/traces", has_error="true", **base)).json()
    check("filter: error", errors["total"] >= 1 and all(t["error"] for t in errors["items"]),
          f"{errors['total']}/{everything['total']} traces have an error")  # fmt: skip
    slow = (await get(client, "/api/traces", min_total_ms=1000, **base)).json()
    fast = (await get(client, "/api/traces", max_total_ms=1000, **base)).json()
    check("filter: duration threshold", all(t["timings"]["total_ms"] >= 1000 for t in slow["items"])
          and all(t["timings"]["total_ms"] <= 1000 for t in fast["items"])
          and slow["total"] > 0, f"≥1s: {slow['total']}, ≤1s: {fast['total']}")  # fmt: skip
    model = (await get(client, "/api/traces", model="olmayan-model:1b", **base)).json()
    check("filter: model", model["total"] >= 1 and all(t["model"] == "olmayan-model:1b" for t in model["items"]))
    future = (await get(client, "/api/traces", date_from="2999-01-01T00:00:00Z")).json()
    check("filter: date", future["total"] == 0 and everything["total"] > 10)
    none = (await get(client, "/api/traces", no_answer="true", **base)).json()
    check("filter: not found", none["total"] >= 2 and all(t["no_answer"] for t in none["items"]))
    names = (await get(client, "/api/traces/models")).json()
    check("model names in the traces", any(row["model"] for row in names))

    source = next(t for t in everything["items"] if t["question"] == XR_QUESTION and not t["error"]
                  and t["conversation_id"])  # fmt: skip
    r = await client.post(f"/api/traces/{source['id']}/replay", json={})
    same = r.json()
    replay_traces.add(same.get("trace_id"))
    check("replay (same options): an answer and a new trace", r.status_code == 200 and bool(same["answer"])
          and same["replay_of"] == source["id"] and same["options"]["mode"] == source["options"]["mode"]
          and same["message_id"] is None, one_line(same["answer"], 90))  # fmt: skip
    r = await client.post(f"/api/traces/{source['id']}/replay", json={
        "options": {"mode": "keyword", "top_k": 2}, "generation": {"template": "concise", "max_tokens": 60}})  # fmt: skip
    changed = r.json()
    replay_traces.add(changed.get("trace_id"))
    check("replay (changed options)", changed["options"]["mode"] == "keyword" and len(changed["sources"]) <= 2
          and changed["trace_id"] != source["id"], one_line(changed["answer"], 90))  # fmt: skip
    replayed = (await get(client, f"/api/traces/{changed['trace_id']}")).json()
    check("replay trace: replay_of is set, not tied to a conversation", replayed["extra"]["replay_of"] == source["id"]
          and replayed["conversation_id"] is None and "embed_ms" not in replayed["timings"])  # fmt: skip
    s = await stream(client, f"/api/traces/{source['id']}/replay", {"stream": True, "generation": SHORT})
    check("replay as a stream (without meta)", s["types"] == ["sources", "token", "done"])
    replay_traces.add((s["done"] or {}).get("trace_id"))
    count = (await get(client, f"/api/conversations/{source['conversation_id']}")).json()["messages"]
    check("replay did not add a message to the conversation", len(count) == 2)


async def step_robustness(client: httpx.AsyncClient) -> None:
    section("11) Robustness: queue and timeout")
    await client.put("/api/settings", json={"server": {"max_concurrent_generations": 1}})
    gen = {"max_tokens": 120}
    first, second = await asyncio.gather(
        chat(client, "İade süresi kaç gündür?", generation=gen),
        chat(client, "Garanti süresi ne kadardır?", generation=gen),
    )
    queued = [c for c in (first, second) if c["queue"]]
    print(f"  event orders: {first['types']} | {second['types']}\n  queue event: {queued[0]['queue'] if queued else None}")
    check("concurrent generation limit: the second request got queue information", len(queued) == 1
          and queued[0]["queue"]["position"] == 1 and queued[0]["queue"]["limit"] == 1
          and queued[0]["types"] == ["meta", "sources", "queue", "token", "done"])  # fmt: skip
    check("the queued request also completed", all(c["answer"] and not c["error"] for c in (first, second)))
    if queued and queued[0]["done"]["trace_id"]:
        trace = (await get(client, f"/api/traces/{queued[0]['done']['trace_id']}")).json()
        check("the waiting time was written to the trace (queue_ms)", trace["timings"].get("queue_ms", 0) > 0,
              f"queue_ms={trace['timings'].get('queue_ms')}")  # fmt: skip

    await client.put("/api/settings", json={"server": {"max_concurrent_generations": 2, "generation_timeout_s": 1}})
    c = await chat(client, "İade, garanti ve kargo koşullarını tüm ayrıntılarıyla, uzun uzun açıkla.",
                   options={"top_k": 8}, generation={"template": "detailed"})  # fmt: skip
    print(f"  timeout: {c['types']} ({c['seconds']:.1f}s) error={one_line((c['error'] or {}).get('message', ''), 90)}")
    check("a long generation times out (error code=timeout, then done)", c["error"] is not None
          and c["error"].get("code") == "timeout" and c["types"][-1] == "done" and c["seconds"] < 5)  # fmt: skip
    if c["answer"]:
        saved = (await get(client, f"/api/conversations/{c['conversation_id']}")).json()["messages"][-1]
        check("on timeout the partial answer was saved with the flag", saved["role"] == "assistant"
              and saved["meta"].get("interrupted") == "timeout" and c["done"]["interrupted"] == "timeout")  # fmt: skip
    await client.post("/api/settings/reset", json={"section": "server"})
    queue = (await get(client, "/api/models")).json()["generation_queue"]
    check("the slot is free after the timeout", queue["active"] == 0 and queue["waiting"] == 0, str(queue))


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
    print(f"Target: {API}")
    async with httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(600, connect=10)) as client:
        health = (await client.get("/api/health")).json()
        if not (health.get("embed_ready") and health.get("llm_ready")) or health.get("router_errors"):
            print(f"Service is not ready: {health}")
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
            section("Cleanup")
            await restore_settings(client, original)
            removed = await cleanup(client)
            after = len((await client.get("/api/conversations", params={"archived": "all"})).json())
            restored = (await client.get("/api/settings")).json()["overrides"]
            check("test conversations were deleted", removed == len(created),
                  f"{removed}/{len(created)} deleted; conversation count {before} → {after}")  # fmt: skip
            check("settings are back to their initial state", restored == original, str(restored))

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    for name in failed:
        print(f"  FAIL: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main()))
