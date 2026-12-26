import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import db, ollama, retrieval
from .config import settings
from .ingest import ingest_document
from .parsing import SUPPORTED_EXTENSIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ragllm")

UPLOAD_DIR = Path(settings.upload_dir)
HISTORY_MESSAGES = 6
SNIPPET_CHARS = 400

SYSTEM_PROMPT = """Sen, kullanıcının yüklediği belgelere dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
- Yalnızca "Bağlam" bölümündeki bilgileri kullan; kendi genel bilgini ekleme.
- Cevap bağlamda yoksa bunu açıkça söyle (örneğin "Bu bilgi yüklenen belgelerde bulunmuyor."); tahmin yürütme.
- Kullandığın her bilginin ardından kaynağın numarasını köşeli parantezle yaz: [1], [2].
- Kullanıcı hangi dilde sorduysa o dilde cevap ver.
- Kısa ve net ol."""

REWRITE_PROMPT = """Aşağıda bir konuşma ve kullanıcının son sorusu var. Son soruyu, önceki mesajlar \
okunmadan da anlaşılacak tek bir arama sorgusu olarak yeniden yaz. Sorunun dilini koru. \
Yalnızca sorguyu yaz; açıklama ekleme."""


@asynccontextmanager
async def lifespan(_: FastAPI):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    await db.init()
    yield
    await ollama.client.aclose()
    await db.close()


app = FastAPI(title="RagLLM", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- durum


@app.get("/api/health")
async def health():
    models = await ollama.model_status()
    return {
        "status": "ok",
        "embed_model": settings.embed_model,
        "llm_model": settings.llm_model,
        **models,
    }


# ---------------------------------------------------------------- belgeler


@app.get("/api/documents")
async def list_documents():
    return await db.fetch_all(
        "SELECT id, filename, size_bytes, status, error, page_count, chunk_count, used_ocr, created_at "
        "FROM documents ORDER BY created_at DESC"
    )


@app.post("/api/documents", status_code=202)
async def upload_documents(background: BackgroundTasks, files: list[UploadFile] = File(...)):
    limit = settings.max_upload_mb * 1024 * 1024
    created = []
    for upload in files:
        filename = Path(upload.filename or "dosya").name
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(400, f"Desteklenmeyen dosya türü: {filename}")

        document_id = uuid4()
        path = UPLOAD_DIR / f"{document_id}{ext}"
        size = 0
        with path.open("wb") as out:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    path.unlink(missing_ok=True)
                    raise HTTPException(413, f"{filename} {settings.max_upload_mb} MB sınırını aşıyor")
                out.write(chunk)

        row = await db.fetch_one(
            "INSERT INTO documents (id, filename, stored_path, size_bytes) VALUES (%s, %s, %s, %s) "
            "RETURNING id, filename, size_bytes, status, error, page_count, chunk_count, used_ocr, created_at",
            (document_id, filename, str(path), size),
        )
        background.add_task(ingest_document, document_id, path)
        created.append(row)
    return created


@app.delete("/api/documents/{document_id}", status_code=204)
async def delete_document(document_id: UUID):
    row = await db.fetch_one(
        "DELETE FROM documents WHERE id = %s RETURNING stored_path", (document_id,)
    )
    if row is None:
        raise HTTPException(404, "Belge bulunamadı")
    Path(row["stored_path"]).unlink(missing_ok=True)


# ---------------------------------------------------------------- arama (hata ayıklama ve değerlendirme için)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


@app.post("/api/search")
async def search(body: SearchRequest):
    try:
        return await retrieval.search(body.query, body.top_k)
    except ollama.OllamaError as exc:
        raise HTTPException(503, str(exc)) from exc


# ---------------------------------------------------------------- sohbetler


@app.get("/api/conversations")
async def list_conversations():
    return await db.fetch_all(
        "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
    )


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: UUID):
    conversation = await db.fetch_one(
        "SELECT id, title, created_at, updated_at FROM conversations WHERE id = %s",
        (conversation_id,),
    )
    if conversation is None:
        raise HTTPException(404, "Sohbet bulunamadı")
    conversation["messages"] = await db.fetch_all(
        "SELECT id, role, content, sources, created_at FROM messages "
        "WHERE conversation_id = %s ORDER BY id",
        (conversation_id,),
    )
    return conversation


@app.delete("/api/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: UUID):
    deleted = await db.execute("DELETE FROM conversations WHERE id = %s", (conversation_id,))
    if not deleted:
        raise HTTPException(404, "Sohbet bulunamadı")


# ---------------------------------------------------------------- soru-cevap


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: UUID | None = None


def _event(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str) + "\n"


async def _standalone_query(history: list[dict], message: str) -> str:
    """Takip sorularını ("peki ya o?") aramada işe yarayacak bağımsız bir sorguya çevirir."""
    if not history:
        return message
    transcript = "\n".join(
        f"{'Kullanıcı' if m['role'] == 'user' else 'Asistan'}: {m['content'][:500]}" for m in history
    )
    try:
        rewritten = await ollama.chat(
            [
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"Konuşma:\n{transcript}\n\nSon soru: {message}"},
            ]
        )
    except ollama.OllamaError:
        log.warning("Sorgu yeniden yazılamadı, özgün soru kullanılıyor", exc_info=True)
        return message
    rewritten = rewritten.strip().strip('"').strip()
    return rewritten if 0 < len(rewritten) <= 500 else message


def _build_messages(history: list[dict], message: str, hits: list[dict]) -> list[dict]:
    if hits:
        blocks = []
        for n, hit in enumerate(hits, start=1):
            where = hit["filename"] + (f", sayfa {hit['page']}" if hit["page"] else "")
            blocks.append(f"[{n}] ({where})\n{hit['content']}")
        context = "\n\n".join(blocks)
    else:
        context = "(Belgelerde bu soruyla ilgili hiçbir parça bulunamadı.)"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]
    # Dil hatırlatması soruya bitişik durur: sistem istemi ve bağlam Türkçe olunca küçük model
    # İngilizce soruya da Türkçe cevap veriyordu.
    messages.append(
        {
            "role": "user",
            "content": f"Bağlam:\n{context}\n\nSoru: {message}\n\n"
            "(Cevabı sorunun yazıldığı dilde ver. Answer in the same language as the question.)",
        }
    )
    return messages


async def _save_answer(conversation_id: UUID, answer: str, sources: list[dict]) -> None:
    await db.execute(
        "INSERT INTO messages (conversation_id, role, content, sources) VALUES (%s, 'assistant', %s, %s::jsonb)",
        (conversation_id, answer, json.dumps(sources, ensure_ascii=False, default=str)),
    )
    await db.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))


@app.post("/api/chat")
async def chat(body: ChatRequest):
    message = body.message.strip()
    if not message:
        raise HTTPException(400, "Mesaj boş olamaz")

    if body.conversation_id is None:
        title = message if len(message) <= 60 else message[:57].rstrip() + "..."
        row = await db.fetch_one("INSERT INTO conversations (title) VALUES (%s) RETURNING id", (title,))
        conversation_id = row["id"]
        history: list[dict] = []
    else:
        conversation_id = body.conversation_id
        if not await db.fetch_one("SELECT 1 FROM conversations WHERE id = %s", (conversation_id,)):
            raise HTTPException(404, "Sohbet bulunamadı")
        recent = await db.fetch_all(
            "SELECT role, content FROM messages WHERE conversation_id = %s ORDER BY id DESC LIMIT %s",
            (conversation_id, HISTORY_MESSAGES),
        )
        history = list(reversed(recent))

    await db.execute(
        "INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s)",
        (conversation_id, message),
    )

    async def stream():
        yield _event({"type": "meta", "conversation_id": conversation_id})
        answer = ""
        sources: list[dict] = []
        try:
            query = await _standalone_query(history, message)
            hits = await retrieval.search(query)
            sources = [
                {
                    "n": n,
                    "document_id": hit["document_id"],
                    "filename": hit["filename"],
                    "page": hit["page"],
                    "snippet": hit["content"][:SNIPPET_CHARS],
                    "score": round(hit["score"], 4),
                }
                for n, hit in enumerate(hits, start=1)
            ]
            yield _event({"type": "sources", "sources": sources, "query": query})

            async for token in ollama.chat_stream(_build_messages(history, message, hits)):
                answer += token
                yield _event({"type": "token", "text": token})
        except Exception as exc:  # noqa: BLE001 - hata akışın içinde kullanıcıya iletilir
            log.exception("Cevap üretilemedi")
            yield _event({"type": "error", "message": str(exc)})

        if answer:
            await _save_answer(conversation_id, answer, sources)
        yield _event({"type": "done"})

    return StreamingResponse(stream(), media_type="application/x-ndjson")
