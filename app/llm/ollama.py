"""Ollama istemcisi: embedding, sohbet (tek parça ve akış) ve model durumu."""

import json
from collections.abc import AsyncIterator

import httpx

from ..config import settings


class OllamaError(RuntimeError):
    pass


client = httpx.AsyncClient(
    base_url=settings.ollama_url,
    timeout=httpx.Timeout(600, connect=10),
)

EMBED_BATCH = 16


def _raise(response: httpx.Response, body: bytes | str) -> None:
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    try:
        text = json.loads(text).get("error", text)
    except (ValueError, AttributeError):
        pass
    raise OllamaError(f"Ollama {response.status_code}: {text}")


async def embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        r = await client.post("/api/embed", json={"model": settings.embed_model, "input": batch})
        if r.status_code != 200:
            _raise(r, r.text)
        embeddings = r.json()["embeddings"]
        if len(embeddings) != len(batch):
            raise OllamaError("Embedding sayısı gönderilen metin sayısıyla eşleşmiyor")
        out.extend(embeddings)
    if out and len(out[0]) != settings.embed_dim:
        raise OllamaError(
            f"{settings.embed_model} {len(out[0])} boyutlu vektör üretiyor, "
            f"ancak EMBED_DIM={settings.embed_dim}. .env dosyasını düzeltip veritabanını sıfırlayın."
        )
    return out


def _chat_payload(messages: list[dict], stream: bool, temperature: float, model: str | None) -> dict:
    return {
        "model": model or settings.llm_model,
        "messages": messages,
        "stream": stream,
        "options": {"temperature": temperature, "num_ctx": settings.llm_num_ctx},
    }


async def chat(messages: list[dict], temperature: float = 0.0, model: str | None = None) -> str:
    r = await client.post("/api/chat", json=_chat_payload(messages, False, temperature, model))
    if r.status_code != 200:
        _raise(r, r.text)
    return r.json()["message"]["content"]


async def chat_stream(
    messages: list[dict], temperature: float = 0.2, model: str | None = None
) -> AsyncIterator[str]:
    payload = _chat_payload(messages, True, temperature, model)
    async with client.stream("POST", "/api/chat", json=payload) as r:
        if r.status_code != 200:
            _raise(r, await r.aread())
        async for line in r.aiter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("error"):
                raise OllamaError(data["error"])
            content = data.get("message", {}).get("content")
            if content:
                yield content
            if data.get("done"):
                break


def _normalize(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


async def model_status() -> dict:
    """Gerekli modeller indirilmiş mi? Arayüzdeki uyarı bandı bunu kullanır."""
    try:
        r = await client.get("/api/tags", timeout=5)
        r.raise_for_status()
        available = {m["name"] for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError) as exc:
        return {"reachable": False, "error": str(exc), "embed_ready": False, "llm_ready": False}
    return {
        "reachable": True,
        "embed_ready": _normalize(settings.embed_model) in available,
        "llm_ready": _normalize(settings.llm_model) in available,
    }
