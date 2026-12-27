"""Ollama client: embedding, chat (single response and streaming), model status and model management.

Errors are `OllamaError` and its subclasses; each one's `code` field is carried into the stream's `error` event:
- `OllamaUnavailable` (`ollama_unreachable`): could not connect to the service, or the connection dropped.
- `ModelNotFound` (`model_not_found`): the requested model has not been pulled in Ollama.
- `OllamaTimeout` (`timeout`): Ollama did not answer in time.
"""

import asyncio
import json
import os
from collections import deque
from collections.abc import AsyncIterator

import httpx

from ..config import settings


class OllamaError(RuntimeError):
    code = "ollama_error"


class OllamaUnavailable(OllamaError):
    code = "ollama_unreachable"


class ModelNotFound(OllamaError):
    code = "model_not_found"


class OllamaTimeout(OllamaError):
    code = "timeout"


client = httpx.AsyncClient(
    base_url=settings.ollama_url,
    timeout=httpx.Timeout(600, connect=10),
)

EMBED_BATCH = 16

# GPU memory (GB); for the "does it fit on the card" estimate in the model list. Informational only.
GPU_VRAM_GB = float(os.environ.get("GPU_VRAM_GB", "12"))
# Rough VRAM estimate for a model that is pulled but not loaded: file size + an allowance for context and cache.
VRAM_OVERHEAD = 1.2


def error_code(exc: BaseException) -> str:
    """The `code` field of the stream's `error` event."""
    if isinstance(exc, OllamaError):
        return exc.code
    if isinstance(exc, TimeoutError):
        return "timeout"
    return "internal_error"


def _unavailable(exc: httpx.HTTPError) -> OllamaError:
    if isinstance(exc, httpx.TimeoutException) and not isinstance(exc, httpx.ConnectTimeout):
        return OllamaTimeout(f"Ollama did not respond in time ({type(exc).__name__}).")
    detail = str(exc) or type(exc).__name__
    return OllamaUnavailable(
        f"Cannot reach the Ollama service ({settings.ollama_url}): {detail}. "
        "Check that the service is running: docker compose ps ollama"
    )


def _raise(response: httpx.Response, body: bytes | str, model: str | None = None) -> None:
    text = body.decode("utf-8", "replace") if isinstance(body, bytes) else body
    try:
        text = json.loads(text).get("error", text)
    except (ValueError, AttributeError):
        pass
    if response.status_code == 404 and "not found" in str(text).lower():
        name = model or "?"
        raise ModelNotFound(
            f'Model "{name}" was not found in Ollama. Download it first (POST /api/models/pull) '
            "or choose another model."
        )
    raise OllamaError(f"Ollama {response.status_code}: {text}")


async def _post(path: str, payload: dict, model: str | None = None, **kwargs) -> httpx.Response:
    try:
        r = await client.post(path, json=payload, **kwargs)
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc
    if r.status_code != 200:
        _raise(r, r.text, model)
    return r


async def embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start : start + EMBED_BATCH]
        r = await _post("/api/embed", {"model": settings.embed_model, "input": batch}, settings.embed_model)
        embeddings = r.json()["embeddings"]
        if len(embeddings) != len(batch):
            raise OllamaError("The number of embeddings does not match the number of texts sent")
        out.extend(embeddings)
    if out and len(out[0]) != settings.embed_dim:
        raise OllamaError(
            f"{settings.embed_model} produces {len(out[0])}-dimensional vectors, "
            f"but EMBED_DIM={settings.embed_dim}. Fix the .env file and reset the database."
        )
    return out


def _chat_payload(
    messages: list[dict],
    stream: bool,
    temperature: float,
    model: str | None,
    *,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    extra_options: dict | None = None,
) -> dict:
    options: dict = {"temperature": temperature, "num_ctx": num_ctx or settings.llm_num_ctx}
    if num_predict:
        options["num_predict"] = num_predict
    for key, value in (extra_options or {}).items():
        if value is not None:
            options[key] = value
    return {
        "model": model or settings.llm_model,
        "messages": messages,
        "stream": stream,
        "options": options,
    }


async def chat(
    messages: list[dict],
    temperature: float = 0.0,
    model: str | None = None,
    *,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    extra_options: dict | None = None,
    timeout: float | None = None,
) -> str:
    payload = _chat_payload(
        messages, False, temperature, model, num_ctx=num_ctx, num_predict=num_predict, extra_options=extra_options
    )
    kwargs = {"timeout": httpx.Timeout(timeout, connect=10)} if timeout else {}
    r = await _post("/api/chat", payload, payload["model"], **kwargs)
    return r.json()["message"]["content"]


async def chat_stream(
    messages: list[dict],
    temperature: float = 0.2,
    model: str | None = None,
    *,
    num_ctx: int | None = None,
    num_predict: int | None = None,
    extra_options: dict | None = None,
    usage: dict | None = None,
) -> AsyncIterator[str]:
    """Yields the answer piece by piece. If `usage` is given, the counters from Ollama's last line are written into it
    (`prompt_tokens`, `completion_tokens`, `done_reason`)."""
    payload = _chat_payload(
        messages, True, temperature, model, num_ctx=num_ctx, num_predict=num_predict, extra_options=extra_options
    )
    try:
        async with client.stream("POST", "/api/chat", json=payload) as r:
            if r.status_code != 200:
                _raise(r, await r.aread(), payload["model"])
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
                    if usage is not None:
                        usage["prompt_tokens"] = data.get("prompt_eval_count")
                        usage["completion_tokens"] = data.get("eval_count")
                        usage["done_reason"] = data.get("done_reason")
                    break
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc


def _normalize(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def same_model(a: str | None, b: str | None) -> bool:
    return bool(a) and bool(b) and _normalize(a) == _normalize(b)


async def model_status() -> dict:
    """Are the required models pulled? The warning banner in the UI uses this."""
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


# ---------------------------------------------------------------- model management

# /api/show responses; the key is (name, digest), so it refreshes by itself when the model is pulled again.
_show_cache: dict[tuple[str, str], dict] = {}


async def _get(path: str, timeout: float = 10) -> dict:
    try:
        r = await client.get(path, timeout=timeout)
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc
    if r.status_code != 200:
        _raise(r, r.text)
    return r.json()


async def show_model(name: str, digest: str = "") -> dict:
    key = (name, digest)
    if key not in _show_cache:
        r = await _post("/api/show", {"model": name}, name, timeout=15)
        _show_cache[key] = r.json()
    return _show_cache[key]


def describe_model(tag: dict, show: dict | None, running: dict | None) -> dict:
    """Model summary sent to the UI, built from Ollama's /api/tags, /api/show and /api/ps records (pure function)."""
    details = tag.get("details") or {}
    info = (show or {}).get("model_info") or {}
    capabilities = list((show or {}).get("capabilities") or [])
    context_length = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    embedding_length = next((v for k, v in info.items() if k.endswith(".embedding_length")), None)
    family = details.get("family") or info.get("general.architecture")
    if capabilities:
        is_embedding = "embedding" in capabilities and "completion" not in capabilities
    else:
        # Old Ollama versions give no capability list: guess from the family.
        is_embedding = "bert" in (family or "").lower() or "embed" in tag["name"].lower()
    size = tag.get("size") or 0
    loaded = running is not None
    vram = (running or {}).get("size_vram") if loaded else round(size * VRAM_OVERHEAD)
    return {
        "name": tag["name"],
        "kind": "embedding" if is_embedding else "chat",
        "size_bytes": size,
        "family": family,
        "parameter_size": details.get("parameter_size"),
        "quantization": details.get("quantization_level"),
        "context_length": context_length,
        "embedding_length": embedding_length,
        "capabilities": capabilities,
        "modified_at": tag.get("modified_at"),
        "digest": (tag.get("digest") or "")[:12],
        "loaded": loaded,
        # If loaded, the real value reported by Ollama; otherwise a rough estimate from the file size.
        "vram_bytes": vram,
        "vram_estimated": not loaded,
        "loaded_context_length": (running or {}).get("context_length"),
        "expires_at": (running or {}).get("expires_at"),
        "fits_gpu": vram <= GPU_VRAM_GB * 1024**3,
    }


async def list_models() -> list[dict]:
    """Pulled models; sorted by name."""
    tags = (await _get("/api/tags")).get("models", [])
    running = {m["name"]: m for m in (await _get("/api/ps")).get("models", [])}

    async def one(tag: dict) -> dict:
        try:
            show = await show_model(tag["name"], tag.get("digest") or "")
        except OllamaError:
            show = None
        return describe_model(tag, show, running.get(tag["name"]))

    return sorted(await asyncio.gather(*(one(tag) for tag in tags)), key=lambda m: m["name"])


async def find_model(name: str) -> dict | None:
    return next((m for m in await list_models() if same_model(m["name"], name)), None)


async def pull_stream(name: str) -> AsyncIterator[dict]:
    """Pulls the model; yields Ollama's progress lines as `{status, digest, total, completed}`."""
    try:
        async with client.stream(
            "POST", "/api/pull", json={"model": name, "stream": True}, timeout=httpx.Timeout(None, connect=10)
        ) as r:
            if r.status_code != 200:
                _raise(r, await r.aread(), name)
            async for line in r.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    message = str(data["error"])
                    if "not found" in message.lower() or "manifest" in message.lower():
                        raise ModelNotFound(f'"{name}" was not found in the Ollama library: {message}')
                    raise OllamaError(message)
                yield data
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc


async def delete_model(name: str) -> None:
    try:
        r = await client.request("DELETE", "/api/delete", json={"model": name}, timeout=30)
    except httpx.HTTPError as exc:
        raise _unavailable(exc) from exc
    if r.status_code != 200:
        _raise(r, r.text, name)
    for key in [k for k in _show_cache if k[0] == name]:
        del _show_cache[key]


# ---------------------------------------------------------------- concurrent generation limit


class GenerationLimiter:
    """Limits the number of answer generations running at once; the rest wait in arrival order.

    The limit is passed on every entry (read from the runtime setting), so it changes without a restart.

        ticket = limiter.enter(limit)
        if ticket.position:          # 0: starts right away; n: n-th in the queue
            ...report the queue info...
        await ticket.wait()
        try: ...generate...
        finally: ticket.release()
    """

    def __init__(self) -> None:
        self.active = 0
        self.limit = 1
        self._waiters: deque[asyncio.Future] = deque()

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    def snapshot(self) -> dict:
        return {"active": self.active, "waiting": self.waiting, "limit": self.limit}

    def enter(self, limit: int) -> "Ticket":
        self.limit = max(1, limit)
        if self.active < self.limit and not self._waiters:
            self.active += 1
            return Ticket(self, None, 0)
        future = asyncio.get_running_loop().create_future()
        self._waiters.append(future)
        return Ticket(self, future, len(self._waiters))

    def _wake(self) -> None:
        while self._waiters and self.active < self.limit:
            future = self._waiters.popleft()
            if not future.done():
                self.active += 1
                future.set_result(None)

    def _release(self) -> None:
        self.active -= 1
        self._wake()


class Ticket:
    def __init__(self, limiter: GenerationLimiter, future: asyncio.Future | None, position: int) -> None:
        self._limiter = limiter
        self._future = future
        self.position = position
        self._held = future is None
        self._released = False

    async def wait(self) -> None:
        if self._future is None:
            return
        try:
            await self._future
            self._held = True
        except asyncio.CancelledError:
            if self._future.done() and not self._future.cancelled():
                # Our turn came right at the moment of cancellation: give the slot back.
                self._held = True
                self.release()
            else:
                self._future.cancel()
                try:
                    self._limiter._waiters.remove(self._future)
                except ValueError:
                    pass
            raise

    def release(self) -> None:
        if self._held and not self._released:
            self._released = True
            self._limiter._release()
        elif not self._held and self._future is not None and not self._future.done():
            # Given up without ever waiting.
            self._future.cancel()
            try:
                self._limiter._waiters.remove(self._future)
            except ValueError:
                pass


limiter = GenerationLimiter()
