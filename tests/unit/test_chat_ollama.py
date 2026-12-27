"""Pure parts of the Ollama client: error classes, model summary, concurrency limiter."""

import asyncio

import httpx
import pytest

from app.llm import ollama

TAG = {
    "name": "gemma3:4b", "size": 3_350_000_000, "digest": "68ceab7e468a0123456789", "modified_at": "2026-12-26",
    "details": {"family": "gemma3", "parameter_size": "3.9B", "quantization_level": "Q4_K_M"},
}  # fmt: skip
SHOW = {"capabilities": ["completion", "vision"], "model_info": {"gemma3.context_length": 131072}}


def test_describe_chat_model_not_loaded_estimates_vram_from_size():
    model = ollama.describe_model(TAG, SHOW, None)
    assert model["kind"] == "chat" and model["family"] == "gemma3" and model["context_length"] == 131072
    assert model["loaded"] is False and model["vram_estimated"] is True
    assert model["vram_bytes"] == round(3_350_000_000 * ollama.VRAM_OVERHEAD)
    assert model["fits_gpu"] is True and model["digest"] == "68ceab7e468a"


def test_describe_loaded_model_uses_reported_vram():
    running = {"size_vram": 5_000_000_000, "context_length": 8192, "expires_at": "2026-12-26T10:00:00Z"}
    model = ollama.describe_model(TAG, SHOW, running)
    assert model["loaded"] is True and model["vram_estimated"] is False
    assert model["vram_bytes"] == 5_000_000_000 and model["loaded_context_length"] == 8192


def test_describe_embedding_model_by_capability_and_by_family():
    tag = {"name": "bge-m3:latest", "size": 1_157_000_000, "details": {"family": "bert"}}
    show = {"capabilities": ["embedding"], "model_info": {"bert.context_length": 8192, "bert.embedding_length": 1024}}
    model = ollama.describe_model(tag, show, None)
    assert model["kind"] == "embedding" and model["embedding_length"] == 1024
    # Without a capability list, it is guessed from the family.
    assert ollama.describe_model(tag, None, None)["kind"] == "embedding"
    assert ollama.describe_model(TAG, None, None)["kind"] == "chat"


def test_model_too_large_for_gpu_is_flagged():
    big = {**TAG, "name": "buyuk:70b", "size": 40 * 1024**3}
    assert ollama.describe_model(big, SHOW, None)["fits_gpu"] is False


def test_same_model_normalizes_latest_tag():
    assert ollama.same_model("bge-m3", "bge-m3:latest")
    assert not ollama.same_model("gemma3:4b", "gemma3:12b")
    assert not ollama.same_model(None, "gemma3:4b")


def test_missing_model_raises_model_not_found_with_name():
    response = httpx.Response(404, json={"error": 'model "yok:1b" not found, try pulling it first'})
    with pytest.raises(ollama.ModelNotFound) as info:
        ollama._raise(response, response.text, "yok:1b")
    assert '"yok:1b"' in str(info.value) and info.value.code == "model_not_found"
    assert isinstance(info.value, ollama.OllamaError)


def test_other_http_errors_stay_generic():
    response = httpx.Response(500, json={"error": "bozuk"})
    with pytest.raises(ollama.OllamaError) as info:
        ollama._raise(response, response.text, "gemma3:4b")
    assert str(info.value) == "Ollama 500: bozuk" and info.value.code == "ollama_error"


def test_connection_errors_map_to_unavailable_and_read_timeout_to_timeout():
    unavailable = ollama._unavailable(httpx.ConnectError("All connection attempts failed"))
    assert isinstance(unavailable, ollama.OllamaUnavailable) and "Cannot reach the Ollama service" in str(unavailable)
    assert isinstance(ollama._unavailable(httpx.ConnectTimeout("")), ollama.OllamaUnavailable)
    assert isinstance(ollama._unavailable(httpx.ReadTimeout("")), ollama.OllamaTimeout)
    assert ollama.error_code(unavailable) == "ollama_unreachable"
    assert ollama.error_code(TimeoutError()) == "timeout"
    assert ollama.error_code(ValueError("x")) == "internal_error"


def test_chat_payload_adds_only_given_options():
    payload = ollama._chat_payload([{"role": "user", "content": "x"}], True, 0.2, None)
    assert set(payload["options"]) == {"temperature", "num_ctx"}
    payload = ollama._chat_payload(
        [], False, 0.0, "m", num_ctx=4096, num_predict=50, extra_options={"seed": 3, "top_p": None}
    )
    assert payload["model"] == "m"
    assert payload["options"] == {"temperature": 0.0, "num_ctx": 4096, "num_predict": 50, "seed": 3}


def test_limiter_runs_up_to_limit_and_queues_the_rest_in_order():
    async def go():
        limiter = ollama.GenerationLimiter()
        first, second, third, fourth = (limiter.enter(2) for _ in range(4))
        assert (first.position, second.position, third.position, fourth.position) == (0, 0, 1, 2)
        assert limiter.snapshot() == {"active": 2, "waiting": 2, "limit": 2}
        order = []

        async def wait(name, ticket):
            await ticket.wait()
            order.append(name)

        tasks = [asyncio.create_task(wait("third", third)), asyncio.create_task(wait("fourth", fourth))]
        await asyncio.sleep(0)
        assert order == []
        first.release()
        await asyncio.sleep(0)
        assert order == ["third"] and limiter.snapshot() == {"active": 2, "waiting": 1, "limit": 2}
        first.release()  # releasing a second time does not corrupt the counter
        second.release()
        await asyncio.gather(*tasks)
        assert order == ["third", "fourth"]
        third.release()
        fourth.release()
        return limiter.snapshot()

    assert asyncio.run(go()) == {"active": 0, "waiting": 0, "limit": 2}


def test_limiter_cancelled_waiter_leaves_the_queue():
    async def go():
        limiter = ollama.GenerationLimiter()
        holder = limiter.enter(1)
        waiting = limiter.enter(1)
        task = asyncio.create_task(waiting.wait())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert limiter.snapshot() == {"active": 1, "waiting": 0, "limit": 1}
        holder.release()
        # The waiter that gave up must not have consumed the slot.
        return limiter.enter(1).position, limiter.snapshot()

    assert asyncio.run(go()) == (0, {"active": 1, "waiting": 0, "limit": 1})


def test_limiter_raising_the_limit_applies_to_next_entry():
    async def go():
        limiter = ollama.GenerationLimiter()
        limiter.enter(1)
        assert limiter.enter(1).position == 1
        limiter._waiters.clear()
        return limiter.enter(3).position

    assert asyncio.run(go()) == 0
