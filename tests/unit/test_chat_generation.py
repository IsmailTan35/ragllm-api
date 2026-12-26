"""Answer generation run: event order, the "not found" shortcut, error codes, timeout, queue.

The LLM and search are replaced with fake functions; no database needed.
"""

import asyncio

import pytest

from app.llm import ollama
from app.rag import generation, pipeline, prompts
from app.rag.generation import GenerationOptions, GenerationRun

HITS = [
    {"id": 1, "document_id": "d1", "filename": "xr-2040.md", "page": None, "score": 0.03, "vector_score": 0.71,
     "content": "Varsayılan ölçüm aralığında pil ömrü yaklaşık 14 aydır. Aralık 1 dakikaya inerse 4 aya düşer."},
    {"id": 2, "document_id": "d2", "filename": "sss.txt", "page": 2, "score": 0.02, "vector_score": 0.42,
     "content": "Cihaz 2 adet AA pille çalışır."},
]  # fmt: skip


@pytest.fixture
def fake(monkeypatch):
    """Fakes search and the LLM stream; `state` sets the answer pieces and the behavior."""
    state = {"hits": HITS, "tokens": ["Pil ömrü ", "14 aydır ", "[1]."], "delay": 0.0, "error": None, "calls": []}

    async def run_retrieval(ctx):
        ctx.hits = [dict(hit) for hit in state["hits"]]
        ctx.trace.set_hits(ctx.hits)

    async def chat_stream(messages, temperature=0.2, model=None, **kwargs):
        state["calls"].append({"messages": messages, "model": model, **kwargs})
        if state["error"]:
            raise state["error"]
        for token in state["tokens"]:
            if state["delay"]:
                await asyncio.sleep(state["delay"])
            yield token
        if kwargs.get("usage") is not None:
            kwargs["usage"].update(prompt_tokens=100, completion_tokens=len(state["tokens"]))

    async def chat(messages, **kwargs):
        return "1. Pil türü nedir?\n- Ölçüm aralığı nasıl değişir?\nPil türü nedir?\n\nKısa"

    monkeypatch.setattr(pipeline, "run_retrieval", run_retrieval)
    monkeypatch.setattr(ollama, "chat_stream", chat_stream)
    monkeypatch.setattr(ollama, "chat", chat)
    monkeypatch.setattr(ollama, "limiter", ollama.GenerationLimiter())
    return state


def run_events(gen: GenerationOptions | None = None, question: str = "Pil kaç ay dayanır?", **kwargs):
    async def go():
        run = GenerationRun(pipeline.new_context(question), gen, **kwargs)
        events = [event async for event in run.events()]
        run.finalize()
        return run, events

    return asyncio.run(go())


def test_default_run_emits_sources_then_tokens_only(fake):
    run, events = run_events()
    assert [e["type"] for e in events] == ["sources", "token", "token", "token"]
    assert set(events[0]) == {"type", "sources", "query"}
    assert [s["n"] for s in events[0]["sources"]] == [1, 2]
    assert run.ctx.answer == "Pil ömrü 14 aydır [1]."
    assert run.citations == {"used": [1], "invalid": []} and run.warnings == []
    assert run.no_answer is False and run.interrupted is None
    assert [s["used"] for s in run.saved_sources()] == [True, False]
    assert run.usage == {"prompt_tokens": 100, "completion_tokens": 3}
    recorded = run.ctx.trace.extra["generation"]
    assert recorded["used_sources"] == [1] and recorded["context"]["hits_used"] == 2
    assert {"first_token_ms", "llm_ms", "total_ms"} <= set(run.ctx.trace.timings)


def test_default_prompt_is_system_prompt_with_context_and_reminders(fake):
    run_events()
    messages = fake["calls"][0]["messages"]
    assert messages[0] == {"role": "system", "content": prompts.SYSTEM_PROMPT}
    assert messages[-1]["content"].startswith("Bağlam:\n[1] (xr-2040.md)")
    assert prompts.LANGUAGE_REMINDER in messages[-1]["content"]
    assert prompts.FIDELITY_REMINDER in messages[-1]["content"]


def test_template_summary_and_model_options_reach_the_llm(fake):
    gen = GenerationOptions(template="bullets", max_tokens=200, seed=7, num_ctx=4096, fidelity_reminder=False)
    run_events(gen, summary="Kullanıcı XR-2040 hakkında sordu.")
    call = fake["calls"][0]
    system = call["messages"][0]["content"]
    assert "madde madde" in system and "Kullanıcı XR-2040 hakkında sordu." in system
    assert prompts.FIDELITY_REMINDER not in call["messages"][-1]["content"]
    assert call["num_ctx"] == 4096 and call["num_predict"] == 200
    assert call["extra_options"] == {"top_p": None, "seed": 7}


def test_custom_template_uses_user_prompt_and_falls_back_when_empty(fake):
    run_events(GenerationOptions(template="custom", custom_system_prompt="  Yalnızca evet ya da hayır de.  "))
    assert fake["calls"][0]["messages"][0]["content"] == "Yalnızca evet ya da hayır de."
    run_events(GenerationOptions(template="custom"))
    assert fake["calls"][1]["messages"][0]["content"] == prompts.SYSTEM_PROMPT


def test_wrong_number_and_invalid_citation_become_warnings_without_changing_answer(fake):
    fake["tokens"] = ["Pil ömrü yaklaşık 12 aydır [1] ", "[5]."]
    run, events = run_events()
    assert run.ctx.answer == "Pil ömrü yaklaşık 12 aydır [1] [5]."
    assert [(w["type"], w["value"]) for w in run.warnings] == [("invalid_citation", 5), ("unsupported_number", "12")]
    assert run.done_fields()["invalid_citations"] == [5]
    assert run.message_meta()["warnings"] == run.warnings


def test_checks_can_be_switched_off(fake):
    fake["tokens"] = ["12 ay [9]."]
    run, _ = run_events(GenerationOptions(numeric_check=False, verify_citations=False))
    assert run.warnings == [] and run.citations == {"used": [], "invalid": []}


def test_skip_mode_answers_without_calling_the_llm(fake):
    fake["hits"] = []
    run, events = run_events(GenerationOptions(no_answer_mode="skip"))
    assert [e["type"] for e in events] == ["sources", "token"]
    assert events[1]["text"] == prompts.NO_ANSWER_TR
    assert fake["calls"] == [] and run.no_answer is True and run.llm_skipped == "no_hits"
    assert run.ctx.trace.extra["generation"]["llm_skipped"] == "no_hits"


def test_skip_mode_threshold_and_language(fake):
    gen = GenerationOptions(no_answer_mode="skip", min_vector_score=0.9)
    run, events = run_events(gen, question="How long does the battery last?")
    assert events[-1]["text"] == prompts.NO_ANSWER_EN and run.llm_skipped == "below_threshold"
    run, events = run_events(gen.model_copy(update={"no_answer_text": "Yok."}))
    assert events[-1]["text"] == "Yok."
    # If the threshold is exceeded, the model is called.
    run, _ = run_events(GenerationOptions(no_answer_mode="skip", min_vector_score=0.5))
    assert run.llm_skipped is None and len(fake["calls"]) == 1


def test_model_says_not_found_is_counted_as_no_answer(fake):
    fake["tokens"] = ["Bu bilgi yüklenen belgelerde bulunmuyor."]
    run, _ = run_events()
    assert run.no_answer is True and run.llm_skipped is None


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ollama.ModelNotFound('"yok:1b" modeli Ollama\'da bulunamadı.'), "model_not_found"),
        (ollama.OllamaUnavailable("Ollama servisine erişilemiyor"), "ollama_unreachable"),
        (ollama.OllamaError("Ollama 500: bozuk"), "ollama_error"),
        (RuntimeError("beklenmeyen"), "internal_error"),
    ],
)
def test_errors_become_error_events_with_codes(fake, error, code):
    fake["error"] = error
    run, events = run_events()
    assert [e["type"] for e in events] == ["sources", "error"]
    assert events[-1] == {"type": "error", "message": str(error), "code": code}
    assert run.error_code == code and run.ctx.trace.error == str(error)
    assert run.ctx.answer == "" and run.interrupted is None


def test_timeout_keeps_partial_answer_and_marks_interrupted(fake):
    fake["tokens"] = ["Pil ", "ömrü ", "14 ", "aydır."]
    fake["delay"] = 0.05
    run, events = run_events(timeout_s=0.12)
    assert events[-1]["type"] == "error" and events[-1]["code"] == "timeout"
    assert run.interrupted == "timeout" and 0 < len(run.ctx.answer) < len("Pil ömrü 14 aydır.")
    assert ollama.limiter.snapshot()["active"] == 0


def test_followups_are_a_separate_event_after_tokens(fake):
    run, events = run_events(GenerationOptions(followups=True, followup_count=2))
    assert [e["type"] for e in events] == ["sources", "token", "token", "token", "followups"]
    assert events[-1]["questions"] == ["Pil türü nedir?", "Ölçüm aralığı nasıl değişir?"]
    assert run.message_meta()["followups"] == events[-1]["questions"]
    assert "followups_ms" in run.ctx.trace.timings


def test_context_budget_drops_hits_and_reports_it(fake):
    fake["hits"] = [{**HITS[0], "id": n, "content": "kelime " * 300} for n in range(1, 7)]
    run, events = run_events(GenerationOptions(num_ctx=4096))
    used = run.context_info["hits_used"]
    assert 0 < used < 6
    assert [s["n"] for s in events[0]["sources"]] == list(range(1, used + 1))
    assert run.context_info["dropped"] == list(range(used + 1, 7))
    assert run.done_fields()["context"]["hits_total"] == 6
    # The trace keeps all chunks the search found; those given to the model are under `context`.
    assert len(run.ctx.trace.hits) == 6
    assert fake["calls"][0]["messages"][-1]["content"].count("(xr-2040.md)") == used


def test_second_generation_waits_in_queue_when_limit_is_one(fake):
    fake["delay"] = 0.03

    async def go():
        runs = [GenerationRun(pipeline.new_context(f"soru {i}"), max_concurrent=1) for i in range(2)]

        async def collect(run):
            return [event async for event in run.events()]

        return await asyncio.gather(*(collect(run) for run in runs)), runs

    (first, second), runs = asyncio.run(go())
    assert [e["type"] for e in first][:2] == ["sources", "token"]
    assert [e["type"] for e in second][:3] == ["sources", "queue", "token"]
    assert second[1] == {"type": "queue", "position": 1, "active": 1, "waiting": 1, "limit": 1}
    assert "queue_ms" in runs[1].ctx.trace.timings and "queue_ms" not in runs[0].ctx.trace.timings
    assert ollama.limiter.snapshot() == {"active": 0, "waiting": 0, "limit": 1}


def test_cancellation_keeps_partial_answer_and_releases_slot(fake):
    fake["tokens"] = ["Pil ", "ömrü ", "14 ", "aydır [1]."]
    fake["delay"] = 0.05

    async def go():
        run = GenerationRun(pipeline.new_context("Pil?"))

        async def consume():
            async for _ in run.events():
                pass

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.12)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        run.interrupted = "client_disconnected"
        run.finalize()
        return run

    run = asyncio.run(go())
    assert run.ctx.answer.startswith("Pil ") and not run.ctx.answer.endswith("[1].")
    assert run.message_meta()["interrupted"] == "client_disconnected"
    assert "total_ms" in run.ctx.trace.timings
    assert ollama.limiter.snapshot()["active"] == 0


def test_parse_followups_and_clean_title():
    raw = "1. İlk soru nedir?\n2) İkinci soru nedir?\n- Üçüncü soru nedir?\nİlk soru nedir?\nx"
    assert prompts.parse_followups(raw, 3) == ["İlk soru nedir?", "İkinci soru nedir?", "Üçüncü soru nedir?"]
    assert prompts.parse_followups("", 3) == []
    assert prompts.clean_title('"XR-2040 Pil Ömrü."\nAçıklama', "yedek") == "XR-2040 Pil Ömrü"
    assert prompts.clean_title("Başlık: İade süresi", "yedek") == "İade süresi"
    assert prompts.clean_title("", "yedek") == "yedek"
    assert prompts.clean_title("x" * 100, "yedek") == "yedek"


def test_templates_share_base_rules_and_differ_in_style():
    base = prompts.SYSTEM_PROMPT.rsplit("\n", 1)[0]
    assert prompts.system_prompt() == prompts.SYSTEM_PROMPT
    assert set(prompts.TEMPLATES) == {"default", "concise", "detailed", "bullets", "quotes"}
    for name in ("concise", "detailed", "bullets"):
        text = prompts.system_prompt(name)
        assert text.startswith(base) and text != prompts.SYSTEM_PROMPT
        assert "[1], [2]" in text
    # The quote template is a separate prompt; it still includes the source-number rule.
    assert "[1], [2]" in prompts.system_prompt("quotes") and not prompts.system_prompt("quotes").startswith(base)
    assert prompts.style_reminder("default") is None and prompts.style_reminder("detailed") is None
    assert prompts.style_reminder("bullets") and prompts.style_reminder("quotes")
    last = prompts.build_messages([], "soru", HITS, style_reminder=prompts.style_reminder("bullets"))[-1]
    # The language reminder comes last; the format reminder is right before it.
    assert last["content"].endswith(prompts.style_reminder("bullets") + "\n" + prompts.LANGUAGE_REMINDER)
    assert prompts.system_prompt("bilinmeyen") == prompts.SYSTEM_PROMPT


def test_summary_messages_include_previous_summary():
    history = [{"role": "user", "content": "İade kaç gün?"}, {"role": "assistant", "content": "14 gün [1]."}]
    system, user = prompts.build_summary_messages("Önceki konu: kargo.", history)
    assert system["content"] == prompts.SUMMARY_PROMPT
    assert "Önceki özet:\nÖnceki konu: kargo." in user["content"]
    assert "Kullanıcı: İade kaç gün?\nAsistan: 14 gün [1]." in user["content"]
    assert "Önceki özet" not in prompts.build_summary_messages(None, history)[1]["content"]


def test_generation_module_does_not_change_pipeline_prompt():
    # The default message builder used by the search/evaluation side stays as before.
    last = prompts.build_messages([], "soru", HITS)[-1]["content"]
    assert last.endswith(prompts.LANGUAGE_REMINDER) and prompts.FIDELITY_REMINDER not in last
    assert generation.CHARS_PER_TOKEN == 3.0


def test_english_question_gets_english_only_reminders():
    last = prompts.build_messages([], "What is the warranty period?", HITS, fidelity_reminder=True)[-1]["content"]
    assert last.endswith(prompts.FIDELITY_REMINDER_EN + "\n" + prompts.LANGUAGE_REMINDER_EN)
    assert prompts.FIDELITY_REMINDER not in last and prompts.LANGUAGE_REMINDER not in last
