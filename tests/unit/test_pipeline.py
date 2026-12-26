"""RAG pipeline: options, stage order, event stream and trace. Ollama and the database are replaced with fakes."""

import asyncio
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.config import settings
from app.llm import ollama
from app.rag import pipeline, retrieval
from app.rag import rerank as reranker
from app.rag.pipeline import RagOptions

DOC = uuid4()
HIT = {
    "id": 7,
    "content": "İade süresi 14 gündür. " * 40,
    "page": 2,
    "document_id": DOC,
    "filename": "iade.md",
    "vector_rank": 1,
    "keyword_rank": None,
    "vector_score": 0.81,
    "keyword_score": None,
    "score": 0.016393442,
}


@pytest.fixture
def fakes(monkeypatch):
    """Replaces Ollama and search with fakes; records the calls made."""
    calls = {"embed": [], "search": [], "chat": [], "stream": [], "rerank": []}

    async def embed(texts):
        calls["embed"].append(texts)
        return [[0.1, 0.2] for _ in texts]

    async def search(queries, **kwargs):
        # The pipeline passes queries as a list; the first query is the user's question. Options added in
        # wave 1 (weights, store...) are kept separate so that the old expectations stay readable.
        calls["search"].append(
            {
                "query": queries[0].text,
                "embedding": queries[0].embedding,
                **{k: kwargs[k] for k in ("top_k", "mode", "candidates", "document_ids")},
            }
        )
        calls["search_kwargs"] = kwargs
        calls["queries"] = queries
        return [dict(HIT)]

    async def rerank_score(query, texts):
        calls["rerank"].append({"query": query, "texts": texts})
        return [0.5 for _ in texts]

    async def chat(messages, temperature=0.0, model=None):
        calls["chat"].append({"messages": messages, "model": model})
        return '"iade süresi kaç gün"'

    async def chat_stream(messages, temperature=0.2, model=None):
        calls["stream"].append({"messages": messages, "temperature": temperature, "model": model})
        for token in ["14 ", "gün ", "[1]."]:
            yield token

    monkeypatch.setattr(ollama, "embed", embed)
    monkeypatch.setattr(ollama, "chat", chat)
    monkeypatch.setattr(ollama, "chat_stream", chat_stream)
    monkeypatch.setattr(retrieval, "search", search)
    monkeypatch.setattr(reranker, "score", rerank_score)
    return calls


async def _collect(ctx):
    return [event async for event in pipeline.answer(ctx)]


# ---------------------------------------------------------------- RagOptions


def test_options_defaults_keep_old_behaviour():
    options = RagOptions()
    assert options.mode == "hybrid"
    assert options.candidates == 30
    assert options.temperature == 0.2
    assert options.document_ids is None
    # If rerank is not given it falls back to the RERANK setting (off by default).
    assert options.rerank is None
    assert options.resolved().rerank is settings.rerank
    assert options.query_expansion == "none"
    assert (options.vector_store, options.native_hybrid, options.ef_search) == (None, False, None)
    assert options.resolved().vector_store == settings.vector_store
    assert (options.top_k, options.model) == (None, None)


def test_options_resolved_fills_from_settings_without_mutating():
    options = RagOptions()
    resolved = options.resolved()
    assert (resolved.top_k, resolved.model) == (settings.top_k, settings.llm_model)
    assert options.top_k is None
    explicit = RagOptions(top_k=3, model="gemma3:12b").resolved()
    assert (explicit.top_k, explicit.model) == (3, "gemma3:12b")


@pytest.mark.parametrize(
    "bad",
    [{"mode": "fuzzy"}, {"top_k": 0}, {"top_k": 51}, {"candidates": 0}, {"temperature": -0.1}, {"unknown": 1},
     {"document_ids": ["not-a-uuid"]}, {"model": ""}, {"query_expansion": "fuzzy"}, {"vector_store": "faiss"},
     {"keyword_ranker": "tfidf"}, {"rrf_k": 0}, {"keyword_weight": -1}, {"rerank_candidates": 0}],
)
def test_options_validation(bad):
    with pytest.raises(ValidationError):
        RagOptions(**bad)


def test_options_are_json_serializable_for_trace():
    ctx = pipeline.new_context("soru", options=RagOptions(document_ids=[DOC], mode="vector"))
    assert ctx.trace.options == {
        "mode": "vector",
        "top_k": settings.top_k,
        "candidates": 30,
        "temperature": 0.2,
        "model": settings.llm_model,
        "document_ids": [str(DOC)],
        "rerank": settings.rerank,
        "query_expansion": "none",
        # Search options added in wave 1.
        "vector_weight": retrieval.VECTOR_WEIGHT,
        "keyword_weight": retrieval.KEYWORD_WEIGHT,
        "rrf_k": retrieval.RRF_K,
        "keyword_ranker": retrieval.KEYWORD_RANKER,
        "code_boost": True,
        "rerank_candidates": reranker.CANDIDATES,
        "expansion_queries": 3,
        "vector_store": settings.vector_store,
        "native_hybrid": False,
        "ef_search": None,
    }
    assert ctx.trace.model == settings.llm_model


# ---------------------------------------------------------------- stages


def test_default_stage_order():
    assert pipeline.RETRIEVAL_STAGES == [
        pipeline.rewrite_query,
        pipeline.expand_query,
        pipeline.embed_query,
        pipeline.retrieve,
        pipeline.rerank,
    ]


def test_answer_event_sequence_and_trace(fakes):
    conversation_id = uuid4()
    ctx = pipeline.new_context("İade kaç gün?", conversation_id=conversation_id)
    events = asyncio.run(_collect(ctx))

    assert [e["type"] for e in events] == ["sources", "token", "token", "token"]
    sources = events[0]
    assert sources["query"] == "İade kaç gün?"
    assert sources["sources"] == [
        {
            "n": 1,
            "document_id": DOC,
            "filename": "iade.md",
            "page": 2,
            "snippet": HIT["content"][:400],
            "score": 0.0164,
            "chunk_id": 7,
        }
    ]
    assert ctx.answer == "14 gün [1]."

    # With no history the query is not rewritten.
    assert fakes["chat"] == []
    assert fakes["embed"] == [["İade kaç gün?"]]
    assert fakes["search"] == [
        {
            "query": "İade kaç gün?",
            "embedding": [0.1, 0.2],
            "top_k": settings.top_k,
            "mode": "hybrid",
            "candidates": 30,
            "document_ids": None,
        }
    ]

    trace = ctx.trace
    assert trace.conversation_id == conversation_id
    assert trace.rewritten_query == "İade kaç gün?"
    assert trace.error is None
    assert set(trace.timings) == {"embed_ms", "search_ms", "first_token_ms", "llm_ms", "total_ms"}
    assert all(isinstance(v, float) and v >= 0 for v in trace.timings.values())
    assert trace.timings["first_token_ms"] <= trace.timings["llm_ms"] <= trace.timings["total_ms"]
    assert trace.hits == [
        {
            "n": 1,
            "chunk_id": 7,
            "document_id": DOC,
            "filename": "iade.md",
            "page": 2,
            "vector_rank": 1,
            "keyword_rank": None,
            "vector_score": 0.81,
            "keyword_score": None,
            "score": 0.016393442,
        }
    ]


def test_follow_up_question_is_rewritten_with_history(fakes):
    history = [{"role": "user", "content": "İade nasıl yapılır?"}, {"role": "assistant", "content": "Formla."}]
    ctx = pipeline.new_context("peki o ne kadar sürer?", history, RagOptions(model="m1"))
    events = asyncio.run(_collect(ctx))

    assert len(fakes["chat"]) == 1 and fakes["chat"][0]["model"] == "m1"
    assert events[0]["query"] == "iade süresi kaç gün"
    assert fakes["embed"] == [["iade süresi kaç gün"]]
    assert ctx.trace.rewritten_query == "iade süresi kaç gün"
    assert "rewrite_ms" in ctx.trace.timings
    # The original question goes to the model; the rewritten query is used only in search.
    final = fakes["stream"][0]["messages"]
    assert "Soru: peki o ne kadar sürer?" in final[-1]["content"]
    assert [m["role"] for m in final] == ["system", "user", "assistant", "user"]


def test_rewrite_failure_falls_back_to_original_question(fakes, monkeypatch):
    async def broken(*_args, **_kwargs):
        raise ollama.OllamaError("model yok")

    monkeypatch.setattr(ollama, "chat", broken)
    ctx = pipeline.new_context("peki o?", [{"role": "user", "content": "x"}])
    events = asyncio.run(_collect(ctx))
    assert events[0]["query"] == "peki o?"
    assert ctx.trace.error is None


def test_options_reach_search_and_llm(fakes):
    options = RagOptions(mode="vector", top_k=2, candidates=10, temperature=0.7, model="m2", document_ids=[DOC])
    asyncio.run(_collect(pipeline.new_context("soru", options=options)))
    assert fakes["search"][0] == {
        "query": "soru",
        "embedding": [0.1, 0.2],
        "top_k": 2,
        "mode": "vector",
        "candidates": 10,
        "document_ids": [DOC],
    }
    assert (fakes["stream"][0]["temperature"], fakes["stream"][0]["model"]) == (0.7, "m2")
    assert isinstance(fakes["search"][0]["document_ids"][0], UUID)


def test_keyword_mode_skips_embedding(fakes):
    ctx = asyncio.run(pipeline.search("ERR-7Q42", RagOptions(mode="keyword")))
    assert fakes["embed"] == []
    assert fakes["search"][0]["embedding"] is None
    assert "embed_ms" not in ctx.trace.timings
    assert ctx.hits[0]["id"] == 7


def test_search_runs_no_llm(fakes):
    ctx = asyncio.run(pipeline.search("soru"))
    assert fakes["chat"] == [] and fakes["stream"] == []
    assert ctx.answer == ""
    assert "total_ms" in ctx.trace.timings


def test_search_error_becomes_error_event_and_is_traced(fakes, monkeypatch):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("veritabanı yok")

    monkeypatch.setattr(retrieval, "search", broken)
    ctx = pipeline.new_context("soru")
    events = asyncio.run(_collect(ctx))
    assert events == [{"type": "error", "message": "veritabanı yok"}]
    assert ctx.trace.error == "veritabanı yok"
    assert ctx.trace.hits == []
    assert "total_ms" in ctx.trace.timings and "search_ms" in ctx.trace.timings


def test_llm_error_mid_stream_keeps_partial_answer(fakes, monkeypatch):
    async def broken_stream(*_args, **_kwargs):
        yield "yarım "
        raise ollama.OllamaError("bağlantı koptu")

    monkeypatch.setattr(ollama, "chat_stream", broken_stream)
    ctx = pipeline.new_context("soru")
    events = asyncio.run(_collect(ctx))
    assert [e["type"] for e in events] == ["sources", "token", "error"]
    assert ctx.answer == "yarım "
    assert ctx.trace.error == "bağlantı koptu"
    assert len(ctx.trace.hits) == 1
    assert "llm_ms" in ctx.trace.timings


def test_extra_stage_can_be_inserted(fakes, monkeypatch):
    """What later waves will do: add a stage to the list (here a fake reranker)."""

    async def rerank(ctx):
        if not ctx.options.rerank:
            return
        with ctx.trace.span("rerank"):
            for hit in ctx.hits:
                hit["rerank_score"] = 0.93
        ctx.trace.extra["rerank"] = {"model": "sahte"}

    monkeypatch.setattr(pipeline, "RETRIEVAL_STAGES", [*pipeline.RETRIEVAL_STAGES, rerank])

    off = asyncio.run(pipeline.search("soru"))
    assert "rerank_ms" not in off.trace.timings and off.trace.extra == {}

    on = asyncio.run(pipeline.search("soru", RagOptions(rerank=True)))
    assert "rerank_ms" in on.trace.timings
    assert on.trace.extra == {"rerank": {"model": "sahte"}}
    # The numeric field the stage adds to the chunk is also written to the trace.
    assert on.trace.hits[0]["rerank_score"] == 0.93
