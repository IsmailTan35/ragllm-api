"""Query expansion and reranker stages, and the new options' path through the pipeline. Ollama, the reranker and
the database are replaced with fake functions."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest

from app.llm import ollama
from app.rag import expansion, pipeline, retrieval
from app.rag import rerank as reranker
from app.rag.pipeline import RagOptions

DOC = uuid4()


def make_hits(n: int) -> list[dict]:
    return [
        {
            "id": i,
            "content": f"parça {i}",
            "page": None,
            "document_id": DOC,
            "filename": f"belge-{i}.md",
            "vector_rank": i,
            "keyword_rank": None,
            "vector_score": round(1 - i / 100, 2),
            "keyword_score": None,
            "score": 1 / (2 + i),
        }
        for i in range(1, n + 1)
    ]


@pytest.fixture
def fakes(monkeypatch):
    calls = {"embed": [], "search": [], "chat": [], "rerank": [], "llm_reply": "", "scores": None, "hits": 8}

    async def embed(texts):
        calls["embed"].append(list(texts))
        return [[float(len(text))] for text in texts]

    async def chat(messages, temperature=0.0, model=None, **_kwargs):
        calls["chat"].append({"messages": messages, "model": model})
        if isinstance(calls["llm_reply"], Exception):
            raise calls["llm_reply"]
        return calls["llm_reply"]

    async def search(queries, **kwargs):
        calls["search"].append({"queries": list(queries), **kwargs})
        kwargs["info"].update(requested=kwargs["vector_store"], used=kwargs["vector_store"])
        return make_hits(min(calls["hits"], kwargs["top_k"]))

    async def score(query, texts):
        calls["rerank"].append({"query": query, "texts": texts})
        if isinstance(calls["scores"], Exception):
            raise calls["scores"]
        return calls["scores"] or [i / 10 for i in range(len(texts))]

    monkeypatch.setattr(ollama, "embed", embed)
    monkeypatch.setattr(ollama, "chat", chat)
    monkeypatch.setattr(retrieval, "search", search)
    monkeypatch.setattr(reranker, "score", score)
    return calls


def run(question: str, **options):
    return asyncio.run(pipeline.search(question, RagOptions(**options)))


# ---------------------------------------------------------------- options


def test_new_options_reach_retrieval(fakes):
    run(
        "soru", mode="hybrid", vector_weight=0.7, keyword_weight=0.2, rrf_k=5, keyword_ranker="bm25",
        vector_store="qdrant", native_hybrid=True, ef_search=64, top_k=3, candidates=12,
    )
    call = fakes["search"][0]
    assert {k: call[k] for k in (
        "top_k", "mode", "candidates", "vector_weight", "keyword_weight", "rrf_k", "keyword_ranker",
        "vector_store", "native_hybrid", "ef_search",
    )} == {
        "top_k": 3, "mode": "hybrid", "candidates": 12, "vector_weight": 0.7, "keyword_weight": 0.2, "rrf_k": 5,
        "keyword_ranker": "bm25", "vector_store": "qdrant", "native_hybrid": True, "ef_search": 64,
    }


def test_store_info_is_traced(fakes):
    ctx = run("soru", vector_store="qdrant")
    assert ctx.trace.extra["vector_store"] == {"requested": "qdrant", "used": "qdrant"}
    assert ctx.trace.options["vector_store"] == "qdrant"


def test_search_request_maps_to_options():
    from app.routers.search import SearchRequest

    body = SearchRequest(query="soru", rerank=True, query_expansion="hyde", vector_store="qdrant", keyword_weight=0)
    options = body.options()
    assert (options.rerank, options.query_expansion, options.vector_store) == (True, "hyde", "qdrant")
    # 0 is a valid value; it must not be ignored like None.
    assert options.keyword_weight == 0
    # Those not given stay at the RagOptions defaults.
    assert options.rrf_k == retrieval.RRF_K and options.mode == "hybrid"
    assert SearchRequest(query="soru").options().model_dump() == RagOptions().model_dump()


# ---------------------------------------------------------------- query expansion: parsing


def test_parse_queries_strips_list_markers_and_quotes():
    raw = """İşte sorgular:
1. iade süresi kaç gün
2) "ürün geri gönderme süresi"
- return period in days
* Sorgu 4: cayma hakkı süresi
"""
    assert expansion.parse_queries(raw, "İade kaç gün?", 5) == [
        "iade süresi kaç gün",
        "ürün geri gönderme süresi",
        "return period in days",
        "cayma hakkı süresi",
    ]


def test_parse_queries_drops_duplicates_original_and_respects_limit():
    raw = "İade kaç gün?\niade kaç GÜN?\nbir\nbir\niki\nüç\ndört"
    assert expansion.parse_queries(raw, "iade kaç gün?", 2) == ["bir", "iki"]
    assert expansion.parse_queries("", "soru", 3) == []
    assert expansion.parse_queries("x\n" + "a" * 500, "soru", 3) == []


def test_clean_hypothetical():
    assert expansion.clean_hypothetical('  "İade süresi\n\n14 gündür."  ') == "İade süresi 14 gündür."
    assert len(expansion.clean_hypothetical("kelime " * 1000)) <= expansion.MAX_HYDE_CHARS


# ---------------------------------------------------------------- query expansion: stage


def test_no_expansion_by_default(fakes):
    ctx = run("İade kaç gün?")
    assert fakes["chat"] == []
    assert [q.text for q in ctx.queries] == ["İade kaç gün?"]
    assert "expansion" not in ctx.trace.extra and "expand_ms" not in ctx.trace.timings
    assert fakes["embed"] == [["İade kaç gün?"]]


def test_multi_query_adds_variants_and_embeds_all_in_one_call(fakes):
    fakes["llm_reply"] = "iade süresi\nreturn period\ncayma hakkı\ndördüncü"
    ctx = run("İade kaç gün?", query_expansion="multi_query", expansion_queries=3, model="m1")

    assert fakes["chat"][0]["model"] == "m1"
    assert "İade kaç gün?" in fakes["chat"][0]["messages"][0]["content"]
    assert [(q.kind, q.text) for q in ctx.queries] == [
        ("original", "İade kaç gün?"), ("variant", "iade süresi"), ("variant", "return period"),
        ("variant", "cayma hakkı"),
    ]
    assert fakes["embed"] == [["İade kaç gün?", "iade süresi", "return period", "cayma hakkı"]]
    searched = fakes["search"][0]["queries"]
    assert len(searched) == 4 and all(q.embedding is not None and q.vector and q.keyword for q in searched)
    assert ctx.embedding == searched[0].embedding

    assert ctx.trace.extra["expansion"] == {
        "mode": "multi_query",
        "queries": [
            {"kind": "variant", "text": "iade süresi"},
            {"kind": "variant", "text": "return period"},
            {"kind": "variant", "text": "cayma hakkı"},
        ],
    }
    assert "expand_ms" in ctx.trace.timings
    # ctx.query (the query used in the sources event and in the reranker) stays the original question.
    assert ctx.query == "İade kaç gün?"


def test_hyde_searches_vectors_with_hypothetical_answer_and_keywords_with_question(fakes, monkeypatch):
    fakes["llm_reply"] = "İade süresi teslimattan itibaren\n14 takvim günüdür."
    monkeypatch.setattr(expansion, "HYDE_KEEP_ORIGINAL", False)
    ctx = run("İade kaç gün?", query_expansion="hyde")

    original, hyde = fakes["search"][0]["queries"]
    assert (original.kind, original.vector, original.keyword) == ("original", False, True)
    assert (hyde.kind, hyde.vector, hyde.keyword) == ("hyde", True, False)
    assert hyde.text == "İade süresi teslimattan itibaren 14 takvim günüdür."
    # Only the hypothetical answer is embedded.
    assert fakes["embed"] == [[hyde.text]]
    assert original.embedding is None and hyde.embedding is not None
    assert ctx.trace.extra["expansion"]["queries"] == [{"kind": "hyde", "text": hyde.text}]


def test_hyde_can_keep_original_vector(fakes, monkeypatch):
    fakes["llm_reply"] = "Varsayımsal cevap."
    monkeypatch.setattr(expansion, "HYDE_KEEP_ORIGINAL", True)
    run("soru", query_expansion="hyde")
    original, hyde = fakes["search"][0]["queries"]
    assert original.vector is True and original.embedding is not None and hyde.embedding is not None
    assert fakes["embed"] == [["soru", "Varsayımsal cevap."]]


def test_hyde_is_skipped_in_keyword_mode(fakes):
    ctx = run("soru", query_expansion="hyde", mode="keyword")
    assert fakes["chat"] == [] and fakes["embed"] == []
    assert "skipped" in ctx.trace.extra["expansion"]
    assert len(fakes["search"][0]["queries"]) == 1


@pytest.mark.parametrize("mode", ["multi_query", "hyde"])
def test_expansion_failure_falls_back_to_original_question(fakes, mode):
    fakes["llm_reply"] = ollama.OllamaError("model yok")
    ctx = run("soru", query_expansion=mode)
    assert [q.text for q in fakes["search"][0]["queries"]] == ["soru"]
    assert fakes["search"][0]["queries"][0].vector is True
    assert ctx.trace.extra["expansion"]["error"] == "model yok"
    assert ctx.trace.extra["expansion"]["queries"] == []
    assert len(ctx.hits) == ctx.options.top_k


def test_expansion_uses_rewritten_query_in_chat(fakes, monkeypatch):
    # The follow-up question is first turned into a standalone query; expansion is done on that.
    replies = iter(["iade süresi kaç gün", "varyant bir\nvaryant iki"])

    async def chat(messages, temperature=0.0, model=None, **_kwargs):
        return next(replies)

    monkeypatch.setattr(ollama, "chat", chat)
    history = [{"role": "user", "content": "İade nasıl yapılır?"}, {"role": "assistant", "content": "Formla."}]
    ctx = pipeline.new_context("peki o ne kadar sürer?", history, RagOptions(query_expansion="multi_query"))
    asyncio.run(pipeline.run_retrieval(ctx))
    assert [q.text for q in ctx.queries] == ["iade süresi kaç gün", "varyant bir", "varyant iki"]
    assert ctx.trace.rewritten_query == "iade süresi kaç gün"


# ---------------------------------------------------------------- reranker: pure part


def test_apply_scores_sorts_adds_fields_and_cuts():
    hits = make_hits(4)
    out = reranker.apply_scores(hits, [0.1, 0.9, 0.5, 0.9], top_k=3)
    # On equal scores the search order is kept (2 before 4).
    assert [h["id"] for h in out] == [2, 4, 3]
    assert [h["rerank_rank"] for h in out] == [1, 2, 3]
    assert [h["rerank_score"] for h in out] == [0.9, 0.9, 0.5]
    # The search's own fields are kept; the input is unchanged.
    assert out[0]["vector_rank"] == 2 and out[0]["score"] == hits[1]["score"]
    assert "rerank_score" not in hits[0]


def _reranker_client(handler, monkeypatch):
    client = httpx.AsyncClient(base_url="http://reranker.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(reranker, "client", client)
    monkeypatch.setattr(reranker, "_down_until", 0.0)


def test_score_batches_and_restores_input_order(monkeypatch):
    batches = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        batches.append(len(body["texts"]))
        assert body["query"] == "soru" and body["truncate"] is True
        # The service returns results sorted by score; the index is the position in the request.
        items = [{"index": i, "score": float(text.split()[-1]) / 100} for i, text in enumerate(body["texts"])]
        return httpx.Response(200, json=sorted(items, key=lambda item: -item["score"]))

    _reranker_client(handler, monkeypatch)
    texts = [f"parça {i}" for i in range(40)]
    scores = asyncio.run(reranker.score("soru", texts))
    assert batches == [32, 8]
    assert scores == [i / 100 for i in range(40)]


def test_score_errors(monkeypatch):
    _reranker_client(lambda request: httpx.Response(500, text="model yüklenemedi"), monkeypatch)
    with pytest.raises(reranker.RerankerError, match="Reranker 500"):
        asyncio.run(reranker.score("soru", ["a"]))

    attempts = []

    def refuse(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ConnectError("bağlantı reddedildi")

    _reranker_client(refuse, monkeypatch)
    with pytest.raises(reranker.RerankerError, match="unreachable"):
        asyncio.run(reranker.score("soru", ["a"]))
    # While the service is down, a request right after is skipped without trying to connect.
    with pytest.raises(reranker.RerankerError, match="tried recently"):
        asyncio.run(reranker.score("soru", ["a"]))
    assert len(attempts) == 1


def test_status_when_down_does_not_raise(monkeypatch):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("bağlantı reddedildi")

    _reranker_client(refuse, monkeypatch)
    status = asyncio.run(reranker.status())
    assert status["available"] is False and status["error"]

    info = {"model_id": "BAAI/bge-reranker-v2-m3", "model_dtype": "float16", "max_client_batch_size": 32}
    _reranker_client(lambda request: httpx.Response(200, json=info), monkeypatch)
    status = asyncio.run(reranker.status())
    assert status["available"] is True and status["model"] == "BAAI/bge-reranker-v2-m3"


# ---------------------------------------------------------------- reranker: stage


def test_rerank_off_returns_top_k_with_empty_rerank_fields(fakes):
    ctx = run("soru", rerank=False, top_k=3)
    assert fakes["rerank"] == []
    assert fakes["search"][0]["top_k"] == 3
    assert [h["id"] for h in ctx.hits] == [1, 2, 3]
    assert all(h["rerank_score"] is None and h["rerank_rank"] is None for h in ctx.hits)
    assert "rerank" not in ctx.trace.extra and "rerank_ms" not in ctx.trace.timings


def test_rerank_on_fetches_more_candidates_then_cuts_to_top_k(fakes):
    ctx = run("soru", rerank=True, top_k=3, rerank_candidates=8)
    assert fakes["search"][0]["top_k"] == 8
    assert fakes["rerank"][0]["query"] == "soru"
    assert fakes["rerank"][0]["texts"] == [f"parça {i}" for i in range(1, 9)]
    # Fake scores increase in order: the last candidate rises to the top.
    assert [h["id"] for h in ctx.hits] == [8, 7, 6]
    assert [h["rerank_rank"] for h in ctx.hits] == [1, 2, 3]
    assert ctx.hits[0]["rerank_score"] == 0.7
    assert ctx.trace.extra["rerank"] == {"applied": True, "candidates": 8, "changed": 3}
    assert "rerank_ms" in ctx.trace.timings
    # The rank and score are written to the trace too.
    assert ctx.trace.hits[0]["rerank_score"] == 0.7 and ctx.trace.hits[0]["rerank_rank"] == 1
    assert ctx.trace.hits[0]["vector_rank"] == 8


def test_rerank_candidates_never_below_top_k(fakes):
    run("soru", rerank=True, top_k=6, rerank_candidates=2)
    assert fakes["search"][0]["top_k"] == 6


def test_rerank_failure_keeps_search_order_and_is_traced(fakes):
    fakes["scores"] = reranker.RerankerError("Reranker servisine ulaşılamıyor")
    ctx = run("soru", rerank=True, top_k=3, rerank_candidates=8)
    assert [h["id"] for h in ctx.hits] == [1, 2, 3]
    assert all(h["rerank_score"] is None for h in ctx.hits)
    report = ctx.trace.extra["rerank"]
    assert report["applied"] is False and "ulaşılamıyor" in report["error"]
    assert ctx.trace.error is None


def test_rerank_with_no_hits(fakes):
    fakes["hits"] = 0
    ctx = run("soru", rerank=True)
    assert ctx.hits == [] and fakes["rerank"] == []
    assert ctx.trace.extra["rerank"] == {"applied": False, "candidates": 0}


def test_rerank_default_comes_from_settings(fakes, monkeypatch):
    from app.config import Settings

    monkeypatch.setattr(pipeline, "settings", Settings(rerank=True))
    ctx = run("soru")
    assert ctx.options.rerank is True and len(fakes["rerank"]) == 1
    # It can be turned off explicitly in the request.
    assert run("soru", rerank=False).options.rerank is False


def test_chat_flow_with_rerank_and_expansion(fakes, monkeypatch):
    async def chat_stream(messages, temperature=0.2, model=None, **_kwargs):
        for token in ["cevap ", "[1]"]:
            yield token

    monkeypatch.setattr(ollama, "chat_stream", chat_stream)
    fakes["llm_reply"] = "varyant"
    ctx = pipeline.new_context("soru", options=RagOptions(rerank=True, query_expansion="multi_query", top_k=2))

    async def collect():
        return [event async for event in pipeline.answer(ctx)]

    events = asyncio.run(collect())
    assert [e["type"] for e in events] == ["sources", "token", "token"]
    assert [s["chunk_id"] for s in events[0]["sources"]] == [8, 7]
    assert {"expand_ms", "embed_ms", "search_ms", "rerank_ms", "llm_ms", "total_ms"} <= set(ctx.trace.timings)
