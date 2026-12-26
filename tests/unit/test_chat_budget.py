"""Context budget: fitting chunks and history into the context window; the "not found" shortcut."""

from app.rag import generation
from app.rag.generation import GenerationOptions


def hit(chars: int, **extra) -> dict:
    return {"content": "x" * chars, "filename": "a.md", "page": None, **extra}


def test_estimate_tokens_rounds_up():
    assert generation.estimate_tokens("") == 0
    assert generation.estimate_tokens("abc") == 1
    assert generation.estimate_tokens("abcd") == 2


def test_everything_fits_when_budget_is_large():
    hits = [hit(300), hit(300), hit(300)]
    kept, info = generation.fit_context(hits, 1000)
    assert kept == hits
    assert info["hits_total"] == 3 and info["hits_used"] == 3
    assert info["dropped"] == [] and info["truncated"] == []
    assert info["context_tokens"] == 3 * (100 + 12)


def test_drops_from_the_tail_in_rank_order():
    hits = [hit(300), hit(300), hit(300), hit(30)]
    # Two chunks fit (224 tokens); the third does not, so the smaller fourth is skipped too (numbers must not shift).
    kept, info = generation.fit_context(hits, 250)
    assert kept == hits[:2]
    assert info["dropped"] == [3, 4]
    assert info["hits_used"] == 2 and info["context_tokens"] <= 250


def test_first_hit_is_truncated_when_nothing_fits():
    hits = [hit(3000), hit(100)]
    kept, info = generation.fit_context(hits, 200)
    assert len(kept) == 1 and info["truncated"] == [1] and info["dropped"] == [2]
    assert kept[0]["content"].endswith("…") and len(kept[0]["content"]) < 3000
    assert info["context_tokens"] <= 200
    # The original chunk is unchanged.
    assert len(hits[0]["content"]) == 3000


def test_no_room_at_all_drops_everything():
    kept, info = generation.fit_context([hit(3000)], 20)
    assert kept == [] and info["dropped"] == [1] and info["available_tokens"] == 20
    kept, info = generation.fit_context([hit(3000)], -500)
    assert kept == [] and info["available_tokens"] == 0


def test_history_drops_oldest_messages_first():
    history = [{"role": "user", "content": "a" * 300}, {"role": "assistant", "content": "b" * 300},
               {"role": "user", "content": "c" * 300}]
    kept, dropped = generation.fit_history(history, 210)
    assert [m["content"][0] for m in kept] == ["b", "c"] and dropped == 1
    assert generation.fit_history(history, 1000) == (history, 0)
    assert generation.fit_history(history, 10) == ([], 3)


def test_skip_llm_only_in_skip_mode():
    hits = [hit(10, vector_score=0.2)]
    assert generation.should_skip_llm([], GenerationOptions()) is None
    assert generation.should_skip_llm([], GenerationOptions(no_answer_mode="skip")) == "no_hits"
    assert generation.should_skip_llm(hits, GenerationOptions(no_answer_mode="skip")) is None
    low = GenerationOptions(no_answer_mode="skip", min_vector_score=0.5)
    assert generation.should_skip_llm(hits, low) == "below_threshold"
    assert generation.should_skip_llm([hit(10, vector_score=0.7), hit(10, vector_score=0.1)], low) is None


def test_threshold_is_ignored_without_vector_scores():
    # In keyword mode there is no vector score; only the "no chunks at all" rule applies.
    low = GenerationOptions(no_answer_mode="skip", min_vector_score=0.5)
    assert generation.should_skip_llm([hit(10, vector_score=None)], low) is None
