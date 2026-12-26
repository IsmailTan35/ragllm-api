"""Pure helpers of the chat/product routers and the existence of the endpoints (needs no database)."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app import main
from app.routers import chat, conversations, stats, traces
from app.routers import feedback as feedback_router


def test_new_endpoints_are_registered():
    paths = main.app.openapi()["paths"]
    routes = {(method.upper(), path) for path, methods in paths.items() for method in methods}
    expected = {
        ("POST", "/api/conversations/{conversation_id}/regenerate"),
        ("POST", "/api/conversations/{conversation_id}/messages/{message_id}/edit"),
        ("GET", "/api/conversations/search"),
        ("PATCH", "/api/conversations/{conversation_id}"),
        ("POST", "/api/conversations/{conversation_id}/title"),
        ("GET", "/api/conversations/{conversation_id}/export"),
        ("GET", "/api/conversations/{conversation_id}/messages/{message_id}/versions"),
        ("GET", "/api/settings"),
        ("PUT", "/api/settings"),
        ("POST", "/api/settings/reset"),
        ("GET", "/api/settings/schema"),
        ("GET", "/api/settings/templates"),
        ("GET", "/api/models"),
        ("PUT", "/api/models/default"),
        ("POST", "/api/models/pull"),
        ("DELETE", "/api/models/{name}"),
        ("PUT", "/api/messages/{message_id}/feedback"),
        ("DELETE", "/api/messages/{message_id}/feedback"),
        ("GET", "/api/feedback"),
        ("GET", "/api/feedback/export"),
        ("GET", "/api/stats"),
        ("POST", "/api/traces/{trace_id}/replay"),
        ("DELETE", "/api/traces/{trace_id}"),
    }
    assert expected <= routes
    for name in ("chat", "conversations", "feedback", "models", "settings", "stats", "traces"):
        assert name not in main.app.state.router_errors


def test_fixed_paths_are_matched_before_parameterized_ones():
    # "/search" and "/default" must not be mistaken for an id or a model name.
    def index(router, path, method):
        return next(i for i, r in enumerate(router.routes) if r.path == path and method in r.methods)

    assert index(conversations.router, "/api/conversations/search", "GET") < index(
        conversations.router, "/api/conversations/{conversation_id}", "GET"
    )
    from app.routers import models

    assert index(models.router, "/api/models/default", "DELETE") < index(
        models.router, "/api/models/{name:path}", "DELETE"
    )
    assert index(traces.router, "/api/traces/models", "GET") < index(traces.router, "/api/traces/{trace_id}", "GET")


def test_legacy_chat_request_still_validates_and_new_fields_are_optional():
    legacy = chat.ChatRequest(message="soru", conversation_id=None)
    assert legacy.options is None and legacy.generation is None
    full = chat.ChatRequest(message="soru", options={"mode": "vector"}, generation={"template": "bullets"})
    assert full.options.mode == "vector" and full.generation.template == "bullets"
    with pytest.raises(ValidationError):
        chat.ChatRequest(message="soru", generation={"olmayan": 1})
    with pytest.raises(ValidationError):
        chat.ChatRequest(message="")
    assert chat.HISTORY_MESSAGES == 6 and chat.TITLE_CHARS == 60


def test_like_pattern_escapes_wildcards():
    assert conversations.like_pattern("pil") == "%pil%"
    assert conversations.like_pattern("%50_indirim\\") == "%\\%50\\_indirim\\\\%"


def test_snippet_centers_on_match_and_falls_back_to_start():
    text = "a" * 200 + " XR-2040 pil ömrü " + "b" * 200
    cut = conversations.snippet(text, "xr-2040", radius=10)
    assert cut.startswith("…") and cut.endswith("…") and "XR-2040" in cut and len(cut) < 40
    assert conversations.snippet("kısa metin", "kısa") == "kısa metin"
    # If no match is found (e.g. the database's case rule differs), the start of the text is returned.
    assert conversations.snippet("x" * 500, "yok", radius=20) == "x" * 40 + "…"
    assert conversations.snippet("satır\n\n  sonu", "sonu") == "satır sonu"


def test_conversation_patch_distinguishes_missing_from_null():
    patch = conversations.ConversationPatch(options=None, pinned=True)
    assert patch.model_fields_set == {"options", "pinned"}
    assert conversations.ConversationPatch().model_fields_set == set()
    with pytest.raises(ValidationError):
        conversations.ConversationPatch(bilinmeyen=1)
    with pytest.raises(ValidationError):
        conversations.ConversationPatch(title="")


def test_trace_filters_build_where_clause_and_params_in_order():
    assert traces.build_filters() == ("", [])
    conversation = uuid4()
    since = datetime(2026, 12, 1, tzinfo=UTC)
    where, params = traces.build_filters(
        conversation_id=conversation,
        date_from=since,
        model="gemma3:4b",
        has_error=False,
        feedback="down",
        min_total_ms=1500,
        no_answer=True,
        q="50%_pil",
    )
    assert where.startswith(" WHERE t.conversation_id = %s AND t.created_at >= %s AND t.model = %s")
    assert "t.error IS NULL" in where and "f.rating = %s" in where
    assert "(t.timings->>'total_ms')::float8 >= %s" in where and "t.question ILIKE %s" in where
    assert params == [conversation, since, "gemma3:4b", -1, 1500, True, "%50\\%\\_pil%"]
    assert where.count("%s") == len(params)


@pytest.mark.parametrize(
    ("value", "fragment", "params"),
    [
        ("up", "f.rating = %s", [1]),
        ("any", "EXISTS (SELECT 1 FROM feedback f WHERE f.trace_id = t.id)", []),
        ("none", "NOT EXISTS", []),
    ],
)
def test_trace_feedback_filter_variants(value, fragment, params):
    where, got = traces.build_filters(feedback=value, has_error=True)
    assert fragment in where and "t.error IS NOT NULL" in where and got == params


def test_ratio_handles_empty_denominator():
    assert stats.ratio(1, 4) == 0.25
    assert stats.ratio(0, 0) is None
    assert stats.ratio(2, 3) == 0.6667


def test_feedback_request_validation_and_reason_labels():
    ok = feedback_router.FeedbackRequest(rating="down", reason="wrong_source", comment="x")
    assert ok.rating == "down"
    with pytest.raises(ValidationError):
        feedback_router.FeedbackRequest(rating="meh")
    with pytest.raises(ValidationError):
        feedback_router.FeedbackRequest(rating="down", reason="uydurma")
    assert set(feedback_router.REASONS) == {"wrong_info", "incomplete", "wrong_source", "irrelevant", "other"}
    assert feedback_router.REASONS["wrong_source"] == "Kaynak yanlış"
