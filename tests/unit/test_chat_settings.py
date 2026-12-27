"""Merging of the settings layers and the settings schema (needs no database)."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.rag.generation import GenerationOptions
from app.rag.pipeline import RagOptions
from app.routers import _settings_store as store


def test_later_layers_override_earlier_ones():
    merged = store.merge_layers(
        RagOptions,
        {"top_k": 6, "model": "env-model"},  # .env
        {"top_k": 8, "mode": "vector"},  # database setting
        {"temperature": 0.7},  # the conversation's persistent option
        {"top_k": 3},  # request
    )
    assert (merged.top_k, merged.mode, merged.temperature, merged.model) == (3, "vector", 0.7, "env-model")


def test_request_layer_contains_only_explicit_fields():
    request = RagOptions(mode="keyword")
    assert store.explicit(request) == {"mode": "keyword"}
    assert store.explicit(None) == {}
    merged = store.merge_layers(RagOptions, {"temperature": 0.9, "top_k": 4}, store.explicit(request))
    # A temperature not given in the request does not fall back to the model default (0.2); the stored setting stays.
    assert (merged.mode, merged.temperature, merged.top_k) == ("keyword", 0.9, 4)


def test_empty_request_keeps_settings():
    merged = store.merge_layers(GenerationOptions, {"template": "bullets", "followups": True}, None)
    assert merged.template == "bullets" and merged.followups is True


def test_stale_or_invalid_stored_fields_are_dropped_not_fatal():
    stored = {"top_k": 999, "mode": "vector", "kaldirilmis_alan": 1}
    assert store.clean_layer(RagOptions, stored) == {"mode": "vector"}
    merged = store.merge_layers(RagOptions, stored, None)
    assert merged.mode == "vector" and merged.top_k is None


def test_invalid_request_layer_still_raises():
    with pytest.raises(ValidationError):
        store.merge_layers(RagOptions, {"mode": "vector"}, {"top_k": 0})


def test_document_ids_survive_json_round_trip():
    doc = uuid4()
    merged = store.merge_layers(RagOptions, {"document_ids": [str(doc)]}, None)
    assert merged.document_ids == [doc]


def test_generation_defaults_keep_todays_behaviour():
    gen = GenerationOptions()
    assert gen.template == "default" and gen.no_answer_mode == "llm"
    assert gen.followups is False and gen.history_messages == 6


def test_schema_lists_every_field_of_every_section():
    schema = store.describe_schema()
    sections = {section["name"]: section for section in schema["sections"]}
    assert set(sections) == {"rag", "generation", "server"}
    for name, model in store.SECTIONS.items():
        assert [f["name"] for f in sections[name]["fields"]] == list(model.model_fields)
    assert sections["rag"]["request_field"] == "options"
    assert sections["server"]["request_field"] is None


def test_schema_field_shape():
    sections = {s["name"]: {f["name"]: f for f in s["fields"]} for s in store.describe_schema()["sections"]}
    mode = sections["rag"]["mode"]
    assert mode["type"] == "string" and set(mode["enum"]) >= {"hybrid", "vector", "keyword"}
    assert mode["description"]
    top_k = sections["rag"]["top_k"]
    assert top_k["type"] == "integer" and top_k["nullable"] is True
    assert (top_k["minimum"], top_k["maximum"]) == (1, 50)
    # The default of a field left empty is the .env value.
    assert top_k["default"] == store.env_defaults("rag")["top_k"]
    assert sections["rag"]["model"]["widget"] == "model"
    assert sections["rag"]["document_ids"]["type"] == "array"
    template = sections["generation"]["template"]
    assert "custom" in template["enum"] and template["enum_labels"]["bullets"] == "Bullet points"
    assert sections["generation"]["followups"]["type"] == "boolean"
    assert sections["server"]["max_concurrent_generations"]["minimum"] == 1


def test_new_rag_field_appears_in_schema_without_code_change():
    class Extended(RagOptions):
        yeni_alan: int = 5

    fields = {f["name"]: f for f in store.describe_fields("rag", Extended)}
    assert fields["yeni_alan"] == {
        "name": "yeni_alan", "type": "integer", "nullable": False, "default": 5, "description": "",
    }  # fmt: skip
