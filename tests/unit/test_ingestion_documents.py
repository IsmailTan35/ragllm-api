"""Document record helpers: content hash (duplicate detection), tag/name cleanup, settings resolution, endpoint list."""

import hashlib

import pytest
from fastapi import HTTPException

from app import main
from app.ingest import service, store
from app.ingest.chunking import ChunkSettings
from app.ingest.collections import DEFAULT_COLLECTION_ID
from app.routers import documents


def test_sha256_file_matches_hashlib_and_detects_changes(tmp_path):
    first, copy, other = tmp_path / "a.bin", tmp_path / "kopya.pdf", tmp_path / "b.bin"
    payload = bytes(range(256)) * 5000  # larger than the 1 MB read block
    first.write_bytes(payload)
    copy.write_bytes(payload)
    other.write_bytes(payload + b"\x00")
    assert store.sha256_file(first) == hashlib.sha256(payload).hexdigest()
    # The hash looks only at the content: the same content gives the same hash even if name and extension differ.
    assert store.sha256_file(first) == store.sha256_file(copy)
    assert store.sha256_file(first) != store.sha256_file(other)


def test_clean_tags_trims_splits_and_deduplicates_case_insensitively():
    assert store.clean_tags([" İK ", "ik", "politika, 2026 ,", "", "Politika"]) == ["İK", "politika", "2026"]
    assert store.clean_tags(["Hukuk", "hukuk", "HUKUK"]) == ["Hukuk"]
    assert store.clean_tags(None) == []
    with pytest.raises(ValueError, match="characters"):
        store.clean_tags(["x" * 65])
    with pytest.raises(ValueError, match="at most"):
        store.clean_tags([f"etiket{i}" for i in range(51)])


def test_clean_filename_removes_paths_and_control_characters():
    assert store.clean_filename("  ..\\..\\gizli/rapor\x00 2026 .pdf ") == "gizli rapor 2026 .pdf"
    assert store.clean_filename("Yıllık  İzin\tPolitikası.md") == "Yıllık İzin Politikası.md"
    assert store.clean_filename("///") == "document"
    assert store.clean_filename("", "yedek") == "yedek"
    assert len(store.clean_filename("a" * 500)) == store.MAX_FILENAME_LENGTH


def test_settings_from_stored_falls_back_to_defaults():
    default = service.default_settings()
    assert service.settings_from(None) == default
    assert service.settings_from({}) == default
    assert service.settings_from({"strategy": "yok"}) == default
    stored = {"strategy": "markdown", "size": 800, "overlap": 100, "contextual": True, "semantic_threshold": None}
    assert service.settings_from(stored) == ChunkSettings("markdown", 800, 100, True, None)
    # Unknown keys are ignored (so that fields added later don't break old code).
    assert service.settings_from(stored | {"yeni_alan": 1}).strategy == "markdown"


def test_chunk_settings_from_request_body():
    body = documents.ChunkingBody
    default = service.default_settings()
    assert documents._chunk_settings(body()) == default
    # If only the size is given, the overlap is adjusted to it.
    assert documents._chunk_settings(body(chunk_size=400)).overlap == 100
    assert documents._chunk_settings(body(chunk_size=400, chunk_overlap=0)).overlap == 0
    # Reindexing: fields not given come from the document's current setting.
    current = ChunkSettings("sentence", 800, 150, True, None)
    expected = ChunkSettings("markdown", 800, 150, True, None)
    assert documents._chunk_settings(body(strategy="markdown"), current) == expected
    assert documents._chunk_settings(body(contextual=False), current).contextual is False
    with pytest.raises(HTTPException) as error:
        documents._chunk_settings(body(chunk_size=400, chunk_overlap=300))
    assert error.value.status_code == 400


def test_metadata_must_be_flat_key_value():
    assert documents._clean_metadata({" yazar ": "Ayşe", "yıl": 2026, "taslak": False, "not": None}) == {
        "yazar": "Ayşe", "yıl": 2026, "taslak": False, "not": None,
    }  # fmt: skip
    for bad in ({"a": {"iç": 1}}, {"a": [1]}, {"": "x"}, {f"k{i}": i for i in range(51)}):
        with pytest.raises(HTTPException):
            documents._clean_metadata(bad)


def test_histogram_buckets_cover_all_lengths():
    assert documents._histogram([]) == []
    histogram = documents._histogram([120, 480, 510, 1190, 1200])
    assert sum(bucket["count"] for bucket in histogram) == 5
    assert histogram[0]["from"] == 0 and histogram[-1]["to"] >= 1200
    assert all(b["to"] - b["from"] == histogram[0]["to"] for b in histogram)


def test_url_filename_from_title_or_address():
    assert documents._url_filename("https://example.com/a", "Örnek / Sayfa", ".html") == "Örnek Sayfa.html"
    assert documents._url_filename("https://example.com/docs/kurulum.html", "", ".html") == "example.com kurulum.html"
    assert documents._url_filename("https://example.com/", "", ".html") == "example.com.html"


def test_default_collection_id_matches_migration():
    sql = (main.migrate.MIGRATIONS_DIR / "0020_ingestion.sql").read_text(encoding="utf-8")
    assert sql.count(str(DEFAULT_COLLECTION_ID)) == 2  # collection row and column default


def test_ingestion_endpoints_are_registered():
    paths = main.app.openapi()["paths"]
    routes = {(method.upper(), path) for path, methods in paths.items() for method in methods}
    expected = {
        ("GET", "/api/documents"),
        ("POST", "/api/documents"),
        ("POST", "/api/documents/url"),
        ("POST", "/api/documents/text"),
        ("POST", "/api/documents/reindex"),
        ("GET", "/api/documents/options"),
        ("GET", "/api/documents/tags"),
        ("GET", "/api/documents/{document_id}"),
        ("PATCH", "/api/documents/{document_id}"),
        ("DELETE", "/api/documents/{document_id}"),
        ("POST", "/api/documents/{document_id}/reindex"),
        ("POST", "/api/documents/{document_id}/retry"),
        ("GET", "/api/documents/{document_id}/text"),
        ("GET", "/api/documents/{document_id}/file"),
        ("GET", "/api/documents/{document_id}/stats"),
        ("GET", "/api/documents/{document_id}/chunks"),
        ("GET", "/api/chunks/{chunk_id}"),
        ("GET", "/api/collections"),
        ("POST", "/api/collections"),
        ("GET", "/api/collections/{collection_id}"),
        ("PATCH", "/api/collections/{collection_id}"),
        ("DELETE", "/api/collections/{collection_id}"),
        ("POST", "/api/collections/{collection_id}/documents"),
    }
    assert expected <= routes
    for name in ("documents", "chunks", "collections"):
        assert name not in main.app.state.router_errors


def test_clean_tags_treats_turkish_i_variants_as_duplicates():
    from app.ingest import store

    assert store.clean_tags(["İK", "politika", "ik", "IK", "ık"]) == ["İK", "politika"]
