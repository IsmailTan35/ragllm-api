"""Citation marker extraction and warning generation (needs no LLM or database)."""

from app.rag import generation


def test_extracts_single_list_and_range_markers():
    answer = "İade 14 gündür [1]. Kargo ücretsizdir [2, 3]. Ayrıntı [4-6] içinde; tekrar [1]."
    assert generation.extract_citations(answer, 6) == {"used": [1, 2, 3, 4, 5, 6], "invalid": []}


def test_numbers_outside_source_list_are_invalid():
    result = generation.extract_citations("Doğru [2], uydurma [7] ve [0]; karışık [1;9].", 3)
    assert result == {"used": [1, 2], "invalid": [0, 7, 9]}


def test_non_citation_brackets_are_ignored():
    answer = "Dizi [a], boş [], yıl [2026 yılı] ve çok haneli [12345] atıf değildir."
    assert generation.extract_citations(answer, 5) == {"used": [], "invalid": []}


def test_spaces_inside_brackets_are_tolerated():
    assert generation.extract_citations("Bkz. [ 2 ] ve [1 , 3].", 3)["used"] == [1, 2, 3]


def test_no_sources_makes_every_marker_invalid():
    assert generation.extract_citations("Cevap [1].", 0) == {"used": [], "invalid": [1]}


def test_strip_citations_removes_markers_only():
    assert generation.strip_citations("14 ay [1], 4 ay [2, 3].").split() == ["14", "ay", ",", "4", "ay", "."]


def test_mark_used_sources_adds_flag_without_touching_other_fields():
    sources = [{"n": 1, "filename": "a.md"}, {"n": 2, "filename": "b.md"}]
    marked = generation.mark_used_sources(sources, [2])
    assert marked == [{"n": 1, "filename": "a.md", "used": False}, {"n": 2, "filename": "b.md", "used": True}]
    assert "used" not in sources[0]


def test_warnings_cover_invalid_citations_numbers_and_codes():
    warnings = generation.build_warnings(
        {"used": [1], "invalid": [7]},
        [{"kind": "number", "value": "12"}, {"kind": "code", "value": "XR-9999"}],
    )
    assert [(w["type"], w["value"]) for w in warnings] == [
        ("invalid_citation", 7),
        ("unsupported_number", "12"),
        ("unsupported_code", "XR-9999"),
    ]
    assert all(w["message"] for w in warnings)


def test_no_answer_detection_needs_phrase_and_no_citation():
    assert generation.looks_like_no_answer("Bu bilgi yüklenen belgelerde bulunmuyor.", [])
    assert generation.looks_like_no_answer("This information is not available in the documents.", [])
    # An answer that cites a source does not count as "not found".
    assert not generation.looks_like_no_answer("Garanti kapsamında bulunmuyor [2].", [2])
    assert not generation.looks_like_no_answer("İade süresi 14 gündür.", [])
