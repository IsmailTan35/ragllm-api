"""Kısa kod sorgusu tespiti: birebir kod aramasında anahtar kelime listesi öne alınır."""

import pytest

from app.rag import retrieval
from app.rag.retrieval import RankedList, fuse, is_code_query


@pytest.mark.parametrize(
    "text",
    [
        "RMA-4471", "ERR-7Q42", "XR2040", "xr-2040 pil", "v2.3.1 sürüm notları", "GW_500", "«RMA-4471»",
        "MK-XR2040-G hangi renk?", "MK-DIN35", "MK-SEC-2026-014",
    ],
)
def test_short_code_like_queries_are_detected(text):
    assert is_code_query(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "iade koşulları",
        "2024",
        "14 gün",
        "kargo",
        # Kod içerse de uzun, doğal dildeki soru: normal ağırlıklar geçerli.
        "XR-2040'ın pilleri kaç ay dayanır?",
        "What should I do when I see ERR-7Q42?",
    ],
)
def test_natural_language_queries_are_not_code_queries(text):
    assert not is_code_query(text)


def test_boosted_keyword_list_outranks_top_vector_hit():
    # Kod yalnızca "b" parçasında geçiyor; vektör araması onu 5. sıraya koymuş.
    vector = [("a", 0.9), ("c", 0.8), ("d", 0.7), ("e", 0.6), ("b", 0.5)]
    keyword = [("b", 1.0)]
    default = fuse(
        [
            RankedList("vector", retrieval.VECTOR_WEIGHT, vector),
            RankedList("keyword", retrieval.KEYWORD_WEIGHT, keyword),
        ]
    )
    boosted = fuse(
        [
            RankedList("vector", retrieval.VECTOR_WEIGHT, vector),
            RankedList("keyword", retrieval.CODE_KEYWORD_WEIGHT * retrieval.VECTOR_WEIGHT, keyword),
        ]
    )
    assert default[0]["id"] == "a"
    assert boosted[0]["id"] == "b"
