"""Rule-based answer checks: number/code matching, citations, numbers not in the context, abstention, language."""

import pytest

from app.evaluation import checks


def test_extract_numbers_skips_citations_and_codes():
    text = "XR-2040 için pil ömrü 14 aydır [1]. MK-SEC-2026-014, 4.1.3 sürümünde giderildi [2, 3]. IP65, PM2.5."
    assert checks.extract_numbers(text) == ["14", "4.1.3"]


def test_extract_numbers_formats():
    assert checks.extract_numbers("1.500 TL, ±0,3 °C, saat 10.00'a kadar, %15.") == ["1.500", "0,3", "10.00", "15"]
    assert checks.extract_numbers("1. Aç\n2) Kapat\n3 gün bekle", skip_list_markers=True) == ["3"]


@pytest.mark.parametrize(
    ("answer", "fact", "expected"),
    [
        ("İade süresi 14 takvim günüdür [1].", "14", True),
        ("İade süresi 140 gündür.", "14", False),
        ("2014 yılında", "14", False),
        ("Yalnızca [14] numaralı kaynak.", "14", False),  # a citation number is not a number
        ("XR-2040'ın pili", "2040", False),  # a digit inside a code is not a number
        ("Limit 4,500 TL.", "4500", True),
        ("Kargo 1.500 TL üzeri ücretsiz.", "1500", True),
        ("Her saat 1,5 saat izin sayılır.", "1.5", True),
        ("En geç saat 10:00'a kadar.", "10.00", True),
        ("Sürüm 3.8.5 gerekir.", "3.8.5", True),
        ("Sürüm 3.8 gerekir.", "3.8.5", False),
        ("Üç gün uzaktan çalışılabilir.", "3", True),  # number written out in words
        ("Up to three days per week.", "3", True),
        ("Bir gün izin verilir.", "1", False),  # "bir" may also be the indefinite article: not counted as a written 1
        ("Report it on the same day.", "10", False),  # English "on" is not Turkish 10
        ("Renk gridir.", "gri", True),
        ("GRAY modeli", "gray", True),
        ("IP65 koruma sınıfı", "ip65", True),
        ("İade ve Değişim Politikası", "iade ve değişim", True),  # İ/ı folding
    ],
)
def test_fact_present(answer, fact, expected):
    assert checks.fact_present(answer, fact) is expected


def test_check_facts_alternatives_and_missing():
    key_facts = [["36", "3 yıl"], ["12"]]
    assert checks.check_facts("Pil 36 saat dayanır, garantisi 12 aydır.", key_facts)["ok"] is True
    partial = checks.check_facts("Pil 36 saat dayanır.", key_facts)
    assert partial == {"total": 2, "matched": 1, "missing": ["12"], "ok": False}
    wrong = checks.check_facts("Pil 22 saat dayanır.", key_facts)
    assert (wrong["matched"], wrong["ok"]) == (0, False)
    assert checks.check_facts("herhangi", [])["ok"] is False


def test_extract_key_facts_from_reference():
    assert checks.extract_key_facts("GW-500 firmware 4.1.3 sürümünde, 30 Haziran 2027'de.") == [
        ["GW-500"],
        ["4.1.3"],
        ["30"],
        ["2027"],
    ]
    assert checks.extract_key_facts("Turuncu.") == []


def test_parse_citations():
    assert checks.parse_citations("A [1]. B [2][3]. C [1, 4]. D [5-7].") == [1, 2, 3, 4, 5, 6, 7]
    assert checks.parse_citations("atıf yok, [not] da değil") == []


def test_citation_segments_attach_to_preceding_text():
    segments = checks.citation_segments("İade 14 gündür [1]. Kurumsal için 30 gündür [2], [3]. Son not.")
    assert [(text.strip(" ."), numbers) for text, numbers in segments] == [
        ("İade 14 gündür", [1]),
        ("Kurumsal için 30 gündür", [2, 3]),
        ("Son not", []),
    ]


HITS = [
    {"filename": "iade.md", "content": "Bireysel müşteriler 14 takvim günü içinde iade edebilir."},
    {"filename": "iade.md", "content": "Kurumsal müşteriler için bu süre 30 takvim günüdür."},
    {"filename": "sss.txt", "content": "Kargo ücreti 89 TL."},
]
CASE = {
    "expected_files": ["iade.md"],
    "key_facts": [["14"], ["30"]],
    "evidence": ["14 takvim günü", "30 takvim günüdür"],
}


def test_citations_correct():
    result = checks.check_citations("Bireysel için 14 gün [1], kurumsal için 30 gün [2].", HITS, CASE)
    assert result["cited"] == [1, 2]
    assert result["precision"] == 1.0
    assert result["fact_support"] == {"total": 2, "supported": 2, "uncited": 0}
    assert result["ok"] is True


def test_citation_points_to_wrong_chunk():
    # The 30 is not in chunk number [3].
    result = checks.check_citations("Bireysel için 14 gün [1], kurumsal için 30 gün [3].", HITS, CASE)
    assert result["fact_support"] == {"total": 2, "supported": 1, "uncited": 0}
    assert result["precision"] == 0.5
    assert result["ok"] is False


def test_citation_out_of_range_and_missing():
    invalid = checks.check_citations("14 gün [7].", HITS, CASE)
    assert invalid["invalid"] == [7]
    assert invalid["ok"] is False

    none = checks.check_citations("İade süresi 14 gündür.", HITS, CASE)
    assert none["has_citation"] is False
    assert none["fact_support"]["uncited"] == 1
    assert none["ok"] is False


def test_citation_without_key_facts_uses_evidence():
    case = {"expected_files": ["iade.md"], "evidence": ["14 takvim günü"], "key_facts": []}
    assert checks.check_citations("Süre politikada yazıyor [1].", HITS, case)["ok"] is True
    assert checks.check_citations("Süre politikada yazıyor [3].", HITS, case)["ok"] is False
    # Neither an excerpt nor an expected document: cannot be measured.
    assert checks.check_citations("Bir şey [1].", HITS, {"key_facts": []})["ok"] is None


def test_ungrounded_numbers():
    assert checks.ungrounded_numbers("İade süresi 14 gündür [1].", HITS) == []
    # The model found the right chunk but reported the number wrong.
    assert checks.ungrounded_numbers("İade süresi 15 gündür [1], kargo 89 TL.", HITS) == ["15"]
    # Numbers in the question and list item numbers are not counted.
    assert checks.ungrounded_numbers("1. adım: 20 gün bekleyin", HITS, question="20 gün yeter mi?") == []
    # A number written out in words in the context counts as found.
    hits = [{"content": "Yedi gün içinde kargoya verilmeyen talepler iptal edilir."}]
    assert checks.ungrounded_numbers("7 gün içinde kargoya verilmeli.", hits) == []


@pytest.mark.parametrize(
    "answer",
    [
        "Bu bilgi yüklenen belgelerde bulunmuyor.",
        "Belgelerde annelik izni hakkında bilgi yer almamaktadır.",
        "Kurumsal planın ücreti belirtilmemiştir.",
        "Bağlamda bu konudan bahsedilmiyor.",
        "The documents do not mention taxi rides.",
        "This information is not available in the provided context.",
        "I cannot find the operating altitude in the documents.",
        "There is no information about the CEO.",
    ],
)
def test_abstention_detected(answer):
    assert checks.is_abstention(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        "İade süresi 14 takvim günüdür [1].",
        "Aylık planlar iade edilmez [2].",
        "The warranty period is 36 months [1].",
        "Kişiye özel lazer baskılı cihazlar iade alınmaz [1].",
    ],
)
def test_normal_answer_is_not_abstention(answer):
    assert checks.is_abstention(answer) is False


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("İade süresi 14 takvim günüdür ve bu süre içinde ürün geri gönderilebilir.", "tr"),
        ("The warranty period is 36 months for the industrial monitor.", "en"),
        ("Bu bilgi belgelerde bulunmuyor.", "tr"),
        ("XR-2040 [1]", "unknown"),
        ("", "unknown"),
        ("Port 8883 must be allowed for the gateway [1].", "en"),
    ],
)
def test_detect_language(text, language):
    assert checks.detect_language(text) == language
