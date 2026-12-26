"""Numeric fidelity check: do the numbers and codes in the answer appear in the retrieved chunks?"""

from app.rag import generation

XR = (
    "Cihaz 2 adet AA lityum pille çalışır. Varsayılan ölçüm aralığında pil ömrü yaklaşık 14 aydır. "
    "Aralık 1 dakikaya indirilirse pil ömrü yaklaşık 4 aya düşer. Varsayılan ölçüm aralığı 5 dakikadır."
)
QUESTION = "XR-2040'ın pilleri kaç ay dayanır?"


def values(answer: str, *context: str) -> list[str]:
    return [item["value"] for item in generation.check_numbers(answer, list(context))]


def test_correct_answer_has_no_warnings():
    answer = "XR-2040'ın pilleri varsayılan aralıkta yaklaşık 14 ay, 1 dakikalık aralıkta yaklaşık 4 ay dayanır [1]."
    assert generation.check_numbers(answer, [XR, QUESTION]) == []


def test_wrong_number_is_reported():
    answer = "XR-2040'ın pilleri yaklaşık 12 ay dayanır [1]."
    assert generation.check_numbers(answer, [XR, QUESTION]) == [{"kind": "number", "value": "12"}]


def test_citation_markers_and_list_numbering_are_not_numbers():
    answer = "1. Pil ömrü 14 aydır [3].\n2. Kısa aralıkta 4 aydır [6].\n3) Piller AA tipidir [7, 8]."
    assert values(answer, XR) == []


def test_unknown_code_is_reported_and_known_code_matches_case_insensitively():
    context = "Hata ERR-7Q42 görülürse MK-DIN35 rayını kontrol edin. Koruma sınıfı IP30."
    assert values("err-7q42 hatasında MK-DIN35 rayına bakın; sınıf IP30.", context) == []
    found = generation.check_numbers("ERR-7Q43 hatasında IP67 gerekir.", [context])
    assert found == [{"kind": "code", "value": "ERR-7Q43"}, {"kind": "code", "value": "IP67"}]


def test_code_must_match_as_a_whole_word():
    # "XR-204" is not accepted just because it appears inside "XR-2040".
    assert values("XR-204 modeli.", "XR-2040 modeli.") == ["XR-204"]


def test_decimal_and_thousand_separators_are_equivalent():
    context = "Doğruluk ±0,3 °C. Ücret 1.200 TL. Ağırlık 148 gram. Sürüm 5.2."
    assert values("Doğruluk 0.3 derecedir, ücret 1200 TL, ağırlık 148,0 gram, Bluetooth 5.2.", context) == []
    assert values("Doğruluk 0,5 derecedir.", context) == ["0,5"]


def test_number_words_in_context_count_as_digits():
    assert values("Ofis çalışanları haftada 2 gün evden çalışabilir.", "Haftada iki gün uzaktan çalışılabilir.") == []
    assert values("Up to 3 days.", "Staff may work from home three days per week.") == []


def test_numbers_repeated_from_the_question_are_allowed():
    assert values("2026 yılı için bilgi bulunmuyor.", "İzin süresi 14 gündür.", "2026 yılında izin kaç gün?") == []
    assert values("2026 yılı için bilgi bulunmuyor.", "İzin süresi 14 gündür.") == ["2026"]


def test_compound_values_are_checked_part_by_part():
    context = "Destek hattı 09:00 ile 18:00 arasında açıktır. Açık MK-SEC-2026-014 sürüm 4.2.1 ile giderildi."
    assert values("Hat 09:00-18:00 arası açık; MK-SEC-2026-014, 4.2.1 sürümünde giderildi.", context) == []
    assert values("Hat 08:30'da açılır.", context) == ["08:30"]


def test_attached_units_use_the_numeric_part():
    assert values("Yaklaşık 40m menzil, 868MHz frekans.", "Menzil 40 metre, frekans 868 MHz.") == []
    assert values("Yaklaşık 45m menzil.", "Menzil 40 metre.") == ["45m"]


def test_each_value_is_reported_once_in_order_of_appearance():
    assert values("Önce 99, sonra 77, yine 99.", "Değer 14.") == ["99", "77"]


def test_turkish_suffix_after_apostrophe_does_not_break_matching():
    assert values("XR-2040'ın pil ömrü 14'tür.", XR, QUESTION) == []
