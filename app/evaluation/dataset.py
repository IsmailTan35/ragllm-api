"""Değerlendirme sorularının biçimi ve JSONL ayrıştırma (saf; veritabanı ve ağ yok).

Bir satır (yalnızca `question` zorunludur):

    {"question": "...",                      soru metni
     "expected_file": "a.md",                beklenen belge (eski biçim; tek belge)
     "expected_files": ["a.md", "b.md"],     cevabı birden çok belgede olan sorular
     "expected_page": 2,                     isteğe bağlı sayfa
     "expected_answer": "...",               kısa referans cevap
     "type": "multi_doc",                    soru türü etiketi (kırılım için)
     "lang": "tr",                           sorunun dili (verilmezse metinden tahmin edilir)
     "answerable": false,                    cevabı belgelerde olmayan soru (beklenen: çekimser kalma)
     "key_facts": [["14"], ["gri","gray"]],  cevapta geçmesi gereken sayı/kod/ifadeler; iç liste = seçenekler
     "evidence": ["... belge alıntısı ..."],  cevabı içeren parçayı tanıtan alıntılar (parça düzeyi ölçüm)
     "id": "q01"}

`expected_file` ile `expected_files` birlikte verilebilir; birleşimleri alınır (eski betik yalnızca
`expected_file` okur). `key_facts` verilmezse referans cevaptaki sayı ve kodlar kendiliğinden çıkarılır.
"""

import json
from typing import Any

from . import checks

QUESTION_TYPES = (
    "same_words",  # belgedeki kelimelerle sorulmuş
    "paraphrase",  # farklı kelimelerle sorulmuş
    "code",  # ürün kodu, hata kodu, sürüm numarası
    "cross_lingual",  # Türkçe soru–İngilizce belge ya da tersi
    "inflected",  # çekim ekli / türemiş kelimelerle
    "multi_part",  # tek belgeden iki ayrı bilgi
    "multi_doc",  # cevabı iki ayrı belgede
    "unanswerable",  # cevabı belgelerde yok
)
TYPE_LABELS = {
    "same_words": "aynı kelimelerle",
    "paraphrase": "farklı kelimelerle",
    "code": "kod / numara",
    "cross_lingual": "diller arası",
    "inflected": "çekim ekli",
    "multi_part": "çok parçalı",
    "multi_doc": "çok belgeli",
    "unanswerable": "cevapsız",
}
MAX_QUESTIONS = 2000

_KNOWN = {
    "question",
    "expected_file",
    "expected_files",
    "expected_page",
    "expected_answer",
    "type",
    "question_type",
    "lang",
    "language",
    "answerable",
    "key_facts",
    "evidence",
    "id",
}


class DatasetError(ValueError):
    """Geçersiz veri kümesi satırı; mesaj satır numarasını içerir."""


def _str_list(value: Any, field: str, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise DatasetError(f"{where}: `{field}` metin ya da metin listesi olmalı")
    return [v.strip() for v in value]


def _key_facts(value: Any, where: str) -> list[list[str]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise DatasetError(f"{where}: `key_facts` liste olmalı")
    out: list[list[str]] = []
    for item in value:
        alternatives = _str_list(item, "key_facts", where)
        if alternatives:
            out.append(alternatives)
    return out


def normalize_case(raw: Any, position: int, line: int | None = None) -> dict:
    """Ham JSON nesnesini ortak soru sözlüğüne çevirir; hatalıysa `DatasetError` fırlatır.

    `position` sorunun kümedeki sırası, `line` (verilirse) hata mesajında gösterilecek dosya satırıdır.
    """
    where = f"satır {line or position}"
    if not isinstance(raw, dict):
        raise DatasetError(f"{where}: JSON nesnesi bekleniyor")
    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        raise DatasetError(f"{where}: `question` boş olamaz")
    question = question.strip()

    files = _str_list(raw.get("expected_file"), "expected_file", where)
    for name in _str_list(raw.get("expected_files"), "expected_files", where):
        if name not in files:
            files.append(name)

    page = raw.get("expected_page")
    if page is not None and (isinstance(page, bool) or not isinstance(page, int)):
        raise DatasetError(f"{where}: `expected_page` tam sayı olmalı")

    answer = raw.get("expected_answer")
    if answer is not None and not isinstance(answer, str):
        raise DatasetError(f"{where}: `expected_answer` metin olmalı")
    answer = (answer or "").strip() or None

    qtype = raw.get("type", raw.get("question_type"))
    if qtype is not None and (not isinstance(qtype, str) or not qtype.strip() or len(qtype) > 50):
        raise DatasetError(f"{where}: `type` kısa bir metin olmalı")

    answerable = raw.get("answerable")
    if answerable is None:
        # Eski biçim: beklenen belge varsa ya da hiçbir beklenti yoksa cevaplanabilir say.
        answerable = not (qtype == "unanswerable")
    if not isinstance(answerable, bool):
        raise DatasetError(f"{where}: `answerable` true/false olmalı")
    if not answerable and files:
        raise DatasetError(f"{where}: cevapsız soruda beklenen belge olamaz")

    key_facts = _key_facts(raw.get("key_facts"), where)
    if key_facts is None and answerable and answer:
        key_facts = checks.extract_key_facts(answer)

    language = raw.get("lang", raw.get("language"))
    if language is not None and not isinstance(language, str):
        raise DatasetError(f"{where}: `lang` metin olmalı")

    external_id = raw.get("id")
    return {
        "position": position,
        "external_id": str(external_id) if external_id is not None else None,
        "question": question,
        "expected_files": files,
        "expected_page": page,
        "expected_answer": answer,
        "question_type": qtype.strip() if qtype else None,
        "language": (language or checks.detect_language(question)).lower(),
        "answerable": answerable,
        "key_facts": key_facts or [],
        "evidence": _str_list(raw.get("evidence"), "evidence", where),
        "extra": {k: v for k, v in raw.items() if k not in _KNOWN},
    }


def parse_jsonl(text: str) -> list[dict]:
    """JSONL metnini soru listesine çevirir. Boş satırlar atlanır; BOM temizlenir."""
    cases: list[dict] = []
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise DatasetError(f"satır {number}: geçersiz JSON ({exc})") from exc
        cases.append(normalize_case(raw, len(cases) + 1, number))
        if len(cases) > MAX_QUESTIONS:
            raise DatasetError(f"En fazla {MAX_QUESTIONS} soru içe aktarılabilir")
    return cases


def parse_items(items: list[Any]) -> list[dict]:
    """Hazır JSON nesnelerinden (API gövdesindeki `questions`) soru listesi."""
    if len(items) > MAX_QUESTIONS:
        raise DatasetError(f"En fazla {MAX_QUESTIONS} soru içe aktarılabilir")
    return [normalize_case(raw, position) for position, raw in enumerate(items, start=1)]


def to_jsonl_record(case: dict) -> dict:
    """Soruyu, `parse_jsonl` ile geri okunabilen (ve eski betiğin de anlayacağı) satır biçimine çevirir."""
    files = case.get("expected_files") or []
    record: dict[str, Any] = {"question": case["question"], "expected_file": files[0] if files else None}
    if len(files) != 1:
        record["expected_files"] = files
    if case.get("expected_page") is not None:
        record["expected_page"] = case["expected_page"]
    if case.get("external_id"):
        record["id"] = case["external_id"]
    if case.get("question_type"):
        record["type"] = case["question_type"]
    if case.get("language"):
        record["lang"] = case["language"]
    if not case.get("answerable", True):
        record["answerable"] = False
    if case.get("expected_answer"):
        record["expected_answer"] = case["expected_answer"]
    if case.get("key_facts"):
        record["key_facts"] = case["key_facts"]
    if case.get("evidence"):
        record["evidence"] = case["evidence"]
    return record


def type_counts(cases: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        key = case.get("question_type") or "untyped"
        counts[key] = counts.get(key, 0) + 1
    return counts
