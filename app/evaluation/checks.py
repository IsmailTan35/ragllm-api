"""Kurala dayalı cevap kontrolleri (saf; LLM, veritabanı ve ağ yok).

Küçük bir yerel model hakem olarak sayıları güvenilir karşılaştıramadığı için sayı, kod, atıf,
çekimserlik ve dil kontrolleri burada düz metin kurallarıyla yapılır:

- `check_facts`        : referanstaki sayı/kod/ifade cevapta geçiyor mu?
- `check_citations`    : `[n]` atıfları geçerli mi, gösterdiği parça o bilgiyi içeriyor mu?
- `ungrounded_numbers` : cevaptaki hangi sayılar getirilen parçaların hiçbirinde yok?
- `is_abstention`      : model "belgelerde yok" dedi mi?
- `detect_language`    : metin Türkçe mi İngilizce mi?
"""

import re

# [1], [1, 2], [1-3], [1][2]
CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;\-–]\s*\d{1,3})*)\]")
NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")
# Harfle başlayıp rakam ya da tire içeren belirteçler: XR-2040, MK-SEC-2026-014, E-41, IP65, PM2.5, USB-C.
# Bunların içindeki rakamlar "sayı" sayılmaz.
CODE_RE = re.compile(r"\b[^\W\d_]+(?:-[^\W_]+)+\b|\b[^\W\d_]+\d[\w.]*\b")
# Otomatik anahtar bilgi çıkarımı için daha dar kod kalıbı (büyük harfli kodlar).
_STRICT_CODE_RE = re.compile(r"\b[A-Z]{1,6}(?:-[A-Z0-9]+)+\b|\b[A-Z]{1,6}\d+\b")
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")

# Yazıyla sayılar (katlanmış biçimde). 1 bilerek yok: "bir" ve "one/a" belirsiz tanımlık olarak da geçer.
_NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "2": ("iki", "two"),
    "3": ("üç", "three"),
    "4": ("dört", "four"),
    "5": ("beş", "five"),
    "6": ("altı", "six"),
    "7": ("yedi", "seven"),
    "8": ("sekiz", "eight"),
    "9": ("dokuz", "nine"),
    # "on" (10) bilerek yok: İngilizce "on" edatıyla karışır.
    "10": ("ten",),
    "11": ("on bir", "eleven"),
    "12": ("on iki", "twelve"),
    "15": ("on beş", "fifteen"),
    "20": ("yirmi", "twenty"),
    "30": ("otuz", "thirty"),
    "40": ("kırk", "forty"),
    "50": ("elli", "fifty"),
    "60": ("altmış", "sixty"),
    "90": ("doksan", "ninety"),
}


def fold(text: str) -> str:
    """Karşılaştırma için metni sadeleştirir: küçük harf, Türkçe I/İ/ı farkı yok, tek boşluk."""
    text = text.replace("İ", "i").replace("I", "i").lower().replace("ı", "i").replace("i̇", "i")
    text = text.replace("’", "'").replace("`", "'")
    return " ".join(text.split())


def strip_citations(text: str) -> str:
    return CITATION_RE.sub(" ", text)


def number_variants(token: str) -> set[str]:
    """Bir sayının eşdeğer yazımları: `1.500`/`1,500`/`1500`, `1,5`/`1.5`, `10.00`/`10:00`/`10`."""
    token = token.strip(".,:")
    variants = {token}
    if _THOUSANDS_RE.fullmatch(token):
        variants.add(re.sub(r"[.,]", "", token))
    unified = token.replace(",", ".").replace(":", ".")
    variants.add(unified)
    if re.fullmatch(r"\d+\.\d+", unified):
        trimmed = unified.rstrip("0").rstrip(".")
        variants.add(trimmed or "0")
    return variants


def extract_numbers(text: str, skip_list_markers: bool = False) -> list[str]:
    """Metindeki sayılar (atıf numaraları ve kodların içindeki rakamlar hariç), geçtiği sırayla."""
    text = strip_citations(text)
    if skip_list_markers:
        text = _LIST_MARKER_RE.sub(" ", text)
    text = CODE_RE.sub(" ", text)
    return [m.group(0).strip(".,:") for m in NUMBER_RE.finditer(text)]


def _number_set(text: str) -> set[str]:
    out: set[str] = set()
    for token in extract_numbers(text):
        out |= number_variants(token)
    return out


def _has_number_word(folded: str, number: str) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(fold(w))}(?!\w)", folded) for w in _NUMBER_WORDS.get(number, ()))


def is_numeric(value: str) -> bool:
    return NUMBER_RE.fullmatch(value.strip()) is not None


def fact_present(text: str, alternative: str) -> bool:
    """`alternative` metinde geçiyor mu? Sayılar belirteç olarak (14, 140 içinde aranmaz), diğerleri alt dizi."""
    alternative = alternative.strip()
    if is_numeric(alternative):
        wanted = number_variants(alternative)
        if wanted & _number_set(text):
            return True
        return any(_has_number_word(fold(strip_citations(text)), w) for w in wanted)
    return fold(alternative) in fold(strip_citations(text))


def any_present(text: str, alternatives: list[str]) -> bool:
    return any(fact_present(text, alt) for alt in alternatives)


def extract_key_facts(expected_answer: str, limit: int = 8) -> list[list[str]]:
    """Referans cevaptan kontrol edilecek sayı ve kodları çıkarır (`key_facts` verilmemişse kullanılır)."""
    facts: list[list[str]] = []
    seen: set[str] = set()
    codes = [m.group(0) for m in _STRICT_CODE_RE.finditer(expected_answer)]
    for token in codes + extract_numbers(expected_answer):
        key = fold(token)
        if key not in seen:
            seen.add(key)
            facts.append([token])
    return facts[:limit]


def check_facts(answer: str, key_facts: list[list[str]]) -> dict:
    """Her anahtar bilgi (seçeneklerinden biri) cevapta geçiyor mu?"""
    missing = [alts[0] for alts in key_facts if not any_present(answer, alts)]
    total = len(key_facts)
    return {
        "total": total,
        "matched": total - len(missing),
        "missing": missing,
        "ok": total > 0 and not missing,
    }


# ---------------------------------------------------------------- atıflar


def _expand_group(group: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        bounds = [int(x) for x in re.split(r"\s*[-–]\s*", part) if x]
        if len(bounds) == 2 and bounds[0] <= bounds[1] and bounds[1] - bounds[0] <= 20:
            numbers.extend(range(bounds[0], bounds[1] + 1))
        else:
            numbers.extend(bounds)
    return numbers


def parse_citations(answer: str) -> list[int]:
    """Cevaptaki atıf numaraları, ilk geçiş sırasıyla ve tekrarsız."""
    seen: list[int] = []
    for match in CITATION_RE.finditer(answer):
        for n in _expand_group(match.group(1)):
            if n not in seen:
                seen.append(n)
    return seen


def citation_segments(answer: str) -> list[tuple[str, list[int]]]:
    """Cevabı (metin, o metne iliştirilmiş atıflar) parçalarına böler.

    Bir atıf grubu, kendisinden önceki (bir önceki atıftan sonraki) metne aittir. Yan yana gelen
    gruplar (`[1][2]`, `[1], [2]`) birleştirilir. Son atıftan sonra kalan metin atıfsız bir parçadır.
    """
    segments: list[tuple[str, list[int]]] = []
    cursor = 0
    for match in CITATION_RE.finditer(answer):
        text = answer[cursor : match.start()]
        numbers = _expand_group(match.group(1))
        if segments and not re.search(r"\w", text):
            segments[-1] = (segments[-1][0], segments[-1][1] + [n for n in numbers if n not in segments[-1][1]])
        else:
            segments.append((text, numbers))
        cursor = match.end()
    tail = answer[cursor:]
    if re.search(r"\w", tail):
        segments.append((tail, []))
    return segments


def has_evidence(content: str, evidence: str) -> bool:
    return fold(evidence) in fold(content)


def chunk_is_relevant(hit: dict, case: dict) -> bool:
    """Parça cevabı içeriyor mu? Alıntı (`evidence`) tanımlıysa ona, değilse beklenen belgeye bakılır."""
    evidence = case.get("evidence") or []
    if evidence:
        return any(has_evidence(hit.get("content") or "", e) for e in evidence)
    return hit.get("filename") in (case.get("expected_files") or [])


def check_citations(answer: str, hits: list[dict], case: dict) -> dict:
    """Atıfların doğruluğu.

    - `invalid`: getirilen parça sayısının dışında kalan numaralar.
    - `precision`: atıf yapılan parçalardan cevabı içerenlerin oranı (alıntıya ya da beklenen belgeye göre).
    - `fact_support`: cevapta geçen her anahtar bilgi için, o cümleye iliştirilen atıflardan en az
      biri bu bilgiyi içeren parçayı mı gösteriyor? (`total` cevapta bulunan bilgi sayısıdır.)
    - `ok`: atıf var, hepsi geçerli ve (anahtar bilgi varsa) her biri doğru parçaya bağlanmış;
      anahtar bilgi yoksa atıf yapılan parçalardan en az biri cevabı içeriyor. Ölçülemiyorsa None.
    """
    cited = parse_citations(answer)
    invalid = [n for n in cited if not 1 <= n <= len(hits)]
    valid = [n for n in cited if 1 <= n <= len(hits)]
    has_target = bool(case.get("evidence") or case.get("expected_files"))

    precision = None
    if valid and has_target:
        precision = sum(1 for n in valid if chunk_is_relevant(hits[n - 1], case)) / len(valid)

    segments = citation_segments(answer)
    total = supported = uncited = 0
    for alternatives in case.get("key_facts") or []:
        containing = [(text, numbers) for text, numbers in segments if any_present(text, alternatives)]
        if not containing:
            continue
        total += 1
        if not any(numbers for _, numbers in containing):
            uncited += 1
            continue
        if any(
            any_present(hits[n - 1].get("content") or "", alternatives)
            for _, numbers in containing
            for n in numbers
            if 1 <= n <= len(hits)
        ):
            supported += 1

    if not cited:
        ok: bool | None = False if has_target or total else None
    elif invalid:
        ok = False
    elif total:
        ok = supported == total
    elif precision is not None:
        ok = precision > 0
    else:
        ok = None
    return {
        "cited": cited,
        "invalid": invalid,
        "has_citation": bool(cited),
        "precision": precision,
        "fact_support": {"total": total, "supported": supported, "uncited": uncited},
        "ok": ok,
    }


def ungrounded_numbers(answer: str, hits: list[dict], question: str = "") -> list[str]:
    """Cevapta geçip getirilen parçaların (ve sorunun) hiçbirinde bulunmayan sayılar.

    Küçük modelin doğru parçayı bulup sayıyı yanlış aktarmasını yakalar. Madde numaraları (`1.`, `2)`)
    sayılmaz; bağlamda yazıyla geçen sayılar ("yedi gün" → 7) bulunmuş kabul edilir.
    """
    context = "\n".join([question] + [hit.get("content") or "" for hit in hits])
    known = _number_set(context)
    folded_context = fold(context)
    out: list[str] = []
    for token in extract_numbers(answer, skip_list_markers=True):
        variants = number_variants(token)
        if variants & known or any(_has_number_word(folded_context, v) for v in variants):
            continue
        if token not in out:
            out.append(token)
    return out


# ---------------------------------------------------------------- çekimserlik ve dil

_ABSTAIN_PATTERNS = [
    # Türkçe (katlanmış: ı→i)
    r"bulunm(u|a)(yor|maktad|mi[sş])",
    r"yer alm(i|a)(yor|maktad|mi[sş])",
    r"belirtilm(i|e)(yor|mektedir|mi[sş])",
    r"bahsedilm(i|e)(yor|mektedir|mi[sş])",
    r"s[oö]z edilm(i|e)(yor|mektedir|mi[sş])",
    r"de[gğ]inilm(i|e)(yor|mektedir|mi[sş])",
    r"bilgi verilm(i|e)(yor|mektedir|mi[sş])",
    r"bulunamad",
    r"rastlanm(i|a)",
    r"yazm(i|a)(yor|maktad)",
    r"i[cç]erm(i|e)(yor|mektedir)",
    r"bilgi (yok|mevcut de[gğ]il)",
    r"mevcut de[gğ]il",
    r"bilgim yok",
    r"bilmiyorum",
    r"(cevap|yanit) veremiyorum",
    r"bilgiye ula[sş]ilam",
    # İngilizce
    r"\b(is|are|was|were) not (found|mentioned|provided|specified|stated|included|available|listed|given)",
    r"\b(is|are)n't (found|mentioned|provided|specified|stated|included|available|listed|given)",
    r"\b(does|do|did) not (contain|mention|specify|state|provide|include|say|list|give)",
    r"\b(doesn't|don't|didn't) (contain|mention|specify|state|provide|include|say|list|give)",
    r"\bno (information|mention|details?|data)\b",
    r"\bnot (found|mentioned|specified|stated|available|provided) in\b",
    r"\b(cannot|can't|could not|couldn't|unable to) (find|answer|determine|locate)",
    r"\bi (don't|do not) know\b",
    r"\bnot in the (provided |uploaded )?(documents?|context)",
]
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS))


def is_abstention(answer: str) -> bool:
    """Cevap, bilginin belgelerde olmadığını söylüyor mu? (Kalıp eşleştirme; bkz. sınırlar: eval/README.md)"""
    return _ABSTAIN_RE.search(fold(answer)) is not None


_TR_WORDS = frozenset(
    "ve bir bu için ile de da olan olarak değil ne kaç mi mı mu mü nedir hangi içinde kadar veya gibi ise "
    "sonra önce en çok daha her ya ancak göre gün iş ay yıl saat nasıl neden kim var yok olur olmalı "
    "edilir yapılır sürede tarafından üzere ayrıca bilgi belgelerde".split()
)
_EN_WORDS = frozenset(
    "the is are of to and in for a an it this that with be on not must can what how which does do will "
    "from by at or as has have been was were if after before than per only also no yes there their its "
    "should information documents".split()
)
_TR_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")
_WORD_RE = re.compile(r"[^\W\d_]+")


def detect_language(text: str) -> str:
    """'tr', 'en' ya da 'unknown'. Durak kelime sayımı ve Türkçe'ye özgü harfler; kodlar ve atıflar atılır."""
    cleaned = CODE_RE.sub(" ", strip_citations(text))
    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return "unknown"
    tr = sum(1 for w in words if w in _TR_WORDS) + sum(1 for w in words if _TR_CHARS & set(w))
    en = sum(1 for w in words if w in _EN_WORDS)
    if tr == en:
        return "unknown"
    return "tr" if tr > en else "en"
