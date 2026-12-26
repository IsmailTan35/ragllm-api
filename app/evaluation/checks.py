"""Rule-based answer checks (pure; no LLM, database or network).

Because a small local model cannot compare numbers reliably as a judge, the number, code, citation,
abstention and language checks are done here with plain-text rules:

- `check_facts`        : does the number/code/phrase from the reference occur in the answer?
- `check_citations`    : are the `[n]` citations valid, and does the cited chunk contain that fact?
- `ungrounded_numbers` : which numbers in the answer are in none of the retrieved chunks?
- `is_abstention`      : did the model say "not in the documents"?
- `detect_language`    : is the text Turkish or English?
"""

import re

# [1], [1, 2], [1-3], [1][2]
CITATION_RE = re.compile(r"\[(\d{1,3}(?:\s*[,;\-–]\s*\d{1,3})*)\]")
NUMBER_RE = re.compile(r"\d+(?:[.,:]\d+)*")
# Tokens that start with a letter and contain a digit or hyphen: XR-2040, MK-SEC-2026-014, E-41, IP65, PM2.5, USB-C.
# The digits inside them do not count as a "number".
CODE_RE = re.compile(r"\b[^\W\d_]+(?:-[^\W_]+)+\b|\b[^\W\d_]+\d[\w.]*\b")
# Narrower code pattern for automatic key fact extraction (uppercase codes).
_STRICT_CODE_RE = re.compile(r"\b[A-Z]{1,6}(?:-[A-Z0-9]+)+\b|\b[A-Z]{1,6}\d+\b")
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+")
_LIST_MARKER_RE = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")

# Spelled-out numbers (in folded form). 1 is left out on purpose: "bir" and "one/a" also occur as indefinite articles.
_NUMBER_WORDS: dict[str, tuple[str, ...]] = {
    "2": ("iki", "two"),
    "3": ("üç", "three"),
    "4": ("dört", "four"),
    "5": ("beş", "five"),
    "6": ("altı", "six"),
    "7": ("yedi", "seven"),
    "8": ("sekiz", "eight"),
    "9": ("dokuz", "nine"),
    # "on" (10) is left out on purpose: it collides with the English preposition "on".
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
    """Simplifies text for comparison: lowercase, no Turkish I/İ/ı difference, single spaces."""
    text = text.replace("İ", "i").replace("I", "i").lower().replace("ı", "i").replace("i̇", "i")
    text = text.replace("’", "'").replace("`", "'")
    return " ".join(text.split())


def strip_citations(text: str) -> str:
    return CITATION_RE.sub(" ", text)


def number_variants(token: str) -> set[str]:
    """Equivalent spellings of a number: `1.500`/`1,500`/`1500`, `1,5`/`1.5`, `10.00`/`10:00`/`10`."""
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
    """Numbers in the text (excluding citation numbers and digits inside codes), in order of occurrence."""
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
    """Does `alternative` occur in the text? Numbers as tokens (14 is not matched inside 140), others as substrings."""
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
    """Extracts the numbers and codes to check from the reference answer (used when `key_facts` is not given)."""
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
    """Does each key fact (one of its alternatives) occur in the answer?"""
    missing = [alts[0] for alts in key_facts if not any_present(answer, alts)]
    total = len(key_facts)
    return {
        "total": total,
        "matched": total - len(missing),
        "missing": missing,
        "ok": total > 0 and not missing,
    }


# ---------------------------------------------------------------- citations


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
    """Citation numbers in the answer, in order of first occurrence and without duplicates."""
    seen: list[int] = []
    for match in CITATION_RE.finditer(answer):
        for n in _expand_group(match.group(1)):
            if n not in seen:
                seen.append(n)
    return seen


def citation_segments(answer: str) -> list[tuple[str, list[int]]]:
    """Splits the answer into (text, citations attached to that text) segments.

    A citation group belongs to the text before it (after the previous citation). Adjacent groups
    (`[1][2]`, `[1], [2]`) are merged. Text left after the last citation is a segment with no citation.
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
    """Does the chunk contain the answer? Uses the quote (`evidence`) if defined, otherwise the expected document."""
    evidence = case.get("evidence") or []
    if evidence:
        return any(has_evidence(hit.get("content") or "", e) for e in evidence)
    return hit.get("filename") in (case.get("expected_files") or [])


def check_citations(answer: str, hits: list[dict], case: dict) -> dict:
    """Correctness of the citations.

    - `invalid`: numbers outside the range of retrieved chunks.
    - `precision`: share of the cited chunks that contain the answer (by the quote or the expected document).
    - `fact_support`: for each key fact that occurs in the answer, does at least one of the citations
      attached to that sentence point to a chunk containing the fact? (`total` is the number of facts
      found in the answer.)
    - `ok`: there are citations, all are valid and (if there are key facts) each is tied to the right chunk;
      with no key facts, at least one of the cited chunks contains the answer. None if it cannot be measured.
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
    """Numbers that occur in the answer but in none of the retrieved chunks (or the question).

    Catches a small model finding the right chunk but misreporting the number. List numbers (`1.`, `2)`)
    are not counted; numbers spelled out in the context ("yedi gün" → 7) count as found.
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


# ---------------------------------------------------------------- abstention and language

_ABSTAIN_PATTERNS = [
    # Turkish (folded: ı→i)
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
    # English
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
    """Does the answer say the information is not in the documents? (Pattern matching; limits: eval/README.md)"""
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
    """'tr', 'en' or 'unknown'. Stop word count and Turkish-specific letters; codes and citations are dropped."""
    cleaned = CODE_RE.sub(" ", strip_citations(text))
    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return "unknown"
    tr = sum(1 for w in words if w in _TR_WORDS) + sum(1 for w in words if _TR_CHARS & set(w))
    en = sum(1 for w in words if w in _EN_WORDS)
    if tr == en:
        return "unknown"
    return "tr" if tr > en else "en"
