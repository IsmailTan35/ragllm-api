"""Format of the evaluation questions and JSONL parsing (pure; no database or network).

One line (only `question` is required):

    {"question": "...",                      question text
     "expected_file": "a.md",                expected document (old format; single document)
     "expected_files": ["a.md", "b.md"],     questions whose answer is in several documents
     "expected_page": 2,                     optional page
     "expected_answer": "...",               short reference answer
     "type": "multi_doc",                    question type label (for the breakdown)
     "lang": "tr",                           language of the question (guessed from the text if not given)
     "answerable": false,                    question whose answer is not in the documents (expected: abstain)
     "key_facts": [["14"], ["gri","gray"]],  numbers/codes/phrases the answer must contain; inner list = alternatives
     "evidence": ["... document quote ..."],  quotes identifying the chunk with the answer (chunk-level measurement)
     "id": "q01"}

`expected_file` and `expected_files` can be given together; their union is used (the old script reads only
`expected_file`). If `key_facts` is not given, the numbers and codes in the reference answer are extracted
automatically.
"""

import json
from typing import Any

from . import checks

QUESTION_TYPES = (
    "same_words",  # asked with the words in the document
    "paraphrase",  # asked with different words
    "code",  # product code, error code, version number
    "cross_lingual",  # Turkish question–English document or the reverse
    "inflected",  # with inflected / derived words
    "multi_part",  # two separate facts from one document
    "multi_doc",  # answer in two separate documents
    "unanswerable",  # answer not in the documents
)
TYPE_LABELS = {
    "same_words": "same words",
    "paraphrase": "different words",
    "code": "code / number",
    "cross_lingual": "cross-lingual",
    "inflected": "inflected",
    "multi_part": "multi-part",
    "multi_doc": "multi-document",
    "unanswerable": "unanswerable",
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
    """Invalid dataset line; the message includes the line number."""


def _str_list(value: Any, field: str, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise DatasetError(f"{where}: `{field}` must be a string or a list of strings")
    return [v.strip() for v in value]


def _key_facts(value: Any, where: str) -> list[list[str]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise DatasetError(f"{where}: `key_facts` must be a list")
    out: list[list[str]] = []
    for item in value:
        alternatives = _str_list(item, "key_facts", where)
        if alternatives:
            out.append(alternatives)
    return out


def normalize_case(raw: Any, position: int, line: int | None = None) -> dict:
    """Converts a raw JSON object to the common question dict; raises `DatasetError` if it is invalid.

    `position` is the question's order in the set, `line` (if given) the file line shown in the error message.
    """
    where = f"line {line or position}"
    if not isinstance(raw, dict):
        raise DatasetError(f"{where}: expected a JSON object")
    question = raw.get("question")
    if not isinstance(question, str) or not question.strip():
        raise DatasetError(f"{where}: `question` cannot be empty")
    question = question.strip()

    files = _str_list(raw.get("expected_file"), "expected_file", where)
    for name in _str_list(raw.get("expected_files"), "expected_files", where):
        if name not in files:
            files.append(name)

    page = raw.get("expected_page")
    if page is not None and (isinstance(page, bool) or not isinstance(page, int)):
        raise DatasetError(f"{where}: `expected_page` must be an integer")

    answer = raw.get("expected_answer")
    if answer is not None and not isinstance(answer, str):
        raise DatasetError(f"{where}: `expected_answer` must be a string")
    answer = (answer or "").strip() or None

    qtype = raw.get("type", raw.get("question_type"))
    if qtype is not None and (not isinstance(qtype, str) or not qtype.strip() or len(qtype) > 50):
        raise DatasetError(f"{where}: `type` must be a short string")

    answerable = raw.get("answerable")
    if answerable is None:
        # Old format: treat as answerable if there is an expected document or no expectation at all.
        answerable = not (qtype == "unanswerable")
    if not isinstance(answerable, bool):
        raise DatasetError(f"{where}: `answerable` must be true/false")
    if not answerable and files:
        raise DatasetError(f"{where}: an unanswerable question cannot have expected documents")

    key_facts = _key_facts(raw.get("key_facts"), where)
    if key_facts is None and answerable and answer:
        key_facts = checks.extract_key_facts(answer)

    language = raw.get("lang", raw.get("language"))
    if language is not None and not isinstance(language, str):
        raise DatasetError(f"{where}: `lang` must be a string")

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
    """Converts JSONL text to a list of questions. Empty lines are skipped; the BOM is stripped."""
    cases: list[dict] = []
    for number, line in enumerate(text.lstrip("\ufeff").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except ValueError as exc:
            raise DatasetError(f"line {number}: invalid JSON ({exc})") from exc
        cases.append(normalize_case(raw, len(cases) + 1, number))
        if len(cases) > MAX_QUESTIONS:
            raise DatasetError(f"At most {MAX_QUESTIONS} questions can be imported")
    return cases


def parse_items(items: list[Any]) -> list[dict]:
    """List of questions from ready JSON objects (`questions` in the API body)."""
    if len(items) > MAX_QUESTIONS:
        raise DatasetError(f"At most {MAX_QUESTIONS} questions can be imported")
    return [normalize_case(raw, position) for position, raw in enumerate(items, start=1)]


def to_jsonl_record(case: dict) -> dict:
    """Converts the question to the line format `parse_jsonl` can read back (and the old script understands too)."""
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
