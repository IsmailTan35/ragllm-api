"""Scoring an answer: rule-based checks + judge verdict → final verdict and error types (pure).

Rule for the final correctness (`correct`):
- unanswerable question: correct if the model abstained;
- question with key facts (number/code/phrase): correct if all of them occur in the answer (the judge
  verdict is only reported; the small judge model is unreliable on numbers, see docs/evaluation-baseline.md);
- question without key facts: correct if the judge said "correct"; None (not measured) if the judge did not run.
"""

from . import checks

ERROR_LABELS = {
    "generation_error": "answer could not be generated (error)",
    "hallucination": "an answer was made up for an unanswerable question",
    "retrieval_miss": "search did not return the chunk containing the answer",
    "false_abstention": "said \"not in the documents\" although the information is in the context",
    "incomplete": "answer incomplete (some of the facts are present)",
    "wrong_fact": "context correct, reported fact wrong or missing",
    "ungrounded_number": "answer contains a number that is not in the context",
    "unfaithful": "judge: answer not supported by the context",
    "no_citation": "no source cited",
    "wrong_citation": "citation points to the wrong chunk or is invalid",
    "wrong_language": "answer is not in the language of the question",
}


PURE_ABSTENTION_CHARS = 250


def is_pure_abstention(answer: str) -> bool:
    """Is the answer only "this is not in the documents"? (short, no citations, no numbers, abstention pattern)"""
    return (
        len(answer) <= PURE_ABSTENTION_CHARS
        and checks.is_abstention(answer)
        and not checks.parse_citations(answer)
        and not checks.extract_numbers(answer)
    )


def score_answer(case: dict, answer: str, hits: list[dict], retrieval: dict | None, judge: dict | None) -> dict:
    """All measurements of one answer. `judge`: {"correctness": {...}, "faithfulness": {...}} or None."""
    answerable = bool(case.get("answerable", True))
    key_facts = case.get("key_facts") or []
    abstained = checks.is_abstention(answer)
    facts = checks.check_facts(answer, key_facts) if answerable and key_facts else None
    citations = checks.check_citations(answer, hits, case)
    if not answerable:
        # For an unanswerable question the right behaviour is an uncited "I don't know"; citations are not scored.
        citations["ok"] = None

    answer_language = checks.detect_language(answer)
    question_language = case.get("language") or checks.detect_language(case["question"])
    language_match = (
        None if "unknown" in (answer_language, question_language) else answer_language == question_language
    )

    verdict = ((judge or {}).get("correctness") or {}).get("verdict")
    if not answerable:
        correct: bool | None = abstained
    elif facts is not None:
        correct = facts["ok"]
    elif verdict:
        correct = verdict == "correct"
    else:
        correct = None

    return {
        "answerable": answerable,
        "correct": correct,
        "abstained": abstained,
        "facts": facts,
        "citations": citations,
        "ungrounded_numbers": checks.ungrounded_numbers(answer, hits, case["question"]),
        "answer_language": answer_language,
        "language_match": language_match,
        "judge": judge,
        "context_has_answer": bool(retrieval and retrieval.get("context_has_answer")),
    }


def error_tags(metrics: dict | None, error: str | None = None) -> list[str]:
    """Error types of a result (empty list: no problem). The first tag shows the root cause."""
    if error:
        return ["generation_error"]
    if not metrics:
        return []
    tags: list[str] = []
    citations = metrics.get("citations") or {}
    if not metrics["answerable"]:
        if not metrics["abstained"]:
            tags.append("hallucination")
    else:
        if metrics["correct"] is False:
            facts = metrics.get("facts") or {}
            if not metrics["context_has_answer"]:
                tags.append("retrieval_miss")
            elif metrics["abstained"]:
                tags.append("false_abstention")
            elif 0 < facts.get("matched", 0) < facts.get("total", 0):
                tags.append("incomplete")
            else:
                tags.append("wrong_fact")
        if not metrics["abstained"] or metrics["correct"]:
            if not citations.get("has_citation"):
                tags.append("no_citation")
            elif citations.get("ok") is False:
                tags.append("wrong_citation")
    if metrics.get("ungrounded_numbers"):
        tags.append("ungrounded_number")
    faithfulness = ((metrics.get("judge") or {}).get("faithfulness") or {}).get("verdict")
    if faithfulness == "unfaithful":
        tags.append("unfaithful")
    if metrics.get("language_match") is False:
        tags.append("wrong_language")
    return tags
