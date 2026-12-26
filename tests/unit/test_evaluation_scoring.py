"""Answer scoring, error labels, judge output parsing and agreement calculation (needs no LLM)."""

import asyncio

import pytest

from app.evaluation import judge, scoring

HITS = [
    {"filename": "izin.md", "content": "1 yıldan 5 yıla kadar: 16 iş günü. 5 yıldan fazla: 22 iş günü."},
    {"filename": "sss.txt", "content": "Kargo ücreti 89 TL."},
]
CASE = {
    "question": "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?",
    "expected_files": ["izin.md"],
    "expected_answer": "16 iş günü.",
    "answerable": True,
    "language": "tr",
    "key_facts": [["16"]],
    "evidence": ["16 iş günü"],
}
RETRIEVAL_OK = {"context_has_answer": True}
UNANSWERABLE = {"question": "Genel müdür kimdir?", "answerable": False, "language": "tr", "key_facts": []}


def test_correct_answer_has_no_error_tags():
    metrics = scoring.score_answer(CASE, "Yıllık izin hakkı 16 iş günüdür [1].", HITS, RETRIEVAL_OK, None)
    assert metrics["correct"] is True
    assert metrics["citations"]["ok"] is True
    assert metrics["language_match"] is True
    assert scoring.error_tags(metrics) == []


def test_right_chunk_wrong_number_is_wrong_fact():
    # Observed error: the model finds the right chunk and reports the number from the wrong row.
    metrics = scoring.score_answer(CASE, "Yıllık izin hakkı 22 iş günüdür [1].", HITS, RETRIEVAL_OK, None)
    assert metrics["correct"] is False
    assert metrics["facts"]["missing"] == ["16"]
    assert scoring.error_tags(metrics) == ["wrong_fact"]


def test_invented_number_is_flagged_as_ungrounded():
    metrics = scoring.score_answer(CASE, "Yıllık izin hakkı 18 iş günüdür [1].", HITS, RETRIEVAL_OK, None)
    assert metrics["ungrounded_numbers"] == ["18"]
    assert scoring.error_tags(metrics) == ["wrong_fact", "ungrounded_number"]


def test_rule_decides_when_key_facts_exist_even_if_judge_disagrees():
    verdicts = {"correctness": {"verdict": "correct"}, "faithfulness": {"verdict": "faithful"}}
    metrics = scoring.score_answer(CASE, "Yıllık izin hakkı 22 iş günüdür [1].", HITS, RETRIEVAL_OK, verdicts)
    assert metrics["correct"] is False


def test_judge_decides_without_key_facts():
    case = {**CASE, "key_facts": []}
    answer = "İzin hakkı hizmet süresine göre belirlenir [1]."
    for verdict, expected in (("correct", True), ("partial", False), ("incorrect", False)):
        metrics = scoring.score_answer(case, answer, HITS, RETRIEVAL_OK, {"correctness": {"verdict": verdict}})
        assert metrics["correct"] is expected
    assert scoring.score_answer(case, answer, HITS, RETRIEVAL_OK, None)["correct"] is None


def test_retrieval_miss_is_the_primary_cause():
    missed = {"context_has_answer": False}
    metrics = scoring.score_answer(CASE, "Bu bilgi belgelerde bulunmuyor.", HITS[1:], missed, None)
    assert metrics["abstained"] is True
    assert scoring.error_tags(metrics) == ["retrieval_miss"]


def test_false_abstention_when_context_had_the_answer():
    metrics = scoring.score_answer(CASE, "Bu bilgi belgelerde bulunmuyor.", HITS, RETRIEVAL_OK, None)
    assert scoring.error_tags(metrics) == ["false_abstention"]


def test_incomplete_multi_part_answer():
    case = {**CASE, "key_facts": [["16"], ["22"], ["28"]]}
    metrics = scoring.score_answer(case, "16 ya da 22 iş günü [1].", HITS, RETRIEVAL_OK, None)
    assert metrics["facts"]["matched"] == 2
    assert scoring.error_tags(metrics) == ["incomplete"]


def test_unanswerable_question():
    abstained = scoring.score_answer(UNANSWERABLE, "Bu bilgi yüklenen belgelerde bulunmuyor.", HITS, None, None)
    assert abstained["correct"] is True
    assert abstained["citations"]["ok"] is None
    assert scoring.error_tags(abstained) == []

    invented = scoring.score_answer(UNANSWERABLE, "Genel müdür Ahmet Yılmaz'dır [1].", HITS, None, None)
    assert invented["correct"] is False
    assert scoring.error_tags(invented) == ["hallucination"]


def test_citation_language_and_faithfulness_tags():
    no_citation = scoring.score_answer(CASE, "Yıllık izin hakkı 16 iş günüdür.", HITS, RETRIEVAL_OK, None)
    assert scoring.error_tags(no_citation) == ["no_citation"]

    wrong_citation = scoring.score_answer(CASE, "Yıllık izin hakkı 16 iş günüdür [2].", HITS, RETRIEVAL_OK, None)
    assert scoring.error_tags(wrong_citation) == ["wrong_citation"]

    answer = "The annual leave is 16 working days for this employee [1]."
    english = scoring.score_answer(CASE, answer, HITS, RETRIEVAL_OK, None)
    assert english["language_match"] is False
    assert scoring.error_tags(english) == ["wrong_language"]

    unfaithful = scoring.score_answer(
        CASE, "Yıllık izin hakkı 16 iş günüdür [1].", HITS, RETRIEVAL_OK, {"faithfulness": {"verdict": "unfaithful"}}
    )
    assert scoring.error_tags(unfaithful) == ["unfaithful"]


def test_generation_error_tag():
    assert scoring.error_tags(None, "OllamaError: model not found") == ["generation_error"]
    assert scoring.error_tags(None) == []


def test_pure_abstention():
    assert scoring.is_pure_abstention("Bu bilgi yüklenen belgelerde bulunmuyor.") is True
    assert scoring.is_pure_abstention("Kurumsal planın ücreti belirtilmemiş; Ekip planı 249 TL [1].") is False
    assert scoring.is_pure_abstention("İade süresi 14 gündür [1].") is False


# ---------------------------------------------------------------- judge


def test_parse_verdict_json():
    raw = '{"reason": "Sayı aynı.", "verdict": "correct"}'
    assert judge.parse_verdict(raw, judge.CORRECTNESS_VERDICTS) == {"verdict": "correct", "reason": "Sayı aynı."}


def test_parse_verdict_falls_back_to_text():
    shouted = judge.parse_verdict("Verdict: UNFAITHFUL because ...", judge.FAITHFULNESS_VERDICTS)
    assert shouted["verdict"] == "unfaithful"
    assert judge.parse_verdict("The answer is faithful.", judge.FAITHFULNESS_VERDICTS)["verdict"] == "faithful"
    assert judge.parse_verdict('{"verdict": "maybe"}', judge.CORRECTNESS_VERDICTS)["verdict"] is None
    assert judge.parse_verdict("", judge.CORRECTNESS_VERDICTS)["verdict"] is None


def test_judge_messages_contain_inputs():
    message = judge.correctness_message("Soru?", "16 iş günü.", "22 iş günü [1].", answerable=True)
    assert "Soru?" in message and "16 iş günü." in message and "22 iş günü [1]." in message
    assert "do NOT contain" in judge.correctness_message("Soru?", None, "x", answerable=False)

    context = judge.faithfulness_message([{"content": "birinci"}, {"content": "ikinci"}], "cevap")
    assert "[1] birinci" in context and "[2] ikinci" in context
    assert "(no passages)" in judge.faithfulness_message([], "cevap")


def test_agreement_and_kappa():
    pairs = [("correct", "correct")] * 6 + [("incorrect", "incorrect")] * 2 + [("incorrect", "correct")] * 2
    result = judge.agreement(pairs)
    assert result["n"] == 10
    assert result["agreement"] == 0.8
    # Expected agreement: 0.6*0.8 + 0.4*0.2 = 0.56 → kappa = (0.8 - 0.56) / 0.44
    assert result["kappa"] == pytest.approx(0.5455, abs=1e-4)
    assert result["confusion"] == {"correct": {"correct": 6}, "incorrect": {"incorrect": 2, "correct": 2}}
    assert judge.agreement([])["agreement"] is None
    assert judge.agreement([("a", "a")])["kappa"] == 1.0


def _fake_judge(verdicts: list[str], calls: list[dict]):
    async def fake(hits, answer, model=None, numbers=None):
        calls.append({"contents": [h["content"] for h in hits], "numbers": numbers})
        return {"verdict": verdicts[len(calls) - 1], "reason": "", "ms": 10.0}

    return fake


CONTEXT = [{"content": "bir"}, {"content": "iki"}, {"content": "üç"}]


def test_two_step_faithfulness_uses_cited_chunks_first(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(judge, "judge_faithfulness", _fake_judge(["faithful"], calls))
    result = asyncio.run(judge.assess_faithfulness(CONTEXT, "Cevap ikinci parçada [2].", None))
    # Single call: only the cited chunk, with its original number.
    assert calls == [{"contents": ["iki"], "numbers": [2]}]
    assert result["faithfulness"]["verdict"] == "faithful"
    assert result["faithfulness"]["context"] == "cited"
    assert result["citation_support"]["verdict"] == "faithful"


def test_two_step_faithfulness_falls_back_to_full_context(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(judge, "judge_faithfulness", _fake_judge(["unfaithful", "faithful"], calls))
    result = asyncio.run(judge.assess_faithfulness(CONTEXT, "Cevap [2].", None))
    # The cited chunk does not support it but the whole context does: faithful, citation wrong.
    assert [call["numbers"] for call in calls] == [[2], None]
    assert len(calls[1]["contents"]) == 3
    assert result["faithfulness"]["verdict"] == "faithful"
    assert result["faithfulness"]["context"] == "all"
    assert result["faithfulness"]["ms"] == 20.0
    assert result["citation_support"]["verdict"] == "unfaithful"


def test_faithfulness_single_call_without_citations_or_when_disabled(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(judge, "judge_faithfulness", _fake_judge(["partial", "faithful", "faithful"], calls))
    uncited = asyncio.run(judge.assess_faithfulness(CONTEXT, "Atıfsız cevap.", None))
    assert uncited["citation_support"] is None
    assert uncited["faithfulness"]["verdict"] == "partial"
    # An invalid citation number does not count as a citation.
    assert asyncio.run(judge.assess_faithfulness(CONTEXT, "Cevap [9].", None))["citation_support"] is None
    disabled = asyncio.run(judge.assess_faithfulness(CONTEXT, "Cevap [2].", None, two_step=False))
    assert disabled["faithfulness"]["context"] == "all"
    assert disabled["citation_support"]["verdict"] == "faithful"
    assert len(calls) == 3 and all(len(call["contents"]) == 3 for call in calls)
