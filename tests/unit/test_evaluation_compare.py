"""Comparison logic, experiment matrix plan, dataset parsing, report and script flags."""

import json

import pytest

from app.evaluation import compare, dataset, matrix, report
from scripts import eval as eval_script

# ---------------------------------------------------------------- comparison


def result(position: int, rank: int | None, correct: bool | None = None, measured: bool = True) -> dict:
    return {
        "position": position,
        "question": f"soru {position}",
        "question_type": "code",
        "retrieval": {"rank": rank} if measured else None,
        "answer_metrics": {"correct": correct} if correct is not None else None,
        "error_tags": [],
    }


def test_retrieval_change():
    assert compare.retrieval_change(result(1, 3), result(1, 1)) == "improved"
    assert compare.retrieval_change(result(1, 1), result(1, 3)) == "regressed"
    assert compare.retrieval_change(result(1, None), result(1, 6)) == "improved"
    assert compare.retrieval_change(result(1, 2), result(1, None)) == "regressed"
    assert compare.retrieval_change(result(1, 2), result(1, 2)) == "same"
    assert compare.retrieval_change(result(1, None), result(1, None)) == "same"
    assert compare.retrieval_change(result(1, None, measured=False), result(1, 1)) is None


def test_answer_change():
    assert compare.answer_change(result(1, 1, False), result(1, 1, True)) == "improved"
    assert compare.answer_change(result(1, 1, True), result(1, 1, False)) == "regressed"
    assert compare.answer_change(result(1, 1, True), result(1, 1, True)) == "same"
    assert compare.answer_change(result(1, 1), result(1, 1, True)) is None


def test_compare_results_lists_changed_questions():
    base = [result(1, 1, True), result(2, 4, False), result(3, None, False), result(4, 2, True), result(9, 1, True)]
    candidate = [result(1, 1, True), result(2, 1, True), result(3, 5, False), result(4, 2, False), result(7, 1, True)]
    outcome = compare.compare_results(base, candidate)
    assert outcome["matched"] == 4
    assert outcome["only_in_base"] == ["soru 9"]
    assert outcome["only_in_candidate"] == ["soru 7"]
    assert outcome["retrieval"] == {"improved": 2, "regressed": 0, "same": 2}
    assert outcome["answer"] == {"improved": 1, "regressed": 1, "same": 2}
    assert [q["position"] for q in outcome["improved"]] == [2, 3]
    assert [q["position"] for q in outcome["regressed"]] == [4]
    assert outcome["improved"][0]["base"]["rank"] == 4
    assert outcome["improved"][0]["candidate"]["rank"] == 1


def test_metric_deltas_direction():
    base = {
        "retrieval": {"k": 6, "count": 30, "mrr": 0.8, "hit_at_1": {"rate": 0.7, "count": 21, "total": 30}},
        "answers": {"accuracy": {"rate": 0.5, "count": 5, "total": 10}, "retrieval_ok_answer_wrong": 4},
        "latency": {"search_ms": {"p50": 5.0, "p95": 9.0}},
    }
    candidate = {
        "retrieval": {"k": 6, "count": 30, "mrr": 0.9, "hit_at_1": {"rate": 0.7, "count": 21, "total": 30}},
        "answers": {"accuracy": {"rate": 0.4, "count": 4, "total": 10}, "retrieval_ok_answer_wrong": 2},
        "latency": {"search_ms": {"p50": 8.0, "p95": 9.0}},
    }
    rows = {row["metric"]: row for row in compare.metric_deltas(base, candidate)}
    assert rows["retrieval.mrr"]["delta"] == pytest.approx(0.1)
    assert rows["retrieval.mrr"]["better"] is True
    assert rows["retrieval.hit_at_1"]["better"] is None
    assert rows["answers.accuracy"]["better"] is False
    # Metrics where smaller is better: a decrease is an improvement, a latency increase is a regression.
    assert rows["answers.retrieval_ok_answer_wrong"]["better"] is True
    assert rows["latency.search_ms.p50"]["better"] is False
    assert "retrieval.k" not in rows and "retrieval.count" not in rows


def test_compare_runs_reports_option_changes():
    base_run = {
        "id": "a",
        "name": "taban",
        "options": {"mode": "hybrid", "top_k": 6},
        "metrics": {},
        "fingerprint": "x",
    }
    cand_run = {**base_run, "id": "b", "name": "aday", "options": {"mode": "vector", "top_k": 6}}
    outcome = compare.compare_runs(base_run, [result(1, 2)], cand_run, [result(1, 1)])
    assert outcome["option_changes"] == {"mode": {"base": "hybrid", "candidate": "vector"}}
    assert outcome["same_retrieval"] is True
    markdown = report.comparison_report(outcome)
    assert "taban → aday" in markdown and "`mode`: hybrid → vector" in markdown


# ---------------------------------------------------------------- experiment matrix


def test_expand_grid_is_a_product_in_key_order():
    configs = matrix.expand_grid({"mode": ["hybrid", "vector"], "top_k": [3, 6]})
    assert configs == [
        {"mode": "hybrid", "top_k": 3},
        {"mode": "hybrid", "top_k": 6},
        {"mode": "vector", "top_k": 3},
        {"mode": "vector", "top_k": 6},
    ]
    assert matrix.expand_grid({}) == []
    with pytest.raises(ValueError):
        matrix.expand_grid({"mode": []})


def test_plan_skips_unknown_option_with_reason():
    entries = matrix.plan([{"mode": "vector", "top_k": 3}, {"mode": "vector", "olmayan_secenek": True}])
    assert entries[0]["skip_reason"] is None
    assert entries[0]["options"]["mode"] == "vector"
    assert entries[0]["options"]["top_k"] == 3
    assert entries[1]["options"] is None
    assert "olmayan_secenek" in entries[1]["skip_reason"]


def test_plan_skips_invalid_value_and_duplicates():
    entries = matrix.plan(
        [{"mode": "fuzzy"}, {"top_k": 0}, {"mode": "keyword", "label": "anahtar"}, {"mode": "keyword"}]
    )
    assert [entry["options"] is None for entry in entries] == [True, True, False, True]
    assert "mode" in entries[0]["skip_reason"]
    assert "top_k" in entries[1]["skip_reason"]
    assert entries[2]["label"] == "anahtar"
    assert "label" not in entries[2]["requested"]
    assert "daha önce var: anahtar" in entries[3]["skip_reason"]


def test_plan_combines_configs_and_grid_and_limits():
    entries = matrix.plan([{"mode": "keyword"}], {"top_k": [3, 12]})
    assert [entry["label"] for entry in entries] == ['mode="keyword"', "top_k=3", "top_k=12"]
    with pytest.raises(ValueError):
        matrix.plan()
    with pytest.raises(ValueError):
        matrix.plan(grid={"top_k": list(range(1, 40)), "mode": ["hybrid", "vector"]})


def test_validate_options_resolves_defaults():
    options, reason = matrix.validate_options({})
    assert reason is None
    assert options.top_k is not None and options.model is not None


# ---------------------------------------------------------------- dataset


def test_parse_legacy_line():
    [case] = dataset.parse_jsonl('\ufeff{"question": "İade süresi?", "expected_file": "iade.md"}\n\n')
    assert case["position"] == 1
    assert case["expected_files"] == ["iade.md"]
    assert case["answerable"] is True
    assert case["language"] == "tr"
    assert case["key_facts"] == [] and case["evidence"] == []


def test_parse_extended_line():
    line = json.dumps(
        {
            "question": "Which battery?",
            "expected_file": "a.md",
            "expected_files": ["a.md", "b.md"],
            "expected_answer": "AA, 90 days.",
            "type": "multi_doc",
            "lang": "en",
            "key_facts": [["aa"], "90"],
            "evidence": ["AA lityum"],
            "id": "q36",
            "note": "serbest alan",
        }
    )
    [case] = dataset.parse_jsonl(line)
    assert case["expected_files"] == ["a.md", "b.md"]
    assert case["question_type"] == "multi_doc"
    assert case["key_facts"] == [["aa"], ["90"]]
    assert case["external_id"] == "q36"
    assert case["extra"] == {"note": "serbest alan"}


def test_key_facts_are_extracted_from_reference_when_missing():
    [case] = dataset.parse_jsonl('{"question": "s", "expected_file": "a.md", "expected_answer": "MK-DIN35, 36 ay."}')
    assert case["key_facts"] == [["MK-DIN35"], ["36"]]
    # If given explicitly empty, no inference is made (the decision is left to the judge).
    [case] = dataset.parse_jsonl('{"question": "s", "expected_answer": "36 ay.", "key_facts": []}')
    assert case["key_facts"] == []


def test_unanswerable_line():
    [case] = dataset.parse_jsonl('{"question": "CEO kim?", "expected_file": null, "answerable": false}')
    assert case["answerable"] is False and case["expected_files"] == []
    [typed] = dataset.parse_jsonl('{"question": "CEO kim?", "type": "unanswerable"}')
    assert typed["answerable"] is False


@pytest.mark.parametrize(
    "line",
    [
        "{bozuk",
        "[1, 2]",
        '{"expected_file": "a.md"}',
        '{"question": "  "}',
        '{"question": "s", "expected_page": "iki"}',
        '{"question": "s", "expected_files": [1]}',
        '{"question": "s", "answerable": false, "expected_file": "a.md"}',
    ],
)
def test_invalid_lines_report_line_number(line):
    with pytest.raises(dataset.DatasetError, match="satır 2"):
        dataset.parse_jsonl('{"question": "ilk"}\n' + line)


def test_jsonl_round_trip_keeps_legacy_fields():
    source = [
        {"question": "s1", "expected_file": "a.md", "type": "code", "expected_answer": "14", "key_facts": [["14"]]},
        {"question": "s2", "expected_files": ["a.md", "b.md"], "evidence": ["x"]},
        {"question": "s3", "answerable": False},
    ]
    cases = dataset.parse_items(source)
    records = [dataset.to_jsonl_record(case) for case in cases]
    # The old script expects `expected_file` on every row.
    assert [r["expected_file"] for r in records] == ["a.md", "a.md", None]
    again = dataset.parse_items(records)
    for before, after in zip(cases, again, strict=True):
        assert {k: v for k, v in before.items() if k != "extra"} == {k: v for k, v in after.items() if k != "extra"}
    assert dataset.type_counts(cases) == {"code": 1, "untyped": 2}


# ---------------------------------------------------------------- report and script


def test_report_formatting_helpers():
    assert report.rate({"rate": 0.9, "count": 27, "total": 30}) == "27/30 (%90)"
    assert report.rate(0.95) == "0,950"
    assert report.rate(None) == "–"
    assert report.table(["a", "b"], [["x|y", None]]) == ["| a | b |", "|---|---|", "| x\\|y | – |"]


def test_experiment_rows_flag_identical_retrieval_and_skips():
    runs = [
        {"id": 1, "name": "mode=hybrid", "status": "completed", "fingerprint": "f1", "experiment_position": 1,
         "metrics": {"retrieval": {"k": 6, "mrr": 0.9}}},
        {"id": 2, "name": "rerank=true", "status": "completed", "fingerprint": "f1", "experiment_position": 2,
         "metrics": {"retrieval": {"k": 6, "mrr": 0.9}, "pipeline_notes": {"rerank.error: kapalı": 30}}},
        {"id": 3, "name": "olmayan=1", "status": "skipped", "error": "RagOptions içinde olmayan seçenek: olmayan",
         "experiment_position": 3},
    ]  # fmt: skip
    rows = report.experiment_rows(runs)
    assert rows[0]["note"] is None
    assert 'Arama sonuçları "mode=hybrid" ile birebir aynı' in rows[1]["note"]
    assert "rerank.error: kapalı (30 soru)" in rows[1]["note"]
    assert rows[2]["note"].startswith("RagOptions içinde olmayan seçenek")
    assert "| 3 | olmayan=1 | skipped |" in "\n".join(report.experiment_table(rows))


def test_script_new_flags():
    args = eval_script.parse_args(
        ["--option", "rerank=true", "--option", "query_expansion=hyde", "--grid", "mode=hybrid,vector",
         "--grid", "top_k=3,6", "--answers", "--no-judge", "--limit", "5", "--types", "code,multi_doc", "--scope"]
    )  # fmt: skip
    assert eval_script.build_options(args) == {"mode": "hybrid", "rerank": True, "query_expansion": "hyde"}
    assert eval_script.build_grid(args) == {"mode": ["hybrid", "vector"], "top_k": [3, 6]}
    config = eval_script.run_config(args)
    assert (config.with_answers, config.judge, config.limit, config.scope_to_dataset) == (True, False, 5, True)
    assert config.question_types == ["code", "multi_doc"]


def test_script_top_k_and_option_override():
    args = eval_script.parse_args(["--mode", "vector", "--top-k", "3", "--option", "top_k=12"])
    assert eval_script.build_options(args) == {"mode": "vector", "top_k": 12}
    with pytest.raises(SystemExit):
        eval_script.parse_args(["--option", "degersiz"])
    with pytest.raises(SystemExit):
        eval_script.parse_args(["--limit", "0"])


def test_script_legacy_helpers_accept_both_formats():
    hits = [{"filename": "a.md", "page": None}, {"filename": "b.md", "page": None}]
    assert eval_script.first_rank(hits, {"expected_file": "b.md"}) == 2
    assert eval_script.first_rank(hits, {"expected_file": "x.md", "expected_files": ["x.md", "a.md"]}) == 1
    assert eval_script.first_rank(hits, {"expected_file": None}) is None
    assert eval_script.matches(hits[0], {"expected_file": "a.md"}) is True


def test_count_only_metrics_get_no_direction():
    from app.evaluation import compare

    base = {"answers": {"answerable": 50, "retrieval_ok": 40}}
    candidate = {"answers": {"answerable": 52, "retrieval_ok": 45}}
    rows = {row["metric"]: row for row in compare.metric_deltas(base, candidate)}
    assert rows, "sayım alanları düzleştirilmiş olmalı"
    assert all(row["better"] is None for row in rows.values())
    assert any(row["delta"] for row in rows.values())
