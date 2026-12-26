"""Pure parts of the evaluation script: command line, matching, summary."""

import pytest

from scripts import eval as eval_script


def test_default_args():
    args = eval_script.parse_args([])
    assert (args.mode, args.top_k) == ("hybrid", None)


def test_mode_and_top_k():
    args = eval_script.parse_args(["--mode", "keyword", "--top-k", "3"])
    assert (args.mode, args.top_k) == ("keyword", 3)


@pytest.mark.parametrize("argv", [["--mode", "fuzzy"], ["--top-k", "0"], ["--top-k", "abc"], ["--top-k", "51"]])
def test_invalid_args_exit(argv):
    with pytest.raises(SystemExit):
        eval_script.parse_args(argv)


HITS = [
    {"filename": "a.md", "page": None},
    {"filename": "b.pdf", "page": 1},
    {"filename": "b.pdf", "page": 2},
]


def test_first_rank_by_file():
    assert eval_script.first_rank(HITS, {"expected_file": "b.pdf"}) == 2
    assert eval_script.first_rank(HITS, {"expected_file": "yok.md"}) is None
    assert eval_script.first_rank([], {"expected_file": "a.md"}) is None


def test_first_rank_with_expected_page():
    assert eval_script.first_rank(HITS, {"expected_file": "b.pdf", "expected_page": 2}) == 3
    assert eval_script.first_rank(HITS, {"expected_file": "b.pdf", "expected_page": 9}) is None


def test_summarize_hit_count_and_mrr():
    hits, mrr = eval_script.summarize([1, 2, None, 4])
    assert hits == 3
    assert mrr == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert eval_script.summarize([]) == (0, 0.0)
    assert eval_script.summarize([None, None]) == (0, 0.0)
