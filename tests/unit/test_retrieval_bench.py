"""Pure parts of the benchmark script (`scripts/bench_retrieval.py`): configuration, summary, table."""

import pytest

from app.rag.pipeline import RagOptions
from scripts import bench_retrieval as bench


def test_parse_config():
    assert bench.parse_config("bm25:keyword_ranker=bm25, keyword_weight=0.3,rrf_k=10,rerank=true") == (
        "bm25",
        {"keyword_ranker": "bm25", "keyword_weight": 0.3, "rrf_k": 10, "rerank": True},
    )
    # If no name is given, the spec itself becomes the name.
    assert bench.parse_config("mode=vector") == ("mode=vector", {"mode": "vector"})
    assert bench.parse_config("ef:ef_search=null") == ("ef", {"ef_search": None})
    with pytest.raises(ValueError, match="anahtar=değer"):
        bench.parse_config("ad:bozuk")


@pytest.mark.parametrize(
    "name", ["default", "modes", "fusion", "candidates", "rerank", "expansion", "stores", "ef"]
)
def test_presets_are_valid_options(name):
    configs = bench.preset(name)
    assert configs
    for _label, overrides in configs:
        RagOptions(**overrides)
    assert len({label for label, _ in configs}) == len(configs)


def test_unknown_preset():
    with pytest.raises(ValueError, match="Bilinmeyen deney kümesi"):
        bench.preset("yok")


def test_percentile_nearest_rank():
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert bench.percentile(values, 50) == 3.0
    assert bench.percentile(values, 95) == 5.0
    assert bench.percentile(values, 1) == 1.0
    assert bench.percentile([7.0], 95) == 7.0
    assert bench.percentile([], 50) is None


def test_first_rank():
    hits = [{"filename": "a.md", "page": None}, {"filename": "b.pdf", "page": 1}, {"filename": "b.pdf", "page": 2}]
    assert bench.first_rank(hits, {"expected_file": "b.pdf"}) == 2
    assert bench.first_rank(hits, {"expected_file": "b.pdf", "expected_page": 2}) == 3
    assert bench.first_rank(hits, {"expected_file": "yok.md"}) is None


def test_summarize():
    summary = bench.summarize([1, 2, None, 4, 7])
    assert summary == {
        "questions": 5, "hit@1": 1, "hit@3": 2, "hit@6": 3,
        # Rank 7 is outside K=6: it does not contribute to MRR.
        "mrr": round((1 + 0.5 + 0.25) / 5, 4),
    }
    assert bench.summarize([]) == {"questions": 0, "hit@1": 0, "hit@3": 0, "hit@6": 0, "mrr": 0.0}


def test_format_table():
    timings = {stage: {"p50": None, "p95": None, "n": 0} for stage in bench.STAGES}
    timings["search"] = {"p50": 2.5, "p95": 4.0, "n": 30}
    table = bench.format_table(
        [{"name": "vector", "questions": 30, "hit@1": 27, "hit@3": 30, "hit@6": 30, "mrr": 0.95, "timings": timings}]
    )
    lines = table.splitlines()
    assert len(lines) == 3 and lines[1].startswith("|---")
    assert "| vector | 27/30 | 30/30 | 30/30 | 0.950 | - | - | 2.5 / 4.0 | - / - | - / - |" == lines[2]


def test_args():
    args = bench.parse_args(["--preset", "modes", "--preset", "rerank", "--first", "30", "--repeat", "3", "--cache"])
    assert (args.preset, args.first, args.repeat, args.cache) == (["modes", "rerank"], 30, 3, True)
    with pytest.raises(SystemExit):
        bench.parse_args(["--repeat", "0"])
