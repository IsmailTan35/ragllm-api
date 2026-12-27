"""Measures search and answer quality. Questions are read from stdin as JSONL.

Input line (only `question` is required; details: eval/README.md):
    {"question": "İade süresi kaç gün?", "expected_file": "iade-politikasi.pdf", "expected_page": 2}

The old usage (search only; the LLM is not called) works unchanged:
    Get-Content eval\\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
    ... | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3

New flags:
    --option KEY=VALUE       any RagOptions field (repeatable): --option rerank=true
    --answers                generate answers too; measure correctness, faithfulness, citation, abstention,
                             language (LLM; slow)
    --no-judge               do not run the LLM judge (rule-based checks only)
    --judge-model MODEL      judge model (default: LLM_MODEL)
    --limit N                only the first N questions
    --types a,b              only questions of these types
    --scope                  limit the search to the expected documents in the input (if the database has others)
    --grid KEY=V1,V2         experiment matrix (repeatable): --grid mode=hybrid,vector --grid top_k=3,6
    --save                   save the results to the database (visible and comparable through the API)
    --name NAME              name of the saved run/experiment
    --dataset NAME           when saving, import the questions as a dataset with this name (default: stdin)
    --format text|json|markdown   output format (default: text)
    --judge-check            measure the judge's agreement with the hand-labelled examples on stdin
                             (eval/judge-calibration.jsonl)

The last four lines of the text output are always the `Mode`, `Questions`, `Hit@K`, `MRR` fields.
The script runs the same pipeline as chat (`app.rag.pipeline`); the measurement logic is under `app/evaluation/`.
"""

import argparse
import asyncio
import json
import sys
from typing import Any

from app import db
from app.evaluation import dataset, judge, matrix, metrics, report, runner, store
from app.llm import ollama
from app.rag import pipeline, retrieval


def _key_value(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE: {text!r}")
    return key.strip(), value.strip()


def parse_value(text: str) -> Any:
    """`true`, `12`, `0.5`, `null`, `["a"]` are read as JSON; everything else as plain text."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search and answer evaluation (questions are read from stdin).")
    parser.add_argument("--mode", choices=retrieval.MODES, default="hybrid", help="search mode")
    parser.add_argument("--top-k", type=int, default=None, help="number of results looked at (default: TOP_K)")
    parser.add_argument(
        "--option", action="append", type=_key_value, default=[], metavar="KEY=VALUE", help="RagOptions field"
    )
    parser.add_argument("--answers", action="store_true", help="generate answers and measure answer quality")
    parser.add_argument("--no-judge", action="store_true", help="do not run the LLM judge")
    parser.add_argument("--judge-model", default=None, help="judge model (default: LLM_MODEL)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--types", default=None, help="comma-separated question types")
    parser.add_argument(
        "--grid", action="append", type=_key_value, default=[], metavar="KEY=V1,V2", help="experiment matrix axis"
    )
    parser.add_argument(
        "--scope", action="store_true", help="limit the search to the expected documents in the input (document_ids)"
    )
    parser.add_argument("--save", action="store_true", help="save the results to the database")
    parser.add_argument("--name", default=None, help="name of the saved run")
    parser.add_argument("--dataset", default=None, help="dataset name to use when saving")
    parser.add_argument("--format", choices=("text", "json", "markdown"), default="text", help="output format")
    parser.add_argument("--judge-check", action="store_true", help="judge reliability check")
    args = parser.parse_args(argv)
    if args.top_k is not None and not 1 <= args.top_k <= 50:
        parser.error("--top-k must be between 1 and 50")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


# ---------------------------------------------------------------- pure helpers compatible with the old script


def matches(hit: dict, case: dict) -> bool:
    return metrics.is_relevant(hit, _legacy_case(case))


def first_rank(hits: list[dict], case: dict) -> int | None:
    """1-based rank of the first chunk from the expected document (and page, if any)."""
    return metrics.first_rank(hits, _legacy_case(case))


def summarize(ranks: list[int | None]) -> tuple[int, float]:
    """Returns (hit count, MRR); questions not found are None and count as 0."""
    hits = sum(1 for rank in ranks if rank)
    mrr = sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 0.0
    return hits, mrr


def _legacy_case(case: dict) -> dict:
    if "expected_files" in case and "expected_file" not in case:
        return case
    files = [case["expected_file"]] if case.get("expected_file") else []
    files += [name for name in case.get("expected_files") or [] if name not in files]
    return {**case, "expected_files": files}


# ---------------------------------------------------------------- configuration


def build_options(args: argparse.Namespace) -> dict:
    """RagOptions dict from the command line: --mode/--top-k with the --option values on top."""
    options: dict[str, Any] = {"mode": args.mode}
    if args.top_k is not None:
        options["top_k"] = args.top_k
    options.update({key: parse_value(value) for key, value in args.option})
    return options


def build_grid(args: argparse.Namespace) -> dict[str, list[Any]]:
    return {key: [parse_value(v.strip()) for v in value.split(",") if v.strip()] for key, value in args.grid}


def run_config(args: argparse.Namespace) -> runner.RunConfig:
    return runner.RunConfig(
        with_answers=args.answers,
        judge=not args.no_judge,
        judge_model=args.judge_model,
        limit=args.limit,
        question_types=[t.strip() for t in args.types.split(",") if t.strip()] if args.types else None,
        scope_to_dataset=args.scope,
    )


# ---------------------------------------------------------------- output


def status_text(result: dict) -> str:
    if result.get("error"):
        return "ERROR"
    if result.get("retrieval") is None:
        return "unanswerable" if not (result.get("question_data") or {}).get("answerable", True) else "not measured"
    rank = result["retrieval"]["rank"]
    return f"rank {rank}" if rank else "NOT FOUND"


def print_result(result: dict) -> None:
    line = f"[{status_text(result):>12}]"
    answer_metrics = result.get("answer_metrics")
    if answer_metrics:
        mark = {True: "correct", False: "WRONG", None: "?"}[answer_metrics.get("correct")]
        line += f" [{mark:>7}]"
    line += f" {result['question']}"
    tags = result.get("error_tags")
    if tags:
        line += f"  <{', '.join(tags)}>"
    print(line, flush=True)


def _line(label: str, value: str) -> None:
    print(f"{label:<18}: {value}")


def print_summary(summary: dict, options: pipeline.RagOptions, results: list[dict]) -> None:
    """Detailed summary; the last four lines are the old script's fields (Mode, Questions, Hit@K, MRR)."""
    retrieval_summary = summary.get("retrieval") or {}
    answers = summary.get("answers")
    k = options.top_k
    print()
    if retrieval_summary:
        for key, label in (("hit_at_1", "Hit@1"), ("hit_at_3", "Hit@3")):
            _line(label, report.rate(retrieval_summary.get(key)))
        _line("nDCG", report.num(retrieval_summary.get("ndcg")))
        _line("Recall", report.num(retrieval_summary.get("recall")))
        _line("Context complete", report.rate(retrieval_summary.get("context_has_answer")))
    skipped = sum(1 for r in results if r.get("retrieval") is None and not r.get("error"))
    if skipped:
        _line("Search unmeasured", f"{skipped} (questions with no expected document / unanswerable)")
    if summary.get("failed"):
        _line("Failed questions", str(summary["failed"]))
    if answers:
        print()
        for key, label in report.ANSWER_ROWS:
            if answers.get(key) is not None:
                print(f"{label:<56}: {report.rate(answers[key])}")
        print(
            f"{'Context correct, answer wrong':<56}: "
            f"{answers['retrieval_ok_answer_wrong']}/{answers['retrieval_ok']}"
        )
    if len(summary.get("by_type") or {}) > 1:
        print()
        print("By question type (Hit@1 | Hit@K | MRR | correctness):")
        for name, section in summary["by_type"].items():
            r, a = section.get("retrieval") or {}, section.get("answers") or {}
            print(
                f"  {name:<14} n={section['count']:<3} {report.rate(r.get('hit_at_1')):<14} "
                f"{report.rate(r.get('hit_at_k')):<14} {report.num(r.get('mrr')):<6} "
                f"{report.rate(a.get('accuracy'))}"
            )
    latency = summary.get("latency") or {}
    if latency:
        print()
        print("Stage timings (ms, p50 / p95):")
        for key, value in latency.items():
            print(f"  {key:<24} {value['p50']:>9.1f} / {value['p95']:>9.1f}")
    if summary.get("errors"):
        print()
        print("Error types: " + ", ".join(f"{tag}={count}" for tag, count in summary["errors"].items()))
    for note, count in (summary.get("pipeline_notes") or {}).items():
        print(f"Pipeline note ({count} questions): {note}")

    measured = [r["retrieval"]["rank"] for r in results if r.get("retrieval") is not None]
    total = len(measured)
    hits_at_k, mrr = summarize(measured)
    print()
    print(f"Mode              : {options.mode}")
    print(f"Questions         : {total}")
    share = f" ({hits_at_k / total:.0%})" if total else ""
    print(f"Hit@{k:<2}            : {hits_at_k}/{total}{share}")
    print(f"MRR               : {mrr:.3f}")


def _pseudo_run(name: str, options: dict, requested: dict, config: runner.RunConfig, **extra: Any) -> dict:
    """The dict the report functions expect, for a run that is not saved."""
    resolved = pipeline.RagOptions(**options) if options else None
    return {
        "id": None,
        "name": name,
        "options": options,
        "requested_options": requested,
        "config": config.to_dict(),
        "models": runner.model_names(resolved, config) if resolved else {},
        "dataset_name": extra.pop("dataset_name", "stdin"),
        **extra,
    }


# ---------------------------------------------------------------- running


async def run_one(
    cases: list[dict],
    requested: dict,
    options: pipeline.RagOptions,
    config: runner.RunConfig,
    *,
    name: str,
    verbose: bool,
    saved: dict | None = None,
    experiment_id: Any = None,
    position: int | None = None,
) -> tuple[dict, list[dict]]:
    """Runs one configuration; saves it to the database if `saved` (the dataset row) is given."""
    run_id = None
    worker = runner.worker_id("cli")
    if saved is not None:
        row = await store.create_run(
            name=name,
            dataset_id=saved["id"],
            dataset_name=saved["name"],
            options=options.model_dump(mode="json"),
            requested_options=requested,
            config=config.to_dict(),
            models=runner.model_names(options, config),
            worker=worker,
            experiment_id=experiment_id,
            experiment_position=position,
        )
        run_id = row["id"]
        await store.start_run(run_id, len(cases), worker)

    async def on_result(result: dict) -> None:
        if verbose:
            print_result(result)
        if run_id is not None:
            await store.add_result(run_id, result)

    status, error = "completed", None
    try:
        results, _ = await runner.run_cases(cases, options, config, on_result)
    except BaseException as exc:
        if run_id is not None:
            await store.finish_run(run_id, "failed", None, None, f"{type(exc).__name__}: {exc}"[:2000])
        raise
    summary = runner.summarize(results, options)
    fingerprint = metrics.retrieval_fingerprint(results)
    if results and all(r.get("error") for r in results):
        status, error = "failed", f"All questions failed. First error: {results[0]['error']}"
    if run_id is not None:
        await store.finish_run(run_id, status, summary, fingerprint, error)
        run = await store.get_run(run_id)
    else:
        run = _pseudo_run(
            name,
            options.model_dump(mode="json"),
            requested,
            config,
            status=status,
            error=error,
            metrics=summary,
            fingerprint=fingerprint,
            progress_done=len(results),
            progress_total=len(cases),
            experiment_position=position,
        )
    return run, results


async def ensure_dataset(name: str, cases: list[dict]) -> dict:
    await store.save_dataset(name, "imported with scripts/eval.py", cases, replace=True)
    return await store.get_dataset_by_name(name)


async def judge_check(lines: list[str], model: str | None, fmt: str) -> None:
    items = [json.loads(line) for line in lines]
    result = await judge.calibrate(items, model)
    if fmt == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    print(f"Judge model: {result['model']}, examples: {len(items)}")
    for key, label in (
        ("correctness", "Correctness (4 classes)"),
        ("correctness_binary", "Correctness (correct / not correct)"),
        ("faithfulness", "Faithfulness (3 classes)"),
        ("faithfulness_binary", "Faithfulness (faithful / not faithful)"),
    ):
        section = result[key]
        if not section["n"]:
            continue
        print(f"{label:<38}: agreement {section['agreement']:.0%} (n={section['n']}), kappa {section['kappa']:.2f}")
        for human, row in sorted(section["confusion"].items()):
            print(f"    human={human:<11} judge: " + ", ".join(f"{m}={n}" for m, n in sorted(row.items())))
    print()
    print("Disagreements:")
    for detail in result["details"]:
        for key in ("correctness", "faithfulness"):
            item = detail.get(key)
            if item and item["human"] != item["judge"]:
                print(f"  [{detail.get('id')}] {key}: human={item['human']} judge={item['judge']}: {item['reason']}")


async def main() -> None:
    args = parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    lines = [line for line in sys.stdin if line.strip()]
    if not lines:
        print("No questions found. Provide the input on stdin.")
        return

    if args.judge_check:
        try:
            await judge_check(lines, args.judge_model, args.format)
        finally:
            await judge.aclose()
        return

    try:
        cases = dataset.parse_jsonl("".join(lines))
    except dataset.DatasetError as exc:
        sys.exit(f"Invalid input: {exc}")
    config = run_config(args)
    selected = runner.select_cases(cases, config)
    if not selected:
        sys.exit("No questions match the selection.")
    verbose = args.format == "text"

    await db.init()
    try:
        saved = await ensure_dataset(args.dataset or "stdin", cases) if args.save else None
        if saved is not None:
            # The position numbers from the dataset are used (so the run looks the same through the API).
            selected = runner.select_cases(await store.get_questions(saved["id"]), config)

        base = build_options(args)
        if args.grid:
            await run_matrix(args, base, selected, cases, config, saved, verbose)
            return

        options, reason = matrix.validate_options(base)
        if options is None:
            sys.exit(reason)
        try:
            options = await runner.scope_options(options, cases, config)
        except ValueError as exc:
            sys.exit(str(exc))
        name = args.name or matrix.describe(base)
        run, results = await run_one(selected, base, options, config, name=name, verbose=verbose, saved=saved)
        if args.format == "json":
            print(json.dumps({"run": run, "results": results}, ensure_ascii=False, indent=2, default=str))
        elif args.format == "markdown":
            print(report.run_report(run, results))
        else:
            if run.get("id"):
                print(f"\nSaved: run {run['id']}")
            print_summary(run["metrics"], options, results)
    finally:
        await judge.aclose()
        await ollama.client.aclose()
        await db.close()


async def run_matrix(
    args: argparse.Namespace,
    base: dict,
    cases: list[dict],
    all_cases: list[dict],
    config: runner.RunConfig,
    saved: dict | None,
    verbose: bool,
) -> None:
    """Runs the product of the --grid axes in order and summarizes it in one table; invalid configs are skipped."""
    grid = build_grid(args)
    # The --mode/--top-k/--option values are the base of every configuration; the grid axes override them.
    fixed = {key: value for key, value in base.items() if key not in grid}
    entries = matrix.plan([{**fixed, **combo, "label": matrix.describe(combo)} for combo in matrix.expand_grid(grid)])
    name = args.name or f"matris: {', '.join(grid)}"
    experiment = None
    if saved is not None:
        experiment = await store.create_experiment(
            name, saved["id"], saved["name"], {**config.to_dict(), "grid": grid, "base": fixed}
        )
    runs: list[dict] = []
    for position, entry in enumerate(entries, start=1):
        if entry["options"] is None:
            if verbose:
                print(f"\n== [{position}/{len(entries)}] {entry['label']}: SKIPPED: {entry['skip_reason']}", flush=True)
            if experiment is not None:
                run = await store.create_run(
                    name=entry["label"],
                    dataset_id=saved["id"],
                    dataset_name=saved["name"],
                    options={},
                    requested_options=entry["requested"],
                    config=config.to_dict(),
                    models={},
                    worker=runner.worker_id("cli"),
                    status="skipped",
                    error=entry["skip_reason"],
                    experiment_id=experiment["id"],
                    experiment_position=position,
                )
            else:
                run = _pseudo_run(
                    entry["label"],
                    {},
                    entry["requested"],
                    config,
                    status="skipped",
                    error=entry["skip_reason"],
                    metrics=None,
                    fingerprint=None,
                    experiment_position=position,
                )
            runs.append(run)
            continue
        if verbose:
            print(f"\n== [{position}/{len(entries)}] {entry['label']}", flush=True)
        run, _ = await run_one(
            cases,
            entry["requested"],
            await runner.scope_options(pipeline.RagOptions(**entry["options"]), all_cases, config),
            config,
            name=entry["label"],
            verbose=False,
            saved=saved,
            experiment_id=experiment["id"] if experiment else None,
            position=position,
        )
        runs.append(run)

    rows = report.experiment_rows(runs)
    if args.format == "json":
        print(json.dumps({"experiment": experiment, "rows": rows}, ensure_ascii=False, indent=2, default=str))
        return
    print()
    if experiment is not None:
        print(f"Saved: experiment {experiment['id']}\n")
    print("\n".join(report.experiment_table(rows)))


if __name__ == "__main__":
    asyncio.run(main())
