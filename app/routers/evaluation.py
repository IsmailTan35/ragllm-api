"""Evaluation endpoints: datasets, saved runs, comparison, experiment matrix, export.

Detailed docs: docs/api/evaluation.md. Runs execute in the background, one at a time (`app.evaluation.runner`).
"""

import json
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..evaluation import compare, dataset, judge, matrix, report, runner, scoring, store
from ..rag.pipeline import RagOptions

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])

RunStatus = Literal["queued", "running", "completed", "failed", "cancelled", "skipped"]
ExportFormat = Literal["json", "markdown"]


async def startup() -> None:
    await runner.manager.start()


async def shutdown() -> None:
    await runner.manager.stop()
    await judge.aclose()


# ---------------------------------------------------------------- request bodies


class DatasetImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    # Questions are given as JSONL text (the file's content) or as a ready list of objects.
    jsonl: str | None = None
    questions: list[dict[str, Any]] | None = None
    # If a dataset with the same name exists, should its questions be replaced? (Old runs stay.)
    replace: bool = False

    @model_validator(mode="after")
    def _one_source(self) -> "DatasetImport":
        if (self.jsonl is None) == (self.questions is None):
            raise ValueError("Exactly one of `jsonl` and `questions` must be given")
        return self


class RunSettings(BaseModel):
    """Fields shared by run and experiment requests."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: UUID
    name: str | None = Field(default=None, max_length=200)
    # True: an answer is generated too and answer quality is measured (LLM calls; slow). False: retrieval only.
    with_answers: bool = False
    # Should the LLM judge run when an answer is generated? When off, only the rule-based checks are done.
    judge: bool = True
    judge_model: str | None = Field(default=None, min_length=1, max_length=200)
    limit: int | None = Field(default=None, ge=1, le=dataset.MAX_QUESTIONS)
    question_types: list[str] | None = None
    # Limit retrieval to the dataset's expected documents (comparability when the database holds other documents).
    scope_to_dataset: bool = False

    def run_config(self) -> runner.RunConfig:
        return runner.RunConfig(
            with_answers=self.with_answers,
            judge=self.judge,
            judge_model=self.judge_model,
            limit=self.limit,
            question_types=self.question_types,
            scope_to_dataset=self.scope_to_dataset,
        )


class RunCreate(RunSettings):
    # RagOptions fields as a dict; an unknown field or an invalid value returns 422.
    options: dict[str, Any] = Field(default_factory=dict)


class ExperimentCreate(RunSettings):
    name: str = Field(min_length=1, max_length=200)
    # Explicit configuration list (each a RagOptions dict; optional `label`) and/or a product grid.
    configs: list[dict[str, Any]] | None = None
    grid: dict[str, list[Any]] | None = None


# ---------------------------------------------------------------- helpers


def _progress(run: dict) -> dict:
    total, done = run["progress_total"], run["progress_done"]
    return {"done": done, "total": total, "percent": round(done * 100 / total, 1) if total else 0.0}


def _run_view(run: dict, with_metrics: bool = True) -> dict:
    view = {key: value for key, value in run.items() if key not in ("progress_done", "progress_total", "metrics")}
    view["progress"] = _progress(run)
    view["with_answers"] = bool((run.get("config") or {}).get("with_answers"))
    view["metrics"] = run.get("metrics") if with_metrics else None
    view["summary"] = _headline(run.get("metrics"))
    return view


def _headline(metrics: dict | None) -> dict | None:
    """A few headline numbers to show in lists (the full summary is in `metrics`)."""
    if not metrics:
        return None
    retrieval, answers = metrics.get("retrieval") or {}, metrics.get("answers") or {}
    return {
        "questions": metrics.get("count"),
        "k": retrieval.get("k"),
        "hit_at_1": retrieval.get("hit_at_1"),
        "hit_at_k": retrieval.get("hit_at_k"),
        "mrr": retrieval.get("mrr"),
        "ndcg": retrieval.get("ndcg"),
        "accuracy": answers.get("accuracy"),
        "faithfulness": answers.get("faithfulness"),
        "citation_accuracy": answers.get("citation_accuracy"),
        "abstention": answers.get("abstention"),
        "retrieval_ok_answer_wrong": answers.get("retrieval_ok_answer_wrong"),
        "failed": metrics.get("failed"),
    }


async def _dataset_or_404(dataset_id: UUID) -> dict:
    found = await store.get_dataset(dataset_id)
    if found is None:
        raise HTTPException(404, "Dataset not found")
    return found


async def _run_or_404(run_id: UUID) -> dict:
    run = await store.get_run(run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return run


async def _experiment_or_404(experiment_id: UUID) -> dict:
    experiment = await store.get_experiment(experiment_id)
    if experiment is None:
        raise HTTPException(404, "Experiment not found")
    return experiment


async def _cases(dataset_id: UUID, config: runner.RunConfig) -> tuple[list[dict], int]:
    """(all the dataset's questions, number matching the selection). `scope_to_dataset` is built from all questions."""
    questions = await store.get_questions(dataset_id)
    selected = len(runner.select_cases(questions, config))
    if not selected:
        raise HTTPException(422, "No question matches the selection (check `limit`, `question_types` and the dataset)")
    return questions, selected


async def _scoped(options: RagOptions, cases: list[dict], config: runner.RunConfig) -> RagOptions:
    try:
        return await runner.scope_options(options, cases, config)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _download(content: str, media_type: str, filename: str) -> Response:
    return Response(
        content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )


def _json_export(payload: dict, filename: str) -> Response:
    return _download(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), "application/json; charset=utf-8", filename
    )


# ---------------------------------------------------------------- options


@router.get("/options")
async def options():
    """For the UI to build its form: the RagOptions schema and defaults, question types, error tags."""
    return {
        "rag_options_schema": RagOptions.model_json_schema(),
        "rag_options_defaults": RagOptions().resolved().model_dump(mode="json"),
        "question_types": [{"id": key, "label": dataset.TYPE_LABELS[key]} for key in dataset.QUESTION_TYPES],
        "error_tags": [{"id": key, "label": label} for key, label in scoring.ERROR_LABELS.items()],
        "run_statuses": list(RunStatus.__args__),
        "max_experiment_configs": matrix.MAX_CONFIGS,
    }


# ---------------------------------------------------------------- datasets


@router.get("/datasets")
async def list_datasets():
    return await store.list_datasets()


@router.post("/datasets/import", status_code=201)
async def import_dataset(body: DatasetImport):
    try:
        cases = dataset.parse_jsonl(body.jsonl) if body.jsonl is not None else dataset.parse_items(body.questions)
    except dataset.DatasetError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not cases:
        raise HTTPException(422, "The dataset has no questions")
    dataset_id = await store.save_dataset(body.name.strip(), body.description, cases, body.replace)
    if dataset_id is None:
        raise HTTPException(409, "A dataset with this name already exists; send `replace: true` to replace it")
    found = await store.get_dataset(dataset_id)
    return {**found, "type_counts": dataset.type_counts(cases)}


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: UUID):
    found = await _dataset_or_404(dataset_id)
    questions = await store.get_questions(dataset_id)
    return {**found, "type_counts": dataset.type_counts(questions), "questions": questions}


@router.get("/datasets/{dataset_id}/export", response_class=PlainTextResponse)
async def export_dataset(dataset_id: UUID):
    """Returns the dataset as importable JSONL."""
    await _dataset_or_404(dataset_id)
    lines = [
        json.dumps(dataset.to_jsonl_record(q), ensure_ascii=False) for q in await store.get_questions(dataset_id)
    ]
    return _download("\n".join(lines) + "\n", "application/x-ndjson; charset=utf-8", f"eval-dataset-{dataset_id}.jsonl")


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(dataset_id: UUID):
    await _dataset_or_404(dataset_id)
    runs, _ = await store.list_runs(dataset_id=dataset_id, limit=500)
    if any(run["status"] in store.ACTIVE for run in runs):
        raise HTTPException(409, "A run is in progress on this dataset; cancel it first")
    await store.delete_dataset(dataset_id)


# ---------------------------------------------------------------- runs


@router.post("/runs", status_code=202)
async def create_run(body: RunCreate):
    found = await _dataset_or_404(body.dataset_id)
    resolved, reason = matrix.validate_options(body.options)
    if resolved is None:
        raise HTTPException(422, reason)
    config = body.run_config()
    cases, total = await _cases(body.dataset_id, config)
    resolved = await _scoped(resolved, cases, config)
    run = await store.create_run(
        name=body.name or matrix.describe(body.options),
        dataset_id=found["id"],
        dataset_name=found["name"],
        options=resolved.model_dump(mode="json"),
        requested_options=body.options,
        config=config.to_dict(),
        models=runner.model_names(resolved, config),
        worker=runner.manager.worker,
    )
    runner.manager.enqueue(run["id"])
    run["progress_total"] = total
    return _run_view(run)


@router.get("/runs")
async def list_runs(
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    dataset_id: UUID | None = None,
    experiment_id: UUID | None = None,
    status: RunStatus | None = None,
):
    await store.fail_stale_runs()
    items, total = await store.list_runs(
        limit=limit, offset=offset, dataset_id=dataset_id, experiment_id=experiment_id, status=status
    )
    return {
        "items": [_run_view(run, with_metrics=False) for run in items],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.get("/runs/{run_id}")
async def get_run(run_id: UUID):
    """Status, progress and summary metrics. For per-question results use `/runs/{id}/results`."""
    return _run_view(await _run_or_404(run_id))


@router.get("/runs/{run_id}/results")
async def get_results(
    run_id: UUID,
    only_failed: bool = Query(False, description="Only questions that have an error tag"),
    question_type: str | None = None,
    include_content: bool = Query(True, description="Whether to include the chunk texts"),
):
    await _run_or_404(run_id)
    results = await store.get_results(run_id)
    if only_failed:
        results = [r for r in results if r["error_tags"]]
    if question_type:
        results = [r for r in results if (r["question_type"] or "untyped") == question_type]
    if not include_content:
        for result in results:
            result["hits"] = [{k: v for k, v in hit.items() if k != "content"} for hit in result["hits"]]
    return {"run_id": run_id, "count": len(results), "items": results}


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: UUID):
    run = await _run_or_404(run_id)
    if run["status"] not in store.ACTIVE:
        raise HTTPException(409, f"The run has already finished (status: {run['status']})")
    await store.request_cancel(run_id)
    runner.manager.cancel_current(run_id)
    return _run_view(await _run_or_404(run_id))


@router.delete("/runs/{run_id}", status_code=204)
async def delete_run(run_id: UUID):
    run = await _run_or_404(run_id)
    if run["status"] in store.ACTIVE:
        raise HTTPException(409, "A run in progress cannot be deleted; cancel it first")
    await store.delete_run(run_id)


@router.get("/runs/{run_id}/export")
async def export_run(run_id: UUID, format: ExportFormat = "json"):
    run = await _run_or_404(run_id)
    results = await store.get_results(run_id)
    if format == "markdown":
        return _download(report.run_report(run, results), "text/markdown; charset=utf-8", f"eval-run-{run_id}.md")
    return _json_export({"run": _run_view(run), "results": results}, f"eval-run-{run_id}.json")


# ---------------------------------------------------------------- comparison


async def _comparison(base: UUID, candidate: UUID) -> dict:
    if base == candidate:
        raise HTTPException(422, "Two different runs are needed for a comparison")
    base_run, candidate_run = await _run_or_404(base), await _run_or_404(candidate)
    for run in (base_run, candidate_run):
        if run["metrics"] is None:
            raise HTTPException(409, f"The run has no results yet: {run['name']} (status: {run['status']})")
    return compare.compare_runs(
        base_run, await store.get_results(base), candidate_run, await store.get_results(candidate)
    )


@router.get("/compare")
async def compare_runs(base: UUID, candidate: UUID):
    """`candidate` relative to `base`: metric differences and which questions improved/regressed."""
    return await _comparison(base, candidate)


@router.get("/compare/export")
async def export_comparison(base: UUID, candidate: UUID, format: ExportFormat = "markdown"):
    comparison = await _comparison(base, candidate)
    if format == "markdown":
        return _download(report.comparison_report(comparison), "text/markdown; charset=utf-8", "eval-compare.md")
    return _json_export(comparison, "eval-compare.json")


# ---------------------------------------------------------------- experiment matrix


def _experiment_status(runs: list[dict]) -> str:
    statuses = {run["status"] for run in runs}
    if statuses & {"queued", "running"}:
        return "running"
    if "completed" in statuses:
        return "completed"
    if statuses <= {"skipped"}:
        return "skipped"
    return "cancelled" if "cancelled" in statuses else "failed"


def _experiment_view(experiment: dict, runs: list[dict]) -> dict:
    done = sum(run["progress_done"] for run in runs if run["status"] != "skipped")
    total = sum(run["progress_total"] for run in runs if run["status"] != "skipped")
    return {
        **experiment,
        "status": _experiment_status(runs),
        "progress": {
            "runs_finished": sum(1 for run in runs if run["status"] in store.FINISHED),
            "runs_total": len(runs),
            "questions_done": done,
            "questions_total": total,
        },
        "skipped": [
            {"label": run["name"], "requested_options": run["requested_options"], "reason": run["error"]}
            for run in runs
            if run["status"] == "skipped"
        ],
        "rows": report.experiment_rows(runs),
    }


@router.post("/experiments", status_code=202)
async def create_experiment(body: ExperimentCreate):
    """Runs the configurations in order. Those with an invalid/nonexistent option are skipped, with the reason saved."""
    found = await _dataset_or_404(body.dataset_id)
    try:
        entries = matrix.plan(body.configs, body.grid)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    config = body.run_config()
    cases, total = await _cases(body.dataset_id, config)
    for entry in entries:
        if entry["options"] is not None:
            scoped = await _scoped(RagOptions(**entry["options"]), cases, config)
            entry["options"] = scoped.model_dump(mode="json")
    experiment = await store.create_experiment(
        body.name.strip(),
        found["id"],
        found["name"],
        {**config.to_dict(), "configs": body.configs, "grid": body.grid},
    )
    runs = []
    for position, entry in enumerate(entries, start=1):
        skipped = entry["options"] is None
        run = await store.create_run(
            name=entry["label"],
            dataset_id=found["id"],
            dataset_name=found["name"],
            options=entry["options"] or {},
            requested_options=entry["requested"],
            config=config.to_dict(),
            models={} if skipped else runner.model_names(RagOptions(**entry["options"]), config),
            worker=runner.manager.worker,
            status="skipped" if skipped else "queued",
            error=entry["skip_reason"],
            experiment_id=experiment["id"],
            experiment_position=position,
        )
        if not skipped:
            runner.manager.enqueue(run["id"])
            run["progress_total"] = total
        runs.append(run)
    return _experiment_view(experiment, runs)


@router.get("/experiments")
async def list_experiments(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    items, total = await store.list_experiments(limit, offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/experiments/{experiment_id}")
async def get_experiment(experiment_id: UUID):
    """The experiment's summary table: each configuration is a row (`rows`), skipped ones with reasons (`skipped`)."""
    experiment = await _experiment_or_404(experiment_id)
    return _experiment_view(experiment, await store.experiment_runs(experiment_id))


@router.post("/experiments/{experiment_id}/cancel")
async def cancel_experiment(experiment_id: UUID):
    experiment = await _experiment_or_404(experiment_id)
    for run in await store.experiment_runs(experiment_id):
        if run["status"] in store.ACTIVE:
            await store.request_cancel(run["id"])
            runner.manager.cancel_current(run["id"])
    return _experiment_view(experiment, await store.experiment_runs(experiment_id))


@router.delete("/experiments/{experiment_id}", status_code=204)
async def delete_experiment(experiment_id: UUID):
    await _experiment_or_404(experiment_id)
    if any(run["status"] in store.ACTIVE for run in await store.experiment_runs(experiment_id)):
        raise HTTPException(409, "An experiment in progress cannot be deleted; cancel it first")
    await store.delete_experiment(experiment_id)


@router.get("/experiments/{experiment_id}/export")
async def export_experiment(experiment_id: UUID, format: ExportFormat = "json"):
    experiment = await _experiment_or_404(experiment_id)
    runs = await store.experiment_runs(experiment_id)
    if format == "markdown":
        markdown = report.experiment_report(experiment, runs)
        return _download(markdown, "text/markdown; charset=utf-8", f"eval-experiment-{experiment_id}.md")
    return _json_export(_experiment_view(experiment, runs), f"eval-experiment-{experiment_id}.json")
