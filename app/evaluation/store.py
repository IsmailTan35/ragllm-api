"""Access to the evaluation tables (see app/migrations/0030_evaluation.sql)."""

import json
from typing import Any
from uuid import UUID

from .. import db

# A "running"/"queued" run with no heartbeat for longer than this is considered dead.
STALE_MINUTES = 30
ACTIVE = ("queued", "running")
FINISHED = ("completed", "failed", "cancelled", "skipped")


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# ---------------------------------------------------------------- datasets

_DATASET_SELECT = """
SELECT d.id, d.name, d.description, d.created_at, d.updated_at,
       (SELECT count(*) FROM eval_questions q WHERE q.dataset_id = d.id) AS question_count,
       (SELECT count(*) FROM eval_runs r WHERE r.dataset_id = d.id) AS run_count
FROM eval_datasets d
"""


async def list_datasets() -> list[dict]:
    datasets = await db.fetch_all(_DATASET_SELECT + " ORDER BY d.created_at DESC, d.id")
    rows = await db.fetch_all(
        "SELECT dataset_id, coalesce(question_type, 'untyped') AS question_type, count(*) AS n "
        "FROM eval_questions GROUP BY 1, 2"
    )
    types: dict[UUID, dict[str, int]] = {}
    for row in rows:
        types.setdefault(row["dataset_id"], {})[row["question_type"]] = row["n"]
    for dataset in datasets:
        dataset["type_counts"] = types.get(dataset["id"], {})
    return datasets


async def get_dataset(dataset_id: UUID) -> dict | None:
    return await db.fetch_one(_DATASET_SELECT + " WHERE d.id = %s", (dataset_id,))


async def get_dataset_by_name(name: str) -> dict | None:
    return await db.fetch_one(_DATASET_SELECT + " WHERE d.name = %s", (name,))


async def get_questions(dataset_id: UUID) -> list[dict]:
    return await db.fetch_all(
        "SELECT id, position, external_id, question, expected_files, expected_page, expected_answer, "
        "question_type, language, answerable, key_facts, evidence, extra "
        "FROM eval_questions WHERE dataset_id = %s ORDER BY position",
        (dataset_id,),
    )


async def save_dataset(name: str, description: str | None, cases: list[dict], replace: bool = False) -> UUID | None:
    """Writes the dataset and its questions in a single transaction.

    If the name already exists: with `replace` its questions are replaced (runs stay), otherwise None is returned.
    """
    async with db.pool.connection() as conn:
        async with conn.transaction():
            cur = await conn.execute("SELECT id FROM eval_datasets WHERE name = %s FOR UPDATE", (name,))
            existing = await cur.fetchone()
            if existing and not replace:
                return None
            if existing:
                dataset_id = existing["id"]
                await conn.execute(
                    "UPDATE eval_datasets SET description = coalesce(%s, description), updated_at = now() "
                    "WHERE id = %s",
                    (description, dataset_id),
                )
                await conn.execute("DELETE FROM eval_questions WHERE dataset_id = %s", (dataset_id,))
            else:
                cur = await conn.execute(
                    "INSERT INTO eval_datasets (name, description) VALUES (%s, %s) RETURNING id",
                    (name, description),
                )
                dataset_id = (await cur.fetchone())["id"]
            for case in cases:
                await conn.execute(
                    "INSERT INTO eval_questions (dataset_id, position, external_id, question, expected_files, "
                    "expected_page, expected_answer, question_type, language, answerable, key_facts, evidence, "
                    "extra) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb)",
                    (
                        dataset_id,
                        case["position"],
                        case.get("external_id"),
                        case["question"],
                        to_json(case.get("expected_files") or []),
                        case.get("expected_page"),
                        case.get("expected_answer"),
                        case.get("question_type"),
                        case.get("language"),
                        case.get("answerable", True),
                        to_json(case.get("key_facts") or []),
                        to_json(case.get("evidence") or []),
                        to_json(case.get("extra") or {}),
                    ),
                )
    return dataset_id


async def delete_dataset(dataset_id: UUID) -> bool:
    return await db.execute("DELETE FROM eval_datasets WHERE id = %s", (dataset_id,)) > 0


# ---------------------------------------------------------------- runs

_RUN_COLUMNS = (
    "id, created_at, started_at, finished_at, name, dataset_id, dataset_name, experiment_id, "
    "experiment_position, status, options, requested_options, config, models, progress_done, progress_total, "
    "metrics, fingerprint, error, cancel_requested, worker, heartbeat_at, duration_ms"
)


async def create_run(
    *,
    name: str,
    dataset_id: UUID | None,
    dataset_name: str | None,
    options: dict,
    requested_options: dict,
    config: dict,
    models: dict,
    worker: str,
    status: str = "queued",
    error: str | None = None,
    experiment_id: UUID | None = None,
    experiment_position: int | None = None,
) -> dict:
    return await db.fetch_one(
        "INSERT INTO eval_runs (name, dataset_id, dataset_name, options, requested_options, config, models, "
        "worker, heartbeat_at, status, error, experiment_id, experiment_position, finished_at) "
        "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, now(), %s, %s, %s, %s, "
        f"CASE WHEN %s = 'skipped' THEN now() END) RETURNING {_RUN_COLUMNS}",
        (
            name,
            dataset_id,
            dataset_name,
            to_json(options),
            to_json(requested_options),
            to_json(config),
            to_json(models),
            worker,
            status,
            error,
            experiment_id,
            experiment_position,
            status,
        ),
    )


async def get_run(run_id: UUID) -> dict | None:
    return await db.fetch_one(f"SELECT {_RUN_COLUMNS} FROM eval_runs WHERE id = %s", (run_id,))


async def list_runs(
    *,
    limit: int = 50,
    offset: int = 0,
    dataset_id: UUID | None = None,
    experiment_id: UUID | None = None,
    status: str | None = None,
) -> tuple[list[dict], int]:
    clauses, params = [], []
    for column, value in (("dataset_id", dataset_id), ("experiment_id", experiment_id), ("status", status)):
        if value is not None:
            clauses.append(f"{column} = %s")
            params.append(value)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    total = await db.fetch_one(f"SELECT count(*) AS n FROM eval_runs{where}", params)
    items = await db.fetch_all(
        f"SELECT {_RUN_COLUMNS} FROM eval_runs{where} ORDER BY created_at DESC, id LIMIT %s OFFSET %s",
        [*params, limit, offset],
    )
    return items, total["n"]


async def experiment_runs(experiment_id: UUID) -> list[dict]:
    return await db.fetch_all(
        f"SELECT {_RUN_COLUMNS} FROM eval_runs WHERE experiment_id = %s ORDER BY experiment_position, created_at",
        (experiment_id,),
    )


async def start_run(run_id: UUID, total: int, worker: str) -> bool:
    """Sets the run to `running`. Returns False if it was cancelled or deleted in the meantime."""
    updated = await db.execute(
        "UPDATE eval_runs SET status = 'running', started_at = coalesce(started_at, now()), "
        "progress_total = %s, worker = %s, heartbeat_at = now() "
        "WHERE id = %s AND status IN ('queued', 'running') AND NOT cancel_requested",
        (total, worker, run_id),
    )
    return updated > 0


async def add_result(run_id: UUID, result: dict) -> None:
    """Writes the result of one question and updates the progress (overwrites if the same question is rewritten)."""
    async with db.pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(
                "INSERT INTO eval_results (run_id, position, question, question_type, question_data, query, "
                "hits, answer, timings, extra, retrieval, answer_metrics, error_tags, error) "
                "VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s::jsonb, %s, %s::jsonb, %s::jsonb, %s::jsonb, "
                "%s::jsonb, %s::jsonb, %s) "
                "ON CONFLICT (run_id, position) DO UPDATE SET question = EXCLUDED.question, "
                "question_type = EXCLUDED.question_type, question_data = EXCLUDED.question_data, "
                "query = EXCLUDED.query, hits = EXCLUDED.hits, answer = EXCLUDED.answer, "
                "timings = EXCLUDED.timings, extra = EXCLUDED.extra, retrieval = EXCLUDED.retrieval, "
                "answer_metrics = EXCLUDED.answer_metrics, error_tags = EXCLUDED.error_tags, "
                "error = EXCLUDED.error, created_at = now()",
                (
                    run_id,
                    result["position"],
                    result["question"],
                    result.get("question_type"),
                    to_json(result.get("question_data") or {}),
                    result.get("query"),
                    to_json(result.get("hits") or []),
                    result.get("answer"),
                    to_json(result.get("timings") or {}),
                    to_json(result.get("extra") or {}),
                    to_json(result["retrieval"]) if result.get("retrieval") is not None else None,
                    to_json(result["answer_metrics"]) if result.get("answer_metrics") is not None else None,
                    to_json(result.get("error_tags") or []),
                    result.get("error"),
                ),
            )
            await conn.execute(
                "UPDATE eval_runs SET heartbeat_at = now(), "
                "progress_done = (SELECT count(*) FROM eval_results WHERE run_id = %s) WHERE id = %s",
                (run_id, run_id),
            )
            # Runs waiting in the same process's queue count as alive too (they are behind a long run).
            await conn.execute(
                "UPDATE eval_runs SET heartbeat_at = now() WHERE status = 'queued' "
                "AND worker = (SELECT worker FROM eval_runs WHERE id = %s)",
                (run_id,),
            )


async def finish_run(
    run_id: UUID, status: str, metrics: dict | None, fingerprint: str | None = None, error: str | None = None
) -> None:
    await db.execute(
        "UPDATE eval_runs SET status = %s, metrics = %s::jsonb, fingerprint = %s, error = %s, finished_at = now(), "
        "heartbeat_at = now(), "
        "duration_ms = round((extract(epoch FROM now() - coalesce(started_at, created_at)) * 1000)::numeric, 1) "
        "WHERE id = %s",
        (status, to_json(metrics) if metrics is not None else None, fingerprint, error, run_id),
    )


async def request_cancel(run_id: UUID) -> dict | None:
    """Requests cancellation. A queued run becomes `cancelled` at once; a running one stops at the first chance."""
    return await db.fetch_one(
        "UPDATE eval_runs SET cancel_requested = true, "
        "status = CASE WHEN status = 'queued' THEN 'cancelled' ELSE status END, "
        "finished_at = CASE WHEN status = 'queued' THEN now() ELSE finished_at END "
        f"WHERE id = %s AND status IN ('queued', 'running') RETURNING {_RUN_COLUMNS}",
        (run_id,),
    )


async def cancel_requested(run_id: UUID) -> bool:
    row = await db.fetch_one("SELECT cancel_requested FROM eval_runs WHERE id = %s", (run_id,))
    return row is None or row["cancel_requested"]


async def delete_run(run_id: UUID) -> bool:
    return await db.execute("DELETE FROM eval_runs WHERE id = %s", (run_id,)) > 0


async def get_results(run_id: UUID) -> list[dict]:
    return await db.fetch_all(
        "SELECT position, created_at, question, question_type, question_data, query, hits, answer, timings, extra, "
        "retrieval, answer_metrics, error_tags, error FROM eval_results WHERE run_id = %s ORDER BY position",
        (run_id,),
    )


async def fail_stale_runs() -> int:
    """Sets runs whose process has died (stale heartbeat) to `failed`."""
    return await db.execute(
        "UPDATE eval_runs SET status = 'failed', finished_at = now(), "
        "error = 'The process running it is not responding (it may have been restarted or shut down).' "
        "WHERE status IN ('queued', 'running') AND heartbeat_at < now() - make_interval(mins => %s)",
        (STALE_MINUTES,),
    )


async def unfinished_runs(worker: str) -> list[dict]:
    """Runs left over from this process's previous lifetime (to resume after a restart)."""
    return await db.fetch_all(
        f"SELECT {_RUN_COLUMNS} FROM eval_runs WHERE worker = %s AND status IN ('queued', 'running') "
        "ORDER BY (status = 'running') DESC, created_at, experiment_position",
        (worker,),
    )


# ---------------------------------------------------------------- experiments


async def create_experiment(name: str, dataset_id: UUID, dataset_name: str, config: dict) -> dict:
    return await db.fetch_one(
        "INSERT INTO eval_experiments (name, dataset_id, dataset_name, config) VALUES (%s, %s, %s, %s::jsonb) "
        "RETURNING id, created_at, name, dataset_id, dataset_name, config",
        (name, dataset_id, dataset_name, to_json(config)),
    )


async def get_experiment(experiment_id: UUID) -> dict | None:
    return await db.fetch_one(
        "SELECT id, created_at, name, dataset_id, dataset_name, config FROM eval_experiments WHERE id = %s",
        (experiment_id,),
    )


async def list_experiments(limit: int = 50, offset: int = 0) -> tuple[list[dict], int]:
    total = await db.fetch_one("SELECT count(*) AS n FROM eval_experiments")
    items = await db.fetch_all(
        "SELECT e.id, e.created_at, e.name, e.dataset_id, e.dataset_name, "
        "count(r.id) AS run_count, "
        "count(r.id) FILTER (WHERE r.status = 'completed') AS completed, "
        "count(r.id) FILTER (WHERE r.status IN ('queued', 'running')) AS active, "
        "count(r.id) FILTER (WHERE r.status = 'skipped') AS skipped, "
        "count(r.id) FILTER (WHERE r.status IN ('failed', 'cancelled')) AS failed "
        "FROM eval_experiments e LEFT JOIN eval_runs r ON r.experiment_id = e.id "
        "GROUP BY e.id ORDER BY e.created_at DESC, e.id LIMIT %s OFFSET %s",
        (limit, offset),
    )
    return items, total["n"]


async def delete_experiment(experiment_id: UUID) -> bool:
    return await db.execute("DELETE FROM eval_experiments WHERE id = %s", (experiment_id,)) > 0
