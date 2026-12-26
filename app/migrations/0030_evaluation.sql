-- Evaluation: datasets, runs, per-question results, experiment matrices.
-- Written by: app/evaluation/store.py. Endpoints: app/routers/evaluation.py.

CREATE TABLE IF NOT EXISTS eval_datasets (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL UNIQUE,
    description text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS eval_questions (
    id              bigserial PRIMARY KEY,
    dataset_id      uuid NOT NULL REFERENCES eval_datasets(id) ON DELETE CASCADE,
    -- Order in the file (1-based); runs proceed in this order.
    position        integer NOT NULL,
    external_id     text,
    question        text NOT NULL,
    -- Expected document names; an empty list for unanswerable questions.
    expected_files  jsonb NOT NULL DEFAULT '[]',
    expected_page   integer,
    expected_answer text,
    question_type   text,
    language        text,
    -- false: a question whose answer is not in the documents (expected: the model says it does not know).
    answerable      boolean NOT NULL DEFAULT true,
    -- Numbers/codes/phrases that must appear in the answer: [["14"], ["gri", "gray"]] (inner list = alternatives).
    key_facts       jsonb NOT NULL DEFAULT '[]',
    -- Document excerpts that identify the chunk holding the answer (chunk-level metrics and citation check).
    evidence        jsonb NOT NULL DEFAULT '[]',
    extra           jsonb NOT NULL DEFAULT '{}',
    UNIQUE (dataset_id, position)
);

-- Experiment matrix: configurations run one after another on the same dataset (each one an eval_runs row).
CREATE TABLE IF NOT EXISTS eval_experiments (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at   timestamptz NOT NULL DEFAULT now(),
    name         text NOT NULL,
    dataset_id   uuid REFERENCES eval_datasets(id) ON DELETE SET NULL,
    dataset_name text,
    -- Request: {configs, grid, with_answers, judge, judge_model, limit, question_types}
    config       jsonb NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at          timestamptz NOT NULL DEFAULT now(),
    started_at          timestamptz,
    finished_at         timestamptz,
    name                text NOT NULL,
    -- The run stays even if the dataset is deleted (the questions are stored in the result rows).
    dataset_id          uuid REFERENCES eval_datasets(id) ON DELETE SET NULL,
    dataset_name        text,
    experiment_id       uuid REFERENCES eval_experiments(id) ON DELETE CASCADE,
    experiment_position integer,
    -- queued, running, completed, failed, cancelled, skipped (a configuration skipped in an experiment matrix)
    status              text NOT NULL DEFAULT 'queued',
    -- The resolved RagOptions (defaults filled in) and the form given in the request.
    options             jsonb NOT NULL DEFAULT '{}',
    requested_options   jsonb NOT NULL DEFAULT '{}',
    -- {with_answers, judge, judge_model, limit, question_types}
    config              jsonb NOT NULL DEFAULT '{}',
    -- {llm, embed, judge}
    models              jsonb NOT NULL DEFAULT '{}',
    progress_done       integer NOT NULL DEFAULT 0,
    progress_total      integer NOT NULL DEFAULT 0,
    -- Output of app.evaluation.metrics.aggregate.
    metrics             jsonb,
    -- Digest of the retrieved chunk ids; if it is the same in two runs the search results are the same.
    fingerprint         text,
    -- Error or the reason for skipping.
    error               text,
    cancel_requested    boolean NOT NULL DEFAULT false,
    -- The process running it ("<host>:api" / "<host>:cli") and its last heartbeat (to find interrupted runs).
    worker              text,
    heartbeat_at        timestamptz,
    duration_ms         double precision
);

CREATE INDEX IF NOT EXISTS eval_runs_created_idx ON eval_runs (created_at DESC, id);
CREATE INDEX IF NOT EXISTS eval_runs_dataset_idx ON eval_runs (dataset_id);
CREATE INDEX IF NOT EXISTS eval_runs_experiment_idx ON eval_runs (experiment_id, experiment_position);

CREATE TABLE IF NOT EXISTS eval_results (
    id             bigserial PRIMARY KEY,
    run_id         uuid NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    position       integer NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now(),
    question       text NOT NULL,
    question_type  text,
    -- The full question as it was at run time (expected documents, reference answer, key facts...).
    question_data  jsonb NOT NULL DEFAULT '{}',
    -- The query used for the search.
    query          text,
    -- Retrieved chunks, in the order given to the model: [{n, chunk_id, document_id, filename, page, content, score, ...}]
    hits           jsonb NOT NULL DEFAULT '[]',
    -- The generated answer (NULL in retrieval-only runs).
    answer         text,
    -- Stage durations (ms): the pipeline's durations + judge_correctness_ms, judge_faithfulness_ms.
    timings        jsonb NOT NULL DEFAULT '{}',
    -- The pipeline's free-form trace data for that question (Trace.extra): reranker status, expanded queries,
    -- the vector store used... This is where you can tell whether an option was really applied.
    extra          jsonb NOT NULL DEFAULT '{}',
    -- Output of app.evaluation.metrics.retrieval_metrics; NULL for a question with no expected document.
    retrieval      jsonb,
    -- Output of app.evaluation.scoring.score_answer; NULL if no answer was generated.
    answer_metrics jsonb,
    error_tags     jsonb NOT NULL DEFAULT '[]',
    error          text,
    UNIQUE (run_id, position)
);
