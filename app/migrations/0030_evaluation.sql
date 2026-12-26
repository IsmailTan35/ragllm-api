-- Değerlendirme: veri kümeleri, çalıştırmalar, soru bazında sonuçlar, deney matrisleri.
-- Yazan: app/evaluation/store.py. Uç noktalar: app/routers/evaluation.py.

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
    -- Dosyadaki sıra (1 tabanlı); çalıştırmalar bu sırayla ilerler.
    position        integer NOT NULL,
    external_id     text,
    question        text NOT NULL,
    -- Beklenen belge adları; cevapsız sorularda boş liste.
    expected_files  jsonb NOT NULL DEFAULT '[]',
    expected_page   integer,
    expected_answer text,
    question_type   text,
    language        text,
    -- false: cevabı belgelerde olmayan soru (beklenen: modelin bilmediğini söylemesi).
    answerable      boolean NOT NULL DEFAULT true,
    -- Cevapta geçmesi gereken sayı/kod/ifadeler: [["14"], ["gri", "gray"]] (iç liste = seçenekler).
    key_facts       jsonb NOT NULL DEFAULT '[]',
    -- Cevabı içeren parçayı tanıtan belge alıntıları (parça düzeyi ölçüm ve atıf kontrolü).
    evidence        jsonb NOT NULL DEFAULT '[]',
    extra           jsonb NOT NULL DEFAULT '{}',
    UNIQUE (dataset_id, position)
);

-- Deney matrisi: aynı veri kümesinde sırayla çalıştırılan yapılandırmalar (her biri bir eval_runs satırı).
CREATE TABLE IF NOT EXISTS eval_experiments (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at   timestamptz NOT NULL DEFAULT now(),
    name         text NOT NULL,
    dataset_id   uuid REFERENCES eval_datasets(id) ON DELETE SET NULL,
    dataset_name text,
    -- İstek: {configs, grid, with_answers, judge, judge_model, limit, question_types}
    config       jsonb NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id                  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at          timestamptz NOT NULL DEFAULT now(),
    started_at          timestamptz,
    finished_at         timestamptz,
    name                text NOT NULL,
    -- Veri kümesi silinse de çalıştırma kalır (sorular sonuç satırlarında saklıdır).
    dataset_id          uuid REFERENCES eval_datasets(id) ON DELETE SET NULL,
    dataset_name        text,
    experiment_id       uuid REFERENCES eval_experiments(id) ON DELETE CASCADE,
    experiment_position integer,
    -- queued, running, completed, failed, cancelled, skipped (deney matrisinde atlanan yapılandırma)
    status              text NOT NULL DEFAULT 'queued',
    -- Çözülmüş RagOptions (varsayılanlar doldurulmuş) ve istekte verilen hali.
    options             jsonb NOT NULL DEFAULT '{}',
    requested_options   jsonb NOT NULL DEFAULT '{}',
    -- {with_answers, judge, judge_model, limit, question_types}
    config              jsonb NOT NULL DEFAULT '{}',
    -- {llm, embed, judge}
    models              jsonb NOT NULL DEFAULT '{}',
    progress_done       integer NOT NULL DEFAULT 0,
    progress_total      integer NOT NULL DEFAULT 0,
    -- app.evaluation.metrics.aggregate çıktısı.
    metrics             jsonb,
    -- Getirilen parça kimliklerinin özeti; iki çalıştırmada aynıysa arama sonuçları aynıdır.
    fingerprint         text,
    -- Hata ya da atlama nedeni.
    error               text,
    cancel_requested    boolean NOT NULL DEFAULT false,
    -- Çalıştıran süreç ("<host>:api" / "<host>:cli") ve son yaşam işareti (yarım kalanları bulmak için).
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
    -- Sorunun çalıştırma anındaki tam hali (beklenen belgeler, referans cevap, anahtar bilgiler...).
    question_data  jsonb NOT NULL DEFAULT '{}',
    -- Aramada kullanılan sorgu.
    query          text,
    -- Getirilen parçalar, modele verildiği sırayla: [{n, chunk_id, document_id, filename, page, content, score, ...}]
    hits           jsonb NOT NULL DEFAULT '[]',
    -- Üretilen cevap (yalnızca arama çalıştırmalarında NULL).
    answer         text,
    -- Aşama süreleri (ms): hattın süreleri + judge_correctness_ms, judge_faithfulness_ms.
    timings        jsonb NOT NULL DEFAULT '{}',
    -- Hattın o sorudaki serbest biçimli iz verisi (Trace.extra): reranker durumu, genişletilmiş sorgular,
    -- kullanılan vektör deposu... Bir seçeneğin gerçekten uygulanıp uygulanmadığı buradan anlaşılır.
    extra          jsonb NOT NULL DEFAULT '{}',
    -- app.evaluation.metrics.retrieval_metrics çıktısı; beklenen belgesi olmayan soruda NULL.
    retrieval      jsonb,
    -- app.evaluation.scoring.score_answer çıktısı; cevap üretilmediyse NULL.
    answer_metrics jsonb,
    error_tags     jsonb NOT NULL DEFAULT '[]',
    error          text,
    UNIQUE (run_id, position)
);
