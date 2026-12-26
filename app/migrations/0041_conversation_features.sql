-- Sohbet işlemleri: sabitleme, arşivleme, sohbet bazında kalıcı seçenekler, geçmiş özeti,
-- mesaj üst verisi (kaynak doğrulama, uyarılar, yarıda kesilme) ve yeniden üretilen cevapların eski sürümleri.
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS pinned boolean NOT NULL DEFAULT false;
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS archived boolean NOT NULL DEFAULT false;
-- {"options": {RagOptions alanları}, "generation": {üretim alanları}, "collection_ids": [...]}
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS options jsonb NOT NULL DEFAULT '{}';
-- Pencerenin dışında kalan eski mesajların LLM özeti ve özetin kapsadığı son mesaj.
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summary text;
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS summary_upto bigint;

-- {trace_id, model, used_sources, invalid_citations, warnings, interrupted, no_answer, followups, ...}
ALTER TABLE messages ADD COLUMN IF NOT EXISTS meta jsonb NOT NULL DEFAULT '{}';

CREATE TABLE IF NOT EXISTS message_versions (
    id          bigserial PRIMARY KEY,
    message_id  bigint NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    version     integer NOT NULL,
    content     text NOT NULL,
    sources     jsonb NOT NULL DEFAULT '[]',
    meta        jsonb NOT NULL DEFAULT '{}',
    -- Bu sürümün üretildiği an (yerine yenisi yazılmadan önceki mesaj zamanı).
    created_at  timestamptz NOT NULL DEFAULT now(),
    replaced_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (message_id, version)
);
