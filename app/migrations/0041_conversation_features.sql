-- Conversation features: pinning, archiving, persistent per-conversation options, history summary,
-- message metadata (source verification, warnings, interruption) and old versions of regenerated answers.
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS pinned boolean NOT NULL DEFAULT false;
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS archived boolean NOT NULL DEFAULT false;
-- {"options": {RagOptions fields}, "generation": {generation fields}, "collection_ids": [...]}
ALTER TABLE conversations ADD COLUMN IF NOT EXISTS options jsonb NOT NULL DEFAULT '{}';
-- The LLM summary of the old messages that fall outside the window, and the last message the summary covers.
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
    -- When this version was generated (the message time before the new one replaced it).
    created_at  timestamptz NOT NULL DEFAULT now(),
    replaced_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (message_id, version)
);
