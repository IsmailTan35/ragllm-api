-- One trace record per chat request. Written by: app/rag/tracing.py
CREATE TABLE IF NOT EXISTS traces (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      timestamptz NOT NULL DEFAULT now(),
    -- When a conversation is deleted its traces are deleted too (the question text is kept in the trace as well).
    conversation_id uuid REFERENCES conversations(id) ON DELETE CASCADE,
    -- The message of the generated answer; NULL if no answer could be generated.
    message_id      bigint REFERENCES messages(id) ON DELETE SET NULL,
    question        text NOT NULL,
    rewritten_query text,
    model           text,
    -- The resolved RagOptions for that request.
    options         jsonb NOT NULL DEFAULT '{}',
    -- Stage durations (ms): rewrite_ms, embed_ms, search_ms, first_token_ms, llm_ms, total_ms.
    -- Adding a new stage needs no migration; a new key is written.
    timings         jsonb NOT NULL DEFAULT '{}',
    -- The retrieved chunks, in the order given to the model:
    -- [{n, chunk_id, document_id, filename, page, vector_rank, keyword_rank, vector_score, keyword_score, score}]
    hits            jsonb NOT NULL DEFAULT '[]',
    -- Free-form extra data from the stages (e.g. reranker scores, expanded queries).
    extra           jsonb NOT NULL DEFAULT '{}',
    error           text
);

CREATE INDEX IF NOT EXISTS traces_created_idx ON traces (created_at DESC, id);
CREATE INDEX IF NOT EXISTS traces_conversation_idx ON traces (conversation_id);
