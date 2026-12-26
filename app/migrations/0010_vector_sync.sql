-- For syncing the second vector store (Qdrant): send a notification when `chunks` changes.
-- The document processing code knows nothing about Qdrant; the backend listens on the `chunks_changed`
-- channel and syncs by comparing ids (see app/vectorstores/sync.py). If Qdrant is not in use, the only
-- effect of these triggers is a NOTIFY nobody listens to.

-- Chunks updated in place (the id stays the same, the content or the vector changes). Added and deleted
-- chunks are found by comparing ids, so they are not written here.
CREATE TABLE IF NOT EXISTS vector_sync_dirty (
    chunk_id  bigint PRIMARY KEY,
    marked_at timestamptz NOT NULL DEFAULT now()
);

CREATE OR REPLACE FUNCTION chunks_notify_changed() RETURNS trigger AS $$
BEGIN
    PERFORM pg_notify('chunks_changed', TG_OP);
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION chunks_mark_dirty() RETURNS trigger AS $$
BEGIN
    INSERT INTO vector_sync_dirty (chunk_id) VALUES (NEW.id)
    ON CONFLICT (chunk_id) DO UPDATE SET marked_at = now();
    RETURN NULL;
END;
$$ LANGUAGE plpgsql;

-- Per statement, not per row: a load of 1000 chunks produces a single notification.
-- It also fires for chunks deleted through ON DELETE CASCADE when a document is deleted.
DROP TRIGGER IF EXISTS chunks_changed_notify ON chunks;
CREATE TRIGGER chunks_changed_notify
    AFTER INSERT OR UPDATE OR DELETE ON chunks
    FOR EACH STATEMENT EXECUTE FUNCTION chunks_notify_changed();

DROP TRIGGER IF EXISTS chunks_truncated_notify ON chunks;
CREATE TRIGGER chunks_truncated_notify
    AFTER TRUNCATE ON chunks
    FOR EACH STATEMENT EXECUTE FUNCTION chunks_notify_changed();

DROP TRIGGER IF EXISTS chunks_dirty_mark ON chunks;
CREATE TRIGGER chunks_dirty_mark
    AFTER UPDATE OF content, embedding, document_id ON chunks
    FOR EACH ROW EXECUTE FUNCTION chunks_mark_dirty();
