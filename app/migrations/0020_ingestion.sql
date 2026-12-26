-- Document processing (wave 1): collections, duplicate detection, chunking settings, progress, tags,
-- chunk metadata and extracted text. Additive only; existing columns and rows are not touched.

-- ---------------------------------------------------------------- collections
CREATE TABLE IF NOT EXISTS collections (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    description text NOT NULL DEFAULT '',
    is_default  boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- The name is unique case-insensitively; there can be at most one default collection.
CREATE UNIQUE INDEX IF NOT EXISTS collections_name_idx ON collections (lower(name));
CREATE UNIQUE INDEX IF NOT EXISTS collections_default_idx ON collections (is_default) WHERE is_default;

-- The default collection's id is fixed: the column default and the code (app/ingest/collections.py) use it.
INSERT INTO collections (id, name, description, is_default)
VALUES ('00000000-0000-0000-0000-000000000001', 'Varsayılan', 'Koleksiyon seçilmeden yüklenen belgeler', true)
ON CONFLICT DO NOTHING;

-- ---------------------------------------------------------------- documents
ALTER TABLE documents
    -- A document is in exactly one collection; existing documents fall into the default collection.
    ADD COLUMN IF NOT EXISTS collection_id uuid NOT NULL
        DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES collections(id),
    -- SHA-256 digest of the file content (duplicate detection). Filled in at startup for old documents.
    ADD COLUMN IF NOT EXISTS content_hash text,
    -- file | url | text
    ADD COLUMN IF NOT EXISTS source_type text NOT NULL DEFAULT 'file',
    ADD COLUMN IF NOT EXISTS source_url text,
    -- Extension of the stored file (no dot, lowercase): pdf, html, xlsx...
    ADD COLUMN IF NOT EXISTS file_type text,
    ADD COLUMN IF NOT EXISTS tags text[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}',
    -- The settings the document was chunked with: {strategy, size, overlap, contextual, semantic_threshold}.
    -- NULL: a document processed in wave 0 (before settings were stored).
    ADD COLUMN IF NOT EXISTS chunking jsonb,
    -- Processing stage: queued | extracting | ocr | chunking | embedding | writing | done | failed
    ADD COLUMN IF NOT EXISTS stage text,
    ADD COLUMN IF NOT EXISTS progress smallint,
    ADD COLUMN IF NOT EXISTS stage_detail text,
    -- Last heartbeat of the processing worker; if it is stale the job counts as interrupted.
    ADD COLUMN IF NOT EXISTS heartbeat_at timestamptz,
    -- Total character count of the extracted text.
    ADD COLUMN IF NOT EXISTS char_count integer,
    -- If reindexing fails the old chunks stay, the document goes back to 'ready', the error is written here.
    ADD COLUMN IF NOT EXISTS reindex_error text,
    ADD COLUMN IF NOT EXISTS processed_at timestamptz,
    ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();

CREATE INDEX IF NOT EXISTS documents_content_hash_idx ON documents (content_hash);
CREATE INDEX IF NOT EXISTS documents_collection_idx ON documents (collection_id);
CREATE INDEX IF NOT EXISTS documents_tags_idx ON documents USING gin (tags);

-- ---------------------------------------------------------------- chunks
-- All the new columns are nullable/defaulted: old code and old rows are not affected.
ALTER TABLE chunks
    -- The heading path where the chunk starts, outermost first: {"Kurulum", "Gereksinimler"}.
    ADD COLUMN IF NOT EXISTS heading_path text[] NOT NULL DEFAULT '{}',
    -- The range within the document's extracted full text (document_pages, pages joined with "\n\n"):
    -- content = full_text[char_start:char_end]. NULL for wave 0 chunks.
    ADD COLUMN IF NOT EXISTS char_start integer,
    ADD COLUMN IF NOT EXISTS char_end integer,
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}';

-- ---------------------------------------------------------------- extracted text
-- The document's normalized page texts. Full text = the pages joined with "\n\n" in idx order.
CREATE TABLE IF NOT EXISTS document_pages (
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx         integer NOT NULL,
    -- Page / slide / worksheet number in the source; NULL for types that have no notion of a page.
    page        integer,
    char_start  integer NOT NULL,
    content     text NOT NULL,
    PRIMARY KEY (document_id, idx)
);
