-- Runtime settings (they change without a restart). Written by: app/routers/_settings_store.py
-- Each section (rag, generation, server) is a single row; only fields that differ from the default are stored.
CREATE TABLE IF NOT EXISTS app_settings (
    key        text PRIMARY KEY,
    value      jsonb NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now()
);
