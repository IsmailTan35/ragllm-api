-- Çalışma zamanı ayarları (yeniden başlatmadan değişir). Yazan: app/routers/_settings_store.py
-- Her bölüm (rag, generation, server) tek satırdır; yalnızca varsayılandan farklı alanlar saklanır.
CREATE TABLE IF NOT EXISTS app_settings (
    key        text PRIMARY KEY,
    value      jsonb NOT NULL DEFAULT '{}',
    updated_at timestamptz NOT NULL DEFAULT now()
);
