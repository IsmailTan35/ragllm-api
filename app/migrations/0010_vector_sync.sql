-- İkinci vektör deposunun (Qdrant) eşitlenmesi için: `chunks` değişince bildirim gönder.
-- Belge işleme kodu Qdrant'ı bilmez; backend `chunks_changed` kanalını dinler ve kimlik
-- karşılaştırarak eşitler (bkz. app/vectorstores/sync.py). Qdrant kullanılmıyorsa bu tetikleyicilerin
-- tek etkisi, kimsenin dinlemediği bir NOTIFY'dır.

-- Yerinde güncellenen parçalar (kimlik aynı kalır, içerik ya da vektör değişir). Eklenen ve silinen
-- parçalar kimlik karşılaştırmasıyla bulunduğu için buraya yazılmaz.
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

-- Satır başına değil komut başına: 1000 parçalık bir yükleme tek bildirim üretir.
-- Belge silinince ON DELETE CASCADE ile silinen parçalar için de çalışır.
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
