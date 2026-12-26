-- Belge işleme (dalga 1): koleksiyonlar, kopya tespiti, parçalama ayarları, ilerleme, etiketler,
-- parça üstverisi ve çıkarılmış metin. Yalnızca ekleme yapar; var olan sütun ve satırlara dokunmaz.

-- ---------------------------------------------------------------- koleksiyonlar
CREATE TABLE IF NOT EXISTS collections (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    description text NOT NULL DEFAULT '',
    is_default  boolean NOT NULL DEFAULT false,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Ad büyük/küçük harf ayırmadan tekildir; en fazla bir varsayılan koleksiyon olabilir.
CREATE UNIQUE INDEX IF NOT EXISTS collections_name_idx ON collections (lower(name));
CREATE UNIQUE INDEX IF NOT EXISTS collections_default_idx ON collections (is_default) WHERE is_default;

-- Varsayılan koleksiyonun kimliği sabittir: sütun varsayılanı ve kod (app/ingest/collections.py) bunu kullanır.
INSERT INTO collections (id, name, description, is_default)
VALUES ('00000000-0000-0000-0000-000000000001', 'Varsayılan', 'Koleksiyon seçilmeden yüklenen belgeler', true)
ON CONFLICT DO NOTHING;

-- ---------------------------------------------------------------- belgeler
ALTER TABLE documents
    -- Bir belge tek bir koleksiyondadır; mevcut belgeler varsayılan koleksiyona düşer.
    ADD COLUMN IF NOT EXISTS collection_id uuid NOT NULL
        DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES collections(id),
    -- Dosya içeriğinin SHA-256 özeti (kopya tespiti). Eski belgeler için açılışta doldurulur.
    ADD COLUMN IF NOT EXISTS content_hash text,
    -- file | url | text
    ADD COLUMN IF NOT EXISTS source_type text NOT NULL DEFAULT 'file',
    ADD COLUMN IF NOT EXISTS source_url text,
    -- Saklanan dosyanın uzantısı (noktasız, küçük harf): pdf, html, xlsx...
    ADD COLUMN IF NOT EXISTS file_type text,
    ADD COLUMN IF NOT EXISTS tags text[] NOT NULL DEFAULT '{}',
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}',
    -- Belgenin parçalandığı ayarlar: {strategy, size, overlap, contextual, semantic_threshold}.
    -- NULL: dalga 0'da (ayar saklanmadan önce) işlenmiş belge.
    ADD COLUMN IF NOT EXISTS chunking jsonb,
    -- İşleme aşaması: queued | extracting | ocr | chunking | embedding | writing | done | failed
    ADD COLUMN IF NOT EXISTS stage text,
    ADD COLUMN IF NOT EXISTS progress smallint,
    ADD COLUMN IF NOT EXISTS stage_detail text,
    -- İşleyen sürecin son yaşam işareti; eskimişse iş yarıda kalmış sayılır.
    ADD COLUMN IF NOT EXISTS heartbeat_at timestamptz,
    -- Çıkarılmış metnin toplam karakter sayısı.
    ADD COLUMN IF NOT EXISTS char_count integer,
    -- Yeniden indeksleme başarısız olursa eski parçalar kalır, belge 'ready' döner, hata buraya yazılır.
    ADD COLUMN IF NOT EXISTS reindex_error text,
    ADD COLUMN IF NOT EXISTS processed_at timestamptz,
    ADD COLUMN IF NOT EXISTS updated_at timestamptz NOT NULL DEFAULT now();

CREATE INDEX IF NOT EXISTS documents_content_hash_idx ON documents (content_hash);
CREATE INDEX IF NOT EXISTS documents_collection_idx ON documents (collection_id);
CREATE INDEX IF NOT EXISTS documents_tags_idx ON documents USING gin (tags);

-- ---------------------------------------------------------------- parçalar
-- Yeni sütunların hepsi boş bırakılabilir: eski kod ve eski satırlar etkilenmez.
ALTER TABLE chunks
    -- Parçanın başladığı yerdeki başlık yolu, dıştan içe: {"Kurulum", "Gereksinimler"}.
    ADD COLUMN IF NOT EXISTS heading_path text[] NOT NULL DEFAULT '{}',
    -- Belgenin çıkarılmış tam metni (document_pages, sayfalar "\n\n" ile birleşik) içindeki aralık:
    -- content = tam_metin[char_start:char_end]. Dalga 0 parçalarında NULL.
    ADD COLUMN IF NOT EXISTS char_start integer,
    ADD COLUMN IF NOT EXISTS char_end integer,
    ADD COLUMN IF NOT EXISTS metadata jsonb NOT NULL DEFAULT '{}';

-- ---------------------------------------------------------------- çıkarılmış metin
-- Belgenin normalize edilmiş sayfa metinleri. Tam metin = sayfaların idx sırasıyla "\n\n" ile birleşimi.
CREATE TABLE IF NOT EXISTS document_pages (
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx         integer NOT NULL,
    -- Kaynaktaki sayfa / slayt / çalışma sayfası numarası; sayfa kavramı olmayan türlerde NULL.
    page        integer,
    char_start  integer NOT NULL,
    content     text NOT NULL,
    PRIMARY KEY (document_id, idx)
);
