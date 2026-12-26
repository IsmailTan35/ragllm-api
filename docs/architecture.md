# Mimari

Bu belge RagLLM'in bileşenlerini, veri modelini, hattın aşamalarını ve tasarım kararlarını anlatır. Her bölüm ilgili kaynak dosyayı gösterir. Ölçüm sonuçları burada tekrarlanmaz: [evaluation-baseline.md](evaluation-baseline.md) ve [retrieval-experiments.md](retrieval-experiments.md).

İçindekiler: [Bileşenler](#bileşenler) · [Belge yükleme](#belge-yükleme-sırası) · [Soru-cevap](#soru-cevap-sırası) · [Veri modeli](#veri-modeli) · [Hattın aşamaları](#hattın-aşamaları) · [Tasarım kararları](#tasarım-kararları-ve-ödünleşimler) · [Bilinen sınırlar](#bilinen-sınırlar)

## Bileşenler

```mermaid
flowchart LR
    browser["Tarayıcı<br/>(Next.js arayüzü)"]
    subgraph compose["docker compose (portlar yalnızca 127.0.0.1)"]
        frontend["frontend<br/>Next.js, :3000"]
        backend["backend<br/>FastAPI, :8000"]
        postgres[("postgres<br/>PostgreSQL 17 + pgvector")]
        ollama["ollama<br/>bge-m3, gemma3:4b (GPU)"]
        reranker["reranker (isteğe bağlı)<br/>TEI, bge-reranker-v2-m3 (GPU)"]
        qdrant[("qdrant (isteğe bağlı)<br/>ikinci vektör deposu")]
        uploads[/"uploads volume<br/>özgün dosyalar"/]
    end
    browser -- "sayfa ve JS" --> frontend
    browser -- "REST + NDJSON" --> backend
    backend -- "SQL, LISTEN/NOTIFY" --> postgres
    backend -- "embedding, sohbet" --> ollama
    backend -. "POST /rerank" .-> reranker
    backend -. "arama, eşitleme" .-> qdrant
    backend --> uploads
```

- **frontend** yalnızca sayfaları sunar. Tarayıcı API'yi doğrudan `http://localhost:8000` üzerinden çağırır; arada vekil ya da sunucu tarafı veri katmanı yoktur. Backend CORS'u `http://localhost:${FRONTEND_PORT}` için açar (`docker-compose.yml`).
- **backend** tek süreçtir (`uvicorn app.main:app`). Belge işleme, Qdrant eşitlemesi ve değerlendirme çalıştırmaları ayrı bir işçi sürecinde değil, bu sürecin içinde asyncio görevleri olarak çalışır.
- **postgres** doğruluk kaynağıdır: belgeler, parçalar, vektörler, tam metin indeksi, sohbetler, izler, ayarlar ve değerlendirme sonuçları buradadır.
- **ollama** iki modeli sunar: embedding (`bge-m3`, 1024 boyut) ve cevap (`gemma3:4b`). `ollama-pull` servisi modelleri bir kez indirip kapanır.
- **reranker** ve **qdrant** isteğe bağlıdır. Compose'da `backend` bunlara `depends_on` ile bağlı değildir; kapalıyken arama onlarsız tamamlanır.

### Açılış sırası

`app/main.py` içindeki `lifespan`:

1. Bağlantı havuzu açılır (`app/db.py`).
2. Migration'lar uygulanır (`app/migrate.py`). Hata olursa açılış durur.
3. `app/routers/` altındaki her modülün `startup()` fonksiyonu çağrılır:
   - `documents`: yükleme klasörünü açar, yaşam işareti eskimiş belgeleri hataya çeker, yarıda kalan işleri tarayan görevi başlatır.
   - `search`: Qdrant eşitleme görevini başlatır.
   - `evaluation`: değerlendirme kuyruğunu başlatır.

Router modülleri klasörden kendiliğinden yüklenir. İçe aktarılamayan modül API'yi düşürmez; hata `GET /api/health` cevabındaki `router_errors` alanında görünür.

## Belge yükleme sırası

```mermaid
sequenceDiagram
    autonumber
    participant C as İstemci
    participant R as routers/documents.py
    participant S as ingest/service.py
    participant O as Ollama (bge-m3)
    participant P as PostgreSQL
    participant Q as Qdrant (isteğe bağlı)

    C->>R: POST /api/documents (dosya, parçalama ayarları)
    R->>R: Dosyayı diske yaz, SHA-256 hesapla, boyutu denetle
    R->>P: Aynı özetle processing/ready belge var mı?
    alt kopya ve on_duplicate=return
        R-->>C: 202, var olan belge (duplicate: true)
    else yeni belge
        R->>P: INSERT documents (status=processing, stage=queued)
        R->>S: schedule() → asyncio görevi
        R-->>C: 202, belge kaydı
    end
    Note over S: Aynı anda en fazla INGEST_CONCURRENCY (2) belge
    S->>S: Metin çıkarma ve OCR (ayrı thread)
    S->>S: Normalize et, parçala
    loop 16'lık gruplar
        S->>O: POST /api/embed
        O-->>S: vektörler
    end
    S->>P: Tek transaction: eski parçaları sil, document_pages + chunks yaz, status=ready
    P-->>S: NOTIFY chunks_changed (tetikleyici)
    S->>Q: reconcile(): eksik noktaları yaz, fazlaları sil
    C->>R: GET /api/documents/{id} (stage, progress yoklanır)
```

Notlar:

- Üç giriş vardır ve hepsi aynı kayda (`_register`) iner: dosya (`POST /api/documents`), URL (`POST /api/documents/url`), yapıştırılan metin (`POST /api/documents/text`). URL ve metin önce diske dosya olarak yazılır. Böylece yeniden indeksleme her kaynak türünde aynı dosyadan çalışır.
- İlerleme bellekte tutulur ve değiştikçe `documents` satırına yazılır (`stage`, `progress`, `stage_detail`); değişmese de 10 saniyede bir `heartbeat_at` tazelenir. Yaşam işareti 90 saniyeden eskiyse belge yarıda kalmış sayılır.
- Yazma tek transaction'dır. Yeniden indekslemede eski parçalar yenileri hazır olana kadar yerinde kalır; arama boş ya da karışık parça görmez. Yeniden indeksleme başarısız olursa eski parçalar durur, belge `ready` kalır ve hata `reindex_error` alanına yazılır.
- Embedding boyutu `EMBED_DIM` ile uyuşmazsa `app/llm/ollama.py` açık bir hata verir.

## Soru-cevap sırası

```mermaid
sequenceDiagram
    autonumber
    participant C as İstemci
    participant R as routers/chat.py
    participant J as _chat_service.py (ChatJob)
    participant G as rag/generation.py
    participant L as rag/pipeline.py
    participant O as Ollama
    participant P as PostgreSQL

    C->>R: POST /api/chat {message, conversation_id?, options?, generation?}
    R->>P: Ayar katmanlarını çöz, sohbeti aç ya da yükle, son mesajları oku
    R->>P: INSERT messages (role=user)
    R->>J: stream(job) → üretim ayrı görevde, olaylar kuyrukta
    J-->>C: meta {conversation_id, user_message_id}
    J->>G: GenerationRun.events()
    G->>L: run_retrieval(ctx)
    opt sohbette önceki mesaj varsa
        L->>O: Sorguyu yeniden yaz (LLM)
    end
    opt query_expansion ≠ none
        L->>O: Ek sorgular ya da varsayımsal cevap (LLM)
    end
    L->>O: Sorgu embedding'i (keyword modunda atlanır)
    par aday listeleri
        L->>P: Vektör adayları (pgvector ya da Qdrant)
    and
        L->>P: Anahtar kelime adayları (tsvector)
    end
    L->>L: Ağırlıklı RRF ile birleştir
    L->>P: Seçilen parçaların metni ve belge adı
    opt rerank açık ve servis ayakta
        L->>L: Cross-encoder ile yeniden sırala
    end
    G->>G: Bağlam bütçesi: geçmişi ve parçaları pencereye sığdır
    G-->>C: sources {sources[], query}
    opt eşzamanlı üretim sınırı dolu
        G-->>C: queue {position}
    end
    G->>O: POST /api/chat (stream)
    loop her token
        O-->>G: token
        G-->>C: token {text}
    end
    G->>G: finalize(): [n] atıflarını ayıkla, sayı ve kodları denetle
    J->>P: INSERT messages (assistant) + INSERT traces
    J-->>C: done {trace_id, message_id, used_sources, invalid_citations, warnings, ...}
    J->>P: Gerekirse eski mesajların özetini güncelle (akıştan sonra)
```

Notlar:

- Yanıt NDJSON'dır (`application/x-ndjson`): her satır bir olay. Zorunlu sıra `meta`, `sources`, `token`..., `done`. İsteğe bağlı olaylar: `queue`, `followups`, `title`, `error`. Tam liste: [api/chat.md](api/chat.md).
- Aynı `ChatJob` dört yerde çalışır: yeni soru, yeniden üretme, mesaj düzenleme ve iz yeniden çalıştırma (`POST /api/traces/{id}/replay`). Yeniden çalıştırmada sohbete mesaj eklenmez, yalnızca yeni iz kaydedilir.
- Üretim, HTTP isteğinden ayrı bir asyncio görevindedir. İstemci bağlantıyı keserse görev iptal edilir, o ana kadarki metin `interrupted: "client_disconnected"` işaretiyle kaydedilir ve iz yine yazılır.
- `POST /api/search` aynı arama aşamalarını LLM olmadan çalıştırır (`pipeline.search`). Değerlendirme betikleri de bu giriş noktasını kullanır.

## Veri modeli

Şema `app/migrations/*.sql` dosyalarındadır. Dosyalar açılışta numara sırasıyla, her biri kendi transaction'ında ve bir kez uygulanır; uygulananlar `schema_migrations` tablosunda tutulur.

```mermaid
erDiagram
    collections ||--o{ documents : "collection_id"
    documents ||--o{ chunks : "document_id (CASCADE)"
    documents ||--o{ document_pages : "document_id (CASCADE)"
    chunks ||--o| vector_sync_dirty : "chunk_id (FK yok)"
    conversations ||--o{ messages : "conversation_id (CASCADE)"
    conversations ||--o{ traces : "conversation_id (CASCADE)"
    messages ||--o{ message_versions : "message_id (CASCADE)"
    messages ||--o| feedback : "message_id (CASCADE, tekil)"
    messages ||--o| traces : "message_id (SET NULL)"
    traces ||--o{ feedback : "trace_id (SET NULL)"
    eval_datasets ||--o{ eval_questions : "dataset_id (CASCADE)"
    eval_datasets ||--o{ eval_runs : "dataset_id (SET NULL)"
    eval_datasets ||--o{ eval_experiments : "dataset_id (SET NULL)"
    eval_experiments ||--o{ eval_runs : "experiment_id (CASCADE)"
    eval_runs ||--o{ eval_results : "run_id (CASCADE)"

    documents {
        uuid id PK
        text filename
        text stored_path
        text status "processing | ready | failed"
        text stage "queued ... done | failed"
        text content_hash "SHA-256"
        uuid collection_id FK
        text source_type "file | url | text"
        text_array tags
        jsonb chunking "strateji, boyut, örtüşme"
    }
    chunks {
        bigserial id PK
        uuid document_id FK
        int idx
        int page
        text content
        vector embedding "EMBED_DIM boyut, HNSW kosinüs"
        tsvector tsv "üretilen sütun, GIN"
        text_array heading_path
        int char_start
        int char_end
    }
    document_pages {
        uuid document_id PK
        int idx PK
        int page
        int char_start
        text content
    }
    messages {
        bigserial id PK
        uuid conversation_id FK
        text role "user | assistant"
        text content
        jsonb sources
        jsonb meta "trace_id, uyarılar, atıflar"
    }
    traces {
        uuid id PK
        uuid conversation_id FK
        bigint message_id FK
        text question
        text rewritten_query
        jsonb options "çözülmüş RagOptions"
        jsonb timings "aşama süreleri (ms)"
        jsonb hits "parça kimlikleri ve puanlar"
        jsonb extra "aşamaların ek verisi"
    }
```

Tablolar alanlarına göre:

| Tablo | Migration | İçerik |
|---|---|---|
| `documents` | 0001, 0020 | Belge kaydı, işleme durumu ve aşaması, içerik özeti, koleksiyon, etiketler, kullanılan parçalama ayarları |
| `chunks` | 0001, 0020 | Parça metni, vektör, tam metin sütunu, başlık yolu, belgenin tam metnindeki karakter aralığı |
| `document_pages` | 0020 | Çıkarılmış ve normalize edilmiş sayfa metinleri (parça gezgini ve yeniden indeksleme için) |
| `collections` | 0020 | Belge grupları; bir belge tek koleksiyondadır. Varsayılan koleksiyonun kimliği sabittir |
| `vector_sync_dirty` | 0010 | Yerinde güncellenen parçaların kimlikleri (Qdrant eşitlemesi için) |
| `conversations` | 0001, 0041 | Başlık, sabitleme, arşiv, kalıcı seçenekler, eski mesajların özeti |
| `messages` | 0001, 0041 | Kullanıcı ve asistan mesajları; asistan mesajında kaynak listesi ve denetim sonuçları |
| `message_versions` | 0041 | Yeniden üretilen cevapların eski sürümleri |
| `feedback` | 0042 | Mesaj başına tek geri bildirim: beğeni/beğenmeme, neden, yorum |
| `traces` | 0002 | Her sohbet isteğinin izi |
| `app_settings` | 0040 | Çalışma zamanı ayarları: `rag`, `generation`, `server` bölümleri, her biri tek satır |
| `eval_datasets`, `eval_questions` | 0030 | İçe aktarılan soru kümeleri |
| `eval_runs`, `eval_results` | 0030 | Çalıştırmalar, toplu metrikler ve soru bazında sonuçlar |
| `eval_experiments` | 0030 | Deney matrisleri; her yapılandırma bir `eval_runs` satırıdır |

Ayrıntılar:

- `chunks.embedding` sütununun boyutu migration'daki `__EMBED_DIM__` yer tutucusundan gelir. Boyut şemaya yazıldığı için embedding modeli değişince veritabanı sıfırlanmalıdır.
- `chunks.tsv` üretilen bir sütundur: `to_tsvector('turkish', content) || to_tsvector('english', content)`. Bir parça iki dilin kökleriyle birlikte indekslenir, dil tespiti yapılmaz.
- `traces.timings`, `traces.extra` ve `messages.meta` JSONB'dir. Hatta yeni bir aşama eklemek migration gerektirmez; yeni anahtar yazılır.
- `traces.hits` parça metnini saklamaz, yalnızca kimlik, sıra ve puanları tutar. Belge silinirse izdeki parça metni artık okunamaz.
- `eval_results.question_data` sorunun çalıştırma anındaki tam halini saklar. Veri kümesi silinse de çalıştırma okunabilir kalır.

## Hattın aşamaları

Arama aşamaları `app/rag/pipeline.py` içindeki `RETRIEVAL_STAGES` listesidir. Her aşama `async def stage(ctx: RagContext) -> None` imzalıdır, `ctx` üzerindeki alanları okur ve yazar, kendi seçeneği kapalıysa hiçbir şey yapmaz. Süreler `ctx.trace.span("ad")` ile ölçülür.

| Sıra | Aşama | Dosya | Ne yapar | Neden var |
|---|---|---|---|---|
| 1 | `rewrite_query` | `pipeline.py` | Sohbette önceki mesaj varsa LLM son soruyu tek başına anlaşılır bir arama sorgusuna çevirir | "Peki ya o?" gibi bir takip sorusu tek başına aranamaz |
| 2 | `expand_query` | `expansion.py` | `multi_query`: soruyu birkaç biçimde yeniden yazar. `hyde`: varsayımsal bir cevap yazar | Kullanıcının kelimeleri belgedekilerle örtüşmediğinde aday kümesini genişletir. Varsayılan kapalı |
| 3 | `embed_query` | `pipeline.py` | Vektör aramasına girecek tüm sorguları tek çağrıda embedding'e çevirir. `keyword` modunda atlanır | Embedding süresi aramadan ayrı ölçülür |
| 4 | `retrieve` | `retrieval.py` | Her sorgu için vektör ve anahtar kelime aday listelerini eşzamanlı alır, ağırlıklı RRF ile birleştirir, parça metinlerini okur | Asıl arama |
| 5 | `rerank` | `rerank.py` | İlk `rerank_candidates` parçayı cross-encoder ile puanlar, ilk `top_k` kalır | Embedding soru ve parçayı ayrı ayrı kodlar; cross-encoder ikisini birlikte okur. Varsayılan kapalı |

LLM'e giden kısım `app/rag/generation.py` içindeki `GenerationRun`'dır:

| Adım | Ne yapar | Neden var |
|---|---|---|
| Bağlam bütçesi | Geçmişi pencerenin en fazla %30'una indirir (en eski mesajdan başlayarak atar), parçaları sırayla sığdırır. Sığmayan ilk parçadan itibaren hepsi atılır | `num_ctx` aşılırsa Ollama istemi sessizce kırpar. Aradan parça seçilmez; kaynak numaraları kaymaz |
| "Bulunamadı" kısa yolu | `no_answer_mode: "skip"` ise parça yokken ya da en iyi vektör benzerliği eşiğin altındayken LLM çağrılmaz | LLM çağrısını ve uydurma riskini atlar. Varsayılan `llm` (kapalı) |
| Üretim sırası | Aynı anda en fazla `max_concurrent_generations` (2) üretim çalışır; fazlası sıraya girer | Tek GPU'da eşzamanlı üretimler birbirini yavaşlatır |
| Akış ve zaman aşımı | Token'lar geldikçe iletilir; `generation_timeout_s` (180) aşılırsa kesilir ve yarım cevap kaydedilir | Takılan üretim bağlantıyı açık tutmaz |
| Atıf doğrulama | Cevaptaki `[1]`, `[1, 2]`, `[1-3]` işaretlerini ayıklar; var olmayan numaraları `invalid_citations` olarak bildirir | Model var olmayan kaynak numarası yazabilir |
| Sayısal denetim | Cevaptaki sayı ve kodları getirilen parçalarda ve soruda arar; geçmeyenler uyarı olur | Küçük model sayıları yanlış aktarabilir |
| Takip soruları | İsteğe bağlı ek LLM çağrısı | Varsayılan kapalı |

İstem `app/rag/prompts.py` içinde kurulur: sistem istemi, varsa eski mesajların özeti, geçmiş, sonra tek bir kullanıcı mesajında numaralı bağlam ve soru. Dil ve sayı hatırlatmaları sorunun hemen ardına eklenir. Koddaki yoruma göre bunun nedeni, küçük modelin sistem istemindeki kuralı uzun bağlamdan sonra uygulamaması ve Türkçe bağlam verildiğinde İngilizce soruya Türkçe cevap vermesidir.

### Seçenek katmanları

Bir istekte geçerli değer şu sırayla belirlenir; sonraki öncekini ezer (`app/routers/_settings_store.py`):

1. Modelin varsayılanı (`RagOptions`, `GenerationOptions`)
2. `.env` (`TOP_K`, `LLM_MODEL`, `LLM_NUM_CTX`)
3. Çalışma zamanı ayarı (`app_settings` tablosu, `PUT /api/settings`)
4. Sohbetin kalıcı seçenekleri (`conversations.options`)
5. İstekteki `options` ve `generation` (yalnızca açıkça verilen alanlar)

Çözülmüş seçenekler ize yazılır. İz yeniden çalıştırmada taban bugünkü ayarlar değil, izin kayıtlı seçenekleridir.

## Tasarım kararları ve ödünleşimler

### PostgreSQL doğruluk kaynağı, Qdrant ikinci depo

`app/vectorstores/base.py` içindeki `VectorStore` arayüzü tek bir soruyu cevaplar: "bu vektöre en yakın parça kimlikleri hangileri?" Parça metni ve belge bilgisi her zaman PostgreSQL'den okunur. Qdrant'a metin yazılmaz; her nokta `chunks.id` kimliğini, yoğun vektörü, BM25 ağırlıklı seyrek vektörü ve belge filtresi için `document_id` değerini taşır.

Eşitleme (`app/vectorstores/sync.py`, migration `0010_vector_sync.sql`):

1. `chunks` üzerindeki tetikleyici her INSERT, UPDATE, DELETE ve TRUNCATE komutunda `chunks_changed` kanalına `NOTIFY` gönderir. Tetikleyici satır başına değil komut başınadır: 1000 parçalık bir yükleme tek bildirim üretir.
2. İçeriği, vektörü ya da belgesi yerinde değişen satırların kimliği `vector_sync_dirty` tablosuna yazılır. Eklenen ve silinen parçalar kimlik karşılaştırmasıyla bulunduğu için oraya yazılmaz.
3. Backend kanalı dinler. Bildirim gelince 0,3 saniye bekler (art arda gelenleri toplamak için), sonra `reconcile()` çalışır: PostgreSQL'de olup Qdrant'ta olmayanlar ve kirli işaretliler yazılır, Qdrant'ta olup PostgreSQL'de olmayanlar silinir.
4. Bildirim kaçarsa (backend kapalıyken yapılan değişiklik) açılışta ve 60 saniyede bir yeniden karşılaştırılır. Qdrant'a ulaşılamıyorsa 15 saniyede bir denenir.
5. Aynı veritabanına bağlı birden çok backend aynı anda eşitlemesin diye PostgreSQL advisory lock kullanılır.

Neden böyle:

- Belge işleme kodu Qdrant'ı bilmez. İkinci depo eklemek ya da kaldırmak yükleme yolunu değiştirmez.
- Embedding yeniden hesaplanmaz; PostgreSQL'deki vektör kopyalanır. Qdrant silinip `POST /api/vector-stores/qdrant/rebuild` ile baştan kurulabilir.
- Qdrant hata verirse arama pgvector ile tamamlanır ve durum ize yazılır (`extra.vector_store.used`, `error`).

Bedeli:

- Eşitleme sonradan tutarlıdır. Yüklemenin bittiği an ile Qdrant'ın güncellendiği an arasında Qdrant'tan yapılan arama yeni parçaları görmez.
- `reconcile()` her çalıştığında iki taraftaki tüm kimlikleri okur. Bu ölçekte (onlarca, yüzlerce parça) sorun değildir; milyonlarca parçada değişiklik günlüğüne dayalı bir yöntem gerekir.
- Qdrant'ta kalmış ama PostgreSQL'den silinmiş bir parça arama sonucuna girebilir. Bu yüzden arama `top_k + 10` aday için metin okur ve PostgreSQL'de olmayanları atar.
- İki depoyu tutarlı tutmanın işletim yükü vardır. Bu boyutta Qdrant'ın bir hız ya da isabet kazancı ölçülmedi (karşılaştırma betikleri hazır, sonuç yok: [retrieval-experiments.md](retrieval-experiments.md), bölüm 6).

Qdrant'ın kendi hibrit araması (`native_hybrid`) da vardır: yoğun ve seyrek ön aramalar sunucuda RRF ile birleştirilir. Seyrek vektörün terimleri PostgreSQL'in `tsv` sütunundaki köklerdir (`app/vectorstores/sparse.py`); iki depo aynı kelime dağarcığını kullanır.

### Ağırlıklı RRF

Hibrit modda iki sıralı liste birleştirilir (`retrieval.fuse`):

```
puan(parça) = Σ ağırlık / (rrf_k + listedeki sıra)
```

Varsayılanlar: `rrf_k=2`, `vector_weight=1.0`, `keyword_weight=0.3`. RRF ham puanlara değil sıralara bakar; kosinüs benzerliği ile `ts_rank_cd` puanının ölçeklerini eşitlemek gerekmez.

Bu değerlerin anlamı:

- Vektörde 1. olan parça `1/3 = 0,333` alır.
- Vektörde 2., anahtar kelimede 1. olan parça `1/4 + 0,3/3 = 0,350` alır ve öne geçer.
- Vektörde 3., anahtar kelimede 1. olan parça `1/5 + 0,3/3 = 0,300` alır ve geçemez.

Yani anahtar kelime araması yalnızca vektörün ilk iki adayı arasında hakemlik yapar. İlk sürümde değerler `rrf_k=60` ve eşit ağırlıktı. O ayarla iki listede de geçen her parça, tek listede birinci olan parçayı geçiyordu ve zayıf kelime eşleşmeleri vektörün doğru bulduğu parçayı aşağı itiyordu. Izgara araması ve soru bazında inceleme: [retrieval-experiments.md](retrieval-experiments.md), bölüm 1 ve 2.

Birleştirme SQL'de değil Python'dadır. Nedeni birden çok sorgunun (sorgu genişletme) ve ikinci deponun aynı fonksiyondan geçebilmesidir. Bedeli hibrit aramanın tek sorgu yerine üç sorgu olmasıdır: vektör adayları, anahtar kelime adayları (ilk ikisi eşzamanlı) ve parça metinleri.

Anahtar kelime tarafı:

- Sorgu kelimeleri VEYA ile bağlanır. Doğal dildeki bir soruda tüm kelimelerin aynı parçada geçmesi beklenmez.
- Türkçe ya da İngilizce sözlükten herhangi birinde durak kelime olan kelime atılır. Aksi halde "ve", "bir" İngilizce sözlükte, "the", "and" Türkçe sözlükte sıradan kelime sayılır ve hemen her parçayla eşleşir.
- Sıralama varsayılan olarak `ts_rank_cd`'dir. `keyword_ranker: "bm25"` aynı kökler üzerinde SQL içinde BM25 hesaplar (k1=1,2, b=0,75; ortalama parça uzunluğu sabit 150 kök).

### Kısa kod sorgusunda anahtar kelime artışı (`code_boost`)

Sorgu en fazla üç kelimeyse ve içinde kod benzeri bir sözcük varsa (`RMA-4471`, `ERR-7Q42`, `XR2040`, `v2.3.1`), hibrit modda anahtar kelime listesinin ağırlığı `max(keyword_weight, 1,5 × vector_weight)` olur (`retrieval.is_code_query`, `CODE_KEYWORD_WEIGHT`).

Gerekçe: birebir kod aramasında tam eşleşme anlamsal benzerlikten güvenilirdir. Varsayılan ağırlıklarla anahtar kelimenin birincisi, vektörde 3. sıradan aşağıdaysa öne geçemez. Artışla anahtar kelimede 1. olan parça tek başına `1,5/3 = 0,5` alır ve vektörde 1. olup anahtar kelime listesinde geçmeyen parçayı (`0,333`) geçer.

Sınırları:

- Yalnızca kısa sorgularda çalışır. "XR-2040'ın pilleri kaç ay dayanır?" gibi içinde kod geçen doğal dil sorusu normal ağırlıklarla aranır.
- `native_hybrid` açıkken uygulanmaz.
- Uygulandığında ize `extra.vector_store.code_boost: true` yazılır. `options.code_boost: false` ile kapatılır.
- Davranış birim testiyle sınanır (`tests/unit/test_retrieval_code_query.py`). Değerlendirme kümesindeki etkisi ayrıca ölçülmedi: 60 sorunun yalnızca biri üç kelimedir.
- Desen, ilk bölümü yalnızca harf olup ikinci bölümü harfle başlayan kodları tanımaz (`MK-DIN35`, `MK-XR2040-G`). `XR-2040` ve `GW-500` tanınır.

### Reranker isteğe bağlı

Reranker ayrı bir servistir (Hugging Face text-embeddings-inference, `BAAI/bge-reranker-v2-m3`) ve backend ona HTTP ile ulaşır. Model backend sürecine yüklenmez; backend imajı GPU kitaplığı taşımaz.

- Açıkken arama `max(top_k, rerank_candidates)` parça getirir, reranker puanlar, ilk `top_k` kalır.
- Servise ulaşılamazsa arama kendi sırasıyla devam eder ve ize `extra.rerank = {"applied": false, "error": "..."}` yazılır. Bağlantı hatasından sonra 10 saniye yeniden denenmez; her istek bağlantı zaman aşımını beklemez.
- Varsayılan kapalıdır (`RERANK=false`). Ölçümlerde en iyi arama sonucunu verdi, ama yaklaşık 1,6 GB VRAM ister ve masaüstü uygulamalarının VRAM kullandığı en kötü durumda LLM ile birlikte 12 GB'ı aşıyor. Sayılar ve gerekçe: [retrieval-experiments.md](retrieval-experiments.md), bölüm 4.
- Reranker aday kümesinde olmayan parçayı geri getiremez.

### Parçalama stratejileri

Dört strateji vardır (`app/ingest/chunking.py`). Strateji, boyut ve örtüşme yüklemede seçilir ve belgede saklanır (`documents.chunking`).

| Strateji | Nasıl böler | Ne zaman |
|---|---|---|
| `recursive` (varsayılan) | Sabit boyut (1200 karakter). Sırayla paragraf, satır, cümle, kelime sınırı denenir. Komşu parçalar 200 karaktere kadar örtüşür | Yapısı bilinmeyen metin |
| `markdown` | Başlıklara göre. Boyutu aşan bölüm kendi içinde `recursive` ile bölünür. Gövdesi olmayan başlık sonraki bölümle birleşir | Başlıkları olan belgeler (Markdown, DOCX, HTML) |
| `sentence` | Cümle sınırlarında; cümleler boyut sınırına kadar birleştirilir. Türkçe kısaltmalar ve sıra sayıları ("3. madde") cümle sonu sayılmaz | Cümlenin ortasından bölünmesi istenmeyen metin |
| `semantic` | Ardışık iki cümlelik grupların embedding benzerliğinin düştüğü yerde. Eşik verilmezse belgenin kendi benzerliklerinin alt %30'u bölme noktasıdır | Konu geçişleri başlıkla işaretlenmemiş metin. Yüklemede ek embedding çağrısı gerektirir |

Ortak kurallar:

- Hiçbir strateji sayfa sınırını aşmaz. Her parçanın sayfa numarası tektir; kaynak gösterimi bu numarayı kullanır. Bedeli, sayfa sonunda bölünen bir cümlenin iki parçaya düşmesidir.
- Her parça, sayfa metninin kesintisiz bir alt dizisidir. `char_start` ve `char_end` belgenin tam metnindeki aralığı verir; arayüz parçayı metin içinde vurgulayabilir.
- Başlık yolu (`heading_path`) her parçada saklanır. DOCX ayrıştırıcısı ve `app/ingest/formats.py` içindeki ayrıştırıcılar (HTML, PPTX, XLSX, CSV, EPUB, e-posta) başlıkları metne `#` ile yazar; yol buradan çıkarılır.
- "Bağlamsal parça" (`contextual`) açıksa embedding'e parçanın önüne belge adı ve başlık yolu eklenerek gönderilir. Saklanan metin değişmez.
- `POST /api/documents/{id}/reindex` belgeyi saklı dosyasından yeni ayarlarla işler; dosyayı yeniden yüklemek gerekmez.

Stratejilerin arama ve cevap kalitesine etkisi ölçülmedi. Taban çizgisi yalnızca `recursive`, 1200/200 ile alındı.

### Kopya tespiti

Yüklenen dosyanın baytlarının SHA-256 özeti `documents.content_hash` sütununa yazılır. Aynı özetle `processing` ya da `ready` durumunda bir belge varsa yeni belge oluşturulmaz; var olan `duplicate: true` ile döner ve yüklenen dosya silinir. `on_duplicate=allow` bunu atlar.

- Başarısız belgeler kopya sayılmaz; aynı dosya yeniden yüklenebilir.
- Karşılaştırma bayt düzeyindedir. Aynı metnin başka biçimdeki hali (PDF ve DOCX) ya da tek karakteri değişmiş hali kopya sayılmaz.
- Veritabanında tekillik kısıtı yoktur (`content_hash` üzerinde yalnızca indeks vardır). Denetim uygulama katmanındadır; aynı dosyanın eşzamanlı iki yüklemesi ikisini de kaydedebilir.
- Tespit neden önemli: aynı belge iki kez yüklenirse arama sonuçlarında aynı parça iki kez çıkar ve modele giden `top_k` parçanın yarısı tekrar olur.

### URL'den içe aktarmada SSRF koruması

Sunucu kullanıcının verdiği adrese istek attığı için iç ağa erişim engellenir (`app/ingest/urlfetch.py`):

- Yalnızca `http` ve `https`. Adreste kullanıcı adı ya da parola kabul edilmez. `localhost`, `.local`, `.internal` adları doğrudan reddedilir.
- Ana makine adı çözülür. Çözülen adreslerden herhangi biri herkese açık değilse (loopback, özel ağ, link-local, `169.254.169.254`, CGNAT) istek reddedilir. IPv6 içine gömülü IPv4 adresleri (eşlenmiş, 6to4, NAT64, Teredo) açılıp ayrıca denetlenir.
- Bağlantı denetlenen IP adresine kurulur; ad yeniden çözülmez. Denetimle bağlantı arasında DNS kaydını değiştirmek (DNS rebinding) denetimi atlatamaz. `Host` başlığı ve TLS SNI alan adıyla gönderilir.
- Yönlendirmeler elle izlenir (en fazla 5) ve her adım aynı denetimden geçer.
- Toplam süre (20 sn) ve açılmış gövde boyutu (10 MB) sınırlıdır. İçerik türü HTML, düz metin, Markdown ya da PDF olmalıdır. Ortamdaki proxy ayarları kullanılmaz.

Proje yerelde çalışsa da bu denetim vardır: backend konteyneri compose ağındaki `postgres`, `ollama` ve `qdrant` servislerine erişebilir.

### Atıf ve sayı denetimi

İkisi de cevap bittikten sonra çalışır, cevabı değiştirmez, yalnızca uyarı üretir (`generation.finalize`). Sonuç `done` olayında, kayıtlı mesajın `meta` alanında ve izde durur.

- **Atıf:** `[n]` numaraları ayıklanır. Kaynak listesinde olmayan numara `invalid_citations` olur. Kayıtlı kaynak listesinde her kaynağa `used` alanı eklenir.
- **Sayı ve kod:** cevaptaki her sayı ve harf-rakam karışık sözcük, getirilen parçalarda ve soruda aranır. Yazım farkları yok sayılır (`1.200` = `1200`, `0,3` = `0.3`); bağlamda yazıyla geçen küçük sayılar da kabul edilir.

Sınırları:

- Atıf denetimi yalnızca numaranın geçerli olup olmadığına bakar. Atıf yapılan parçanın o bilgiyi gerçekten içerip içermediğini denetlemez. Değerlendirme bunu ayrıca ölçer; taban çizgisinde atıf cevapların %58'inde doğru parçayı gösteriyor.
- Sayı denetimi "bu değer bağlamda hiç geçiyor mu" sorusuna bakar. Doğru sayının yanlış şeye atfedilmesini yakalayamaz. Taban çizgisinde değerlendirmenin eşdeğer kuralı ("cevaptaki tüm sayılar bağlamda var") 60 cevabın 60'ında geçti; aynı çalıştırmada bağlam cevabı içerdiği halde 49 sorunun 10'unda cevap yanlıştı.

Denetimler kurala dayalıdır; ek LLM çağrısı yapmaz ve gecikme eklemez.

### İzleme

Her sohbet isteği `traces` tablosuna bir satır yazar (`app/rag/tracing.py`): soru, yeniden yazılmış sorgu, çözülmüş seçenekler, model, aşama süreleri, bulunan parçaların kimlik ve puanları, aşamaların ek verisi, hata metni.

- Hata olsa da iz yazılır. Üretim yarıda kesilirse de yazılır.
- Süreler ve ek veri JSONB'dir. Yeni aşama `with ctx.trace.span("ad")` ile ölçülür ve migration gerektirmez. Parçalara eklenen sayısal alanlar (`rerank_score` gibi) ize kendiliğinden geçer.
- Bir seçeneğin gerçekten uygulanıp uygulanmadığı izden okunur: reranker atlandı mı, hangi depo kullanıldı, hangi sorgular üretildi, kaç parça bağlama sığmadı.
- İz yeniden çalıştırılabilir (`POST /api/traces/{id}/replay`): aynı soru, kayıtlı ya da değiştirilmiş seçeneklerle. Tek bir sorunun iki yapılandırmadaki sonucu böyle karşılaştırılır.
- `GET /api/stats` aşama gecikmelerinin p50/p95 değerlerini izlerden hesaplar; yeniden çalıştırmalar bu istatistiklere katılmaz.

Dağıtık izleme aracı (OpenTelemetry gibi) kullanılmadı. Tek süreçli bir uygulamada izleri aynı veritabanında tutmak, onları sohbet mesajına, geri bildirime ve değerlendirme sonucuna SQL ile bağlamayı sağlar.

### Diğer kararlar

- **Router'lar kendiliğinden yüklenir, migration'lar numara aralığına bölünür.** Yeni uç nokta için `app/routers/` altına dosya eklemek yeter. Aralıklar: 0001–0009 iskelet, 0010–0019 arama, 0020–0029 belge işleme, 0030–0039 değerlendirme, 0040–0049 sohbet. "Sonradan eklenen küçük numara da uygulanır" kuralı, paralel çalışan alanların birbirini beklemesini önler.
- **Değerlendirme hattın kendi giriş noktalarını çağırır.** `app/evaluation/runner.py` aramayı `pipeline.search` ile çalıştırır. `RagOptions`'a eklenen her alan `--option` ve `--grid` ile ölçülebilir; ayrı bir deney kodu yoktur.
- **Çalışma zamanı ayarlarının şeması pydantic modellerinden üretilir.** `GET /api/settings/schema` alanları türü ve sınırlarıyla listeler; arayüz formu buradan kurar. `RagOptions`'a eklenen alan arayüz değişikliği olmadan görünür.

## Bilinen sınırlar

Kapsam:

- Kimlik doğrulama, yetkilendirme ve çok kullanıcılılık yoktur. Portlar yalnızca `127.0.0.1` adresine açılır.
- Backend tek süreçtir. Belge işleme, eşitleme ve değerlendirme süreç içi asyncio görevleridir; kalıcı bir iş kuyruğu yoktur. Süreç yeniden başlarsa yarıda kalan belge `failed` olur (eski parçaları duruyorsa `ready` kalır) ve elle yeniden denenir (`POST /api/documents/{id}/retry`).
- Üretim sırası (`max_concurrent_generations`) süreç başınadır.

Arama:

- Vektör boyutu şemaya yazılıdır. Embedding modeli değişince veritabanı sıfırlanır ve belgeler yeniden yüklenir.
- Tam metin araması yalnızca Türkçe ve İngilizce kökleri kullanır.
- `POST /api/search` çalışma zamanı ayarlarını (`/api/settings`) uygulamaz; `RagOptions` varsayılanlarını ve `.env` değerlerini kullanır. Sohbetle aynı sonucu görmek için seçenekler istekte verilmelidir.
- Değerlendirme kümesinde (30 parça) HNSW indeksinin etkisi görülemez. Koddaki ve [retrieval-experiments.md](retrieval-experiments.md) içindeki beklenti, bu boyutta iki deponun da fiilen tam tarama yaptığıdır; bu ölçülmedi.

Cevap üretimi:

- Bağlam bütçesi token sayısını karakter sayısından tahmin eder (3 karakter = 1 token). Gerçek tokenizer kullanılmaz.
- Dil tespiti kabadır: Türkçe harf yoksa ve yaygın İngilizce kelimeler geçiyorsa soru İngilizce sayılır.
- "Bulunamadı" tespiti kalıp eşleştirmedir.
- Atıf ve sayı denetimlerinin sınırları yukarıda yazılıdır.

Ölçüm:

- Değerlendirme cevapları `pipeline.answer` ile üretir, sohbet ise `GenerationRun` ile. İkisi aynı sistem istemini ve aynı arama aşamalarını kullanır, ama `pipeline.answer` bağlam bütçesini, sayı hatırlatmasını (`fidelity_reminder`) ve üretim sırasını uygulamaz. Taban çizgisindeki cevap kalitesi sayıları bu yüzden sohbet yolunu birebir ölçmez.
- Küme küçüktür: 10 belge, 30 parça, 60 soru. Her satır tek çalıştırmadır; 1–2 soruluk farklar gürültüdür.
- LLM hakeminin güvenilirliği ölçülmedi (`eval/judge-calibration.jsonl` yok).
- İki belgedeki arama sayıları doğrudan karşılaştırılamaz. `scripts/bench_retrieval.py` yalnızca `expected_file` alanına bakar; `scripts/eval.py` `expected_file` ile `expected_files` alanlarının birleşimine bakar. Çok belgeli sorularda ikincisi daha fazla isabet sayar. İki ölçüm ayrı zamanlarda alındı; aradaki farkın tamamı ayrıştırılmadı.
- Ölçülmeyenler: reranker, sorgu genişletme, `top_k` ve parçalama stratejisinin cevap doğruluğuna etkisi; pgvector ile Qdrant'ın isabet ve gecikme karşılaştırması; HNSW parametreleri; daha büyük bir cevap modeli.

Yapılandırma:

- `INGEST_CONCURRENCY`, `MAX_UPLOAD_MB`, `URL_FETCH_TIMEOUT`, `URL_MAX_MB`, `OCR_LANGUAGES`, `QDRANT_HNSW_M`, `QDRANT_HNSW_EF_CONSTRUCT` ve `GPU_VRAM_GB` kodda okunur ama `docker-compose.yml` bunları `backend` servisine aktarmaz. Değiştirmek için servisin `environment` bölümüne eklenmelidir.
- Qdrant koleksiyonu kurulurken vektör boyutu `EMBED_DIM` değerinden alınır; var olan koleksiyonun boyutu denetlenmez. Embedding modeli değişirse koleksiyon `POST /api/vector-stores/qdrant/rebuild` ile yeniden kurulmalıdır.
