# RagLLM

Tamamen yerelde çalışan bir RAG (Retrieval-Augmented Generation) deneme projesi. Belge yüklersiniz, soru sorarsınız, yerel bir LLM yalnızca bu belgelere dayanarak ve kaynak göstererek cevap verir. Amaç RAG ve vektör veritabanlarını elle kurup ölçerek öğrenmektir. Yayına alınmak üzere tasarlanmamıştır: kimlik doğrulama yoktur ve portlar yalnızca `127.0.0.1` adresine açılır.

- Belgeler: PDF (taranmış sayfalar OCR ile), DOCX, PPTX, XLSX/CSV, HTML, EPUB, e-posta (`.eml`), Markdown/TXT ve görseller (PNG, JPG, TIFF, BMP, WEBP); ayrıca URL'den içe aktarma ve yapıştırılan metin. Türkçe ve İngilizce. Kopya tespiti, koleksiyonlar, etiketler ve dört parçalama stratejisi için bkz. [docs/api/ingestion.md](docs/api/ingestion.md).
- Arama: pgvector (kosinüs, HNSW) ile PostgreSQL tam metin araması, ağırlıklı RRF ile birleştirilir. Mod istek başına seçilir: `hybrid`, `vector`, `keyword`. İsteğe bağlı: cross-encoder reranker, sorgu genişletme (çoklu sorgu, HyDE), ikinci vektör deposu olarak Qdrant. Ölçümler: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).
- İzleme: her sohbet isteğinin aşama süreleri ve bulunan parçaları `traces` tablosuna yazılır (`GET /api/traces`).
- Modeller: embedding `bge-m3` (1024 boyut), cevap `gemma3:4b`; ikisi de Ollama üzerinde.

## Mimari

| Servis | Görev | Adres |
|---|---|---|
| `frontend` | Next.js arayüzü (ayrı repo: [ragllm-next-web](https://github.com/IsmailTan35/ragllm-next-web)) | http://localhost:3000 |
| `backend` | FastAPI: yükleme, işleme, arama, sohbet | http://localhost:8000 (API belgesi: `/docs`) |
| `postgres` | pgvector eklentili PostgreSQL 17 | `127.0.0.1:5432` |
| `ollama` | Embedding ve LLM, GPU üzerinde | `127.0.0.1:11434` |
| `ollama-pull` | Modelleri indirip kapanan tek seferlik iş | |
| `reranker` | İsteğe bağlı: cross-encoder (`bge-reranker-v2-m3`, text-embeddings-inference), GPU üzerinde | `127.0.0.1:8081` |
| `qdrant` | İsteğe bağlı: ikinci vektör deposu; backend PostgreSQL'den kendiliğinden eşitler | `127.0.0.1:6333` (gRPC 6334) |

### Kod yapısı

```
app/
├── main.py            uygulamayı kurar; routers/ içindeki her modülü kendiliğinden yükler
├── config.py          ortam değişkenlerinden ayarlar
├── db.py              bağlantı havuzu ve sorgu yardımcıları
├── migrate.py         migration uygulayıcısı (açılışta çalışır)
├── migrations/        NNNN_ad.sql dosyaları (0001_initial, 0002_traces, ...)
├── routers/           uç noktalar: health, documents, search, conversations, chat, traces
├── rag/
│   ├── retrieval.py   aday listeleri (vektör deposu + tam metin), ağırlıklı RRF, belge filtresi
│   ├── expansion.py   sorgu genişletme aşaması (çoklu sorgu, HyDE)
│   ├── rerank.py      reranker aşaması (ayrı servise HTTP; kapalıysa atlanır)
│   ├── prompts.py     sistem istemi şablonları, sorgu yeniden yazma istemi, bağlam kurma
│   ├── generation.py  cevap üretimi: bağlam bütçesi, kaynak doğrulama, sayısal denetim, takip soruları
│   ├── pipeline.py    RagOptions ve aşamalar: yeniden yazma → genişletme → embedding → arama → reranker → LLM
│   └── tracing.py     izleme (trace) kaydı
├── vectorstores/      vektör deposu arayüzü; pgvector ve Qdrant uygulamaları; PostgreSQL → Qdrant eşitlemesi
├── ingest/
│   ├── parsing.py     metin çıkarma ve OCR (PDF, DOCX, metin, görsel); türe göre yönlendirme
│   ├── formats.py     HTML, PPTX, XLSX, CSV, EPUB, e-posta
│   ├── html_text.py   HTML'den ana metin (gezinme/altbilgi ayıklama)
│   ├── urlfetch.py    URL'den güvenli indirme (iç ağ adresleri engellenir)
│   ├── chunking.py    parçalama stratejileri: recursive, markdown, sentence, semantic
│   ├── collections.py koleksiyonlar; document_ids_for_collection
│   ├── store.py       belge kayıt sorguları (listeleme, süzme, kopya arama)
│   └── service.py     belge işleme (çıkarma → parçalama → embedding → kayıt), kuyruk ve ilerleme
└── llm/
    └── ollama.py      Ollama istemcisi (embedding, sohbet, model yönetimi, eşzamanlı üretim sınırı)
scripts/eval.py        arama ve cevap kalitesi değerlendirmesi (ölçüm mantığı: app/evaluation/)
scripts/bench_retrieval.py  arama yapılandırmalarını karşılaştırır (isabet, MRR, aşama gecikmeleri)
scripts/bench_hnsw.py  HNSW parametreleri: pgvector ve Qdrant'ta recall ve gecikme (sentetik veri)
tests/unit/            birim testleri (pytest; veritabanı ve model gerektirmez)
tests/smoke.ps1        uçtan uca smoke testi (çalışan servislere karşı)
```

### Belge yükleme yolu

1. **Yükleme** (`POST /api/documents`, `app/routers/documents.py`): dosya diske yazılır, işleme arka planda başlar (`app/ingest/service.py`). Belge durumu `processing`, sonra `ready` ya da `failed` olur. Sınır 50 MB. Aynı içerik (SHA-256 özeti) daha önce yüklenmişse yeni belge oluşturulmaz, var olan döner (`on_duplicate=allow` ile yine yüklenir). `POST /api/documents/url` bir sayfayı indirip, `POST /api/documents/text` yapıştırılan metni aynı yola sokar. Aynı anda en fazla `INGEST_CONCURRENCY` (2) belge işlenir; aşama ve yüzde belge kaydında görünür (`stage`, `progress`), başarısız belge `POST /api/documents/{id}/retry` ile yeniden denenir.
2. **Metin çıkarma** (`app/ingest/parsing.py`, `formats.py`): PDF sayfa sayfa okunur; bir sayfada 50 karakterden az metin varsa sayfa 200 DPI ile görüntüye çevrilip Tesseract (`tur+eng`) uygulanır. Görseller doğrudan OCR'a gider. DOCX'te paragraflar ve tablo satırları alınır. PPTX'te her slayt, XLSX'te her çalışma sayfası, EPUB'da her bölüm bir sayfadır; XLSX/CSV satırları `Başlık: değer; Başlık: değer` biçiminde metne çevrilir. HTML'de gezinme, altbilgi ve kenar çubuğu atılıp ana içerik alınır. Başlıklar metne `#` ile yazılır.
3. **Parçalama** (`app/ingest/chunking.py`): varsayılan `recursive` stratejisinde her sayfa en fazla yaklaşık 1200 karakterlik parçalara bölünür; önce paragraf, sonra satır, cümle ve kelime sınırı denenir. Komşu parçalar 200 karaktere kadar örtüşür. Diğer stratejiler: `markdown` (başlıklara göre), `sentence` (cümle sınırlarında; Türkçe kısaltmaları bölmez), `semantic` (ardışık cümlelerin embedding benzerliği düştüğü yerde). Strateji, boyut, örtüşme ve "bağlamsal parça" (embedding'e belge adı ve başlık yolu eklenir) yüklemede seçilir ya da `POST /api/documents/{id}/reindex` ile sonradan değiştirilir; kullanılan ayarlar belgede (`chunking`), başlık yolu ve karakter aralığı her parçada saklanır.
4. **Embedding** (`app/llm/ollama.py`): parçalar 16'lık gruplar halinde `bge-m3` modeline gönderilir.
5. **Saklama** (`app/migrations/0001_initial.sql`): metin, sayfa numarası ve vektör `chunks` tablosuna yazılır. Aynı satırda Türkçe ve İngilizce köklerden oluşan `tsv` sütunu otomatik üretilir.

### Soru yolu

Sohbet uç noktası (`app/routers/chat.py`) sohbeti ve mesajları yönetir; cevabı `app/rag/pipeline.py` içindeki `answer` üretir. Aşamalar ayrı fonksiyonlardır ve her birinin süresi ölçülür:

1. **Sorgu yeniden yazma** (`rewrite_query`): sohbette önceki mesaj varsa LLM, son 6 mesaja bakarak "peki ya o?" gibi bir soruyu tek başına anlaşılır hale getirir. İlk soruda bu adım atlanır.
2. **Embedding** (`embed_query`): arama sorgusu `bge-m3` ile vektöre çevrilir (`keyword` modunda atlanır).
3. **Arama** (`retrieve`, sorgu `app/rag/retrieval.py` içinde): `hybrid` modunda iki ayrı aday listesi alınır (her biri en fazla 30 parça):
   - vektör: soru embedding'ine kosinüs uzaklığı en küçük parçalar,
   - anahtar kelime: sorudaki kelimelerden herhangi birini içeren parçalar, `ts_rank_cd` ile sıralanır.

   Ağırlıklı **RRF** (Reciprocal Rank Fusion) ile birleştirilir: her parçanın puanı, geçtiği listelerdeki `ağırlık / (rrf_k + sıra)` değerlerinin toplamıdır (varsayılan `rrf_k=2`, vektör 1,0, anahtar kelime 0,3). Ham puanların ölçeklerini eşitlemek gerekmez. Bu ağırlıklarla anahtar kelime araması vektörün ilk iki adayı arasında hakemlik yapar ama zayıf bir kelime eşleşmesi vektörün birincisini yerinden edemez (dalga 0'daki `1 / (60 + sıra)`, eşit ağırlık, bunu yapıyordu; bkz. "Denenecekler" 3). En iyi `TOP_K` (6) parça seçilir. `vector` ve `keyword` modlarında yalnızca ilgili liste kullanılır.

   İsteğe bağlı üç ek, hepsi istek başına açılır ve kapalıyken hiçbir maliyeti yoktur: aramadan önce **sorgu genişletme** (`expand_query`: LLM soruyu birkaç biçimde yeniden yazar ya da varsayımsal bir cevap yazar; her sorgu ayrı aranır, listeler aynı RRF ile birleşir), vektör adaylarını pgvector yerine **Qdrant**'tan alma, aramadan sonra **reranker** (`rerank`: ilk 20 adayı cross-encoder ile yeniden sıralar). Reranker ve Qdrant ayrı servislerdir; kapalıysa arama onlarsız tamamlanır ve durum ize yazılır.
4. **LLM** (`generate`, istemler `app/rag/prompts.py` içinde): parçalar numaralandırılıp bağlam olarak verilir. Sistem istemi yalnızca bağlamı kullanmasını, kaynağı `[1]` biçiminde belirtmesini ve sorunun dilinde cevaplamasını ister.
5. **Kaynaklı cevap** (`POST /api/chat`): yanıt satır satır JSON (NDJSON) olarak akar: `meta`, `sources`, `token`..., `done`. `done` olayı isteğin `trace_id` değerini taşır.
6. **Cevap denetimi** (`app/rag/generation.py`): sohbet uç noktalarında 4. adımı bu modül yürütür. Parçaları bağlam penceresine sığdırır, cevap bitince `[n]` işaretlerini ayıklar ve cevaptaki sayı ile kodların parçalarda geçip geçmediğine bakar; sonuç `done` olayında (`used_sources`, `invalid_citations`, `warnings`) ve kayıtlı mesajda döner. Ayrıntı: "Sohbet ve ürün özellikleri".

İstek gövdesindeki isteğe bağlı `options` nesnesi (`RagOptions`) o isteğin ayarlarını değiştirir; verilmeyen alanlar `.env` değerlerine düşer:

| Alan | Varsayılan | Anlamı |
|---|---|---|
| `mode` | `hybrid` | `hybrid`, `vector` ya da `keyword` |
| `top_k` | `TOP_K` (6) | modele verilen parça sayısı |
| `candidates` | 30 | her aramadan alınan aday sayısı |
| `temperature` | 0.2 | cevap üretim sıcaklığı |
| `model` | `LLM_MODEL` | cevap modeli (Ollama'da indirilmiş olmalı) |
| `document_ids` | yok | verilirse arama yalnızca bu belgelerde yapılır |
| `vector_weight`, `keyword_weight`, `rrf_k` | 1.0, 0.3, 2 | hibrit birleştirme ağırlıkları ve RRF sabiti |
| `keyword_ranker` | `ts_rank_cd` | anahtar kelime sıralaması: `ts_rank_cd` ya da `bm25` |
| `rerank`, `rerank_candidates` | `RERANK` (`false`), 20 | cross-encoder ile yeniden sıralama ve ona verilen aday sayısı |
| `query_expansion`, `expansion_queries` | `"none"`, 3 | `none`, `multi_query` ya da `hyde`; çoklu sorguda üretilen sorgu sayısı |
| `vector_store`, `native_hybrid` | `VECTOR_STORE` (`pgvector`), `false` | `pgvector` ya da `qdrant`; Qdrant'ın kendi hibrit araması (yoğun + seyrek vektör) |
| `ef_search` | deponun varsayılanı | HNSW arama genişliği |

Alanların tam açıklaması, arama uç noktaları (`/api/search`, `/api/search/detail`, `/api/search/config`, `/api/vector-stores`) ve cevap örnekleri: [docs/api/retrieval.md](docs/api/retrieval.md).

### İzleme (trace)

Her sohbet isteği `traces` tablosuna bir kayıt bırakır (`app/rag/tracing.py`): soru, aramada kullanılan (yeniden yazılmış) sorgu, çözülmüş seçenekler, model, üretilen cevabın `message_id` değeri, hata metni, bulunan parçalar (kimlik, vektör ve anahtar kelime sırası ile puanı, RRF puanı) ve aşama süreleri:

| Süre | Ölçülen |
|---|---|
| `rewrite_ms` | sorgu yeniden yazma (yalnızca takip sorularında) |
| `expand_ms` | sorgu genişletme (yalnızca `query_expansion` açıkken); üretilen sorgular `extra.expansion` içinde |
| `embed_ms` | soru embedding'i (`keyword` modunda yok) |
| `search_ms` | aday listeleri, birleştirme ve parça metinleri; kullanılan depo `extra.vector_store` içinde |
| `rerank_ms` | reranker çağrısı (yalnızca `rerank` açıkken); sonucu `extra.rerank` içinde, parçalarda `rerank_score` ve `rerank_rank` |
| `first_token_ms` | LLM isteğinin başından ilk token'a kadar |
| `llm_ms` | LLM isteğinin başından cevabın sonuna kadar |
| `total_ms` | tüm hat |

`GET /api/traces?limit=20&offset=0` yeniden eskiye bir sayfa döndürür (`{items, total, limit, offset}`; öğelerde parçalar yerine `hit_count` vardır, `conversation_id` ile süzülebilir). `GET /api/traces/{id}` parçalarıyla birlikte tek kaydı verir. Sohbet silinince izleri de silinir.

Modeli karıştırmadan yalnızca aramayı incelemek için:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType "application/json" -Body '{"query": "XR-2040 pil omru", "top_k": 5, "mode": "hybrid"}'
```

Sonuçtaki `vector_rank` ve `keyword_rank` alanları, her parçanın hangi aramadan geldiğini gösterir; `vector_score` kosinüs benzerliği, `keyword_score` `ts_rank_cd` puanıdır. `mode` (`hybrid`, `vector`, `keyword`) ve `document_ids` isteğe bağlıdır.

### Sohbet ve ürün özellikleri

Uç noktaların ve NDJSON olaylarının tam listesi: [docs/api/chat.md](docs/api/chat.md).

- **Çalışma zamanı ayarları** (`/api/settings`): varsayılan `RagOptions` değerleri, sistem istemi şablonu ve cevap üretimi ayarları veritabanında durur, yeniden başlatmadan değişir. Sıra: `.env` → ayar → sohbetin kalıcı seçenekleri → istekteki `options` / `generation`. `GET /api/settings/schema` alanları türü, sınırları ve açıklamasıyla listeler; `RagOptions`'a eklenen alan kendiliğinden görünür.
- **Modeller** (`/api/models`): indirilmiş modeller (boyut, aile, bağlam penceresi, bellekte mi, yaklaşık VRAM), indirme (ilerleme akışıyla), silme, varsayılan sohbet modeli. Embedding modeli buradan değiştirilemez.
- **Cevap üretimi** (`options` yanında `generation` alanı): istem şablonları (`default`, `concise`, `detailed`, `bullets`, `quotes`, `custom`), kaynak doğrulama, sayısal sadakat denetimi, bağlam bütçesi, eski mesajların özeti, LLM'i çağırmadan "bulunamadı" cevabı (`no_answer_mode: "skip"`), takip soruları. İstemci bağlantıyı keserse o ana kadarki cevap "yarıda kesildi" işaretiyle kaydedilir.
- **Sohbet işlemleri** (`/api/conversations`): yeniden üretme (eski cevap sürüm olarak saklanır), mesaj düzenleme, yeniden adlandırma, sabitleme, arşivleme, metin arama, LLM ile başlık, Markdown/JSON dışa aktarma, sohbet bazında kalıcı seçenekler (belge ya da koleksiyon filtresi), sayfalı liste.
- **Geri bildirim** (`/api/messages/{id}/feedback`, `/api/feedback`): beğeni/beğenmeme, neden etiketi, yorum; beğenilmeyenlerin listesi ve değerlendirme kümesi biçiminde JSONL dışa aktarma.
- **İstatistikler ve izler** (`/api/stats`, `/api/traces`): sayılar, günlük soru sayısı, aşama gecikmelerinin p50/p95'i, model kullanımı, geri bildirim ve "bulunamadı" oranı; izlerde süzme ve bir izi aynı ya da değiştirilmiş seçeneklerle yeniden çalıştırma.
- **Sağlamlık**: Ollama'ya erişilemediğinde ve model bulunamadığında `error` olayı `code` taşır (`ollama_unreachable`, `model_not_found`, `timeout`); eşzamanlı üretim sınırı aşılınca istek sıraya girer ve `queue` olayı alır; uzun üretim `generation_timeout_s` sonunda kesilir.

Sayısal denetimin sınırı: yalnızca "bu sayı ya da kod parçalarda hiç geçiyor mu" sorusuna bakar. Doğru sayının yanlış şeye atfedilmesini (14 ay yerine 4 ay) yakalayamaz.

## Gereksinimler

- Windows 11 ve Docker Desktop (WSL2 arka ucu), Docker Compose v2
- NVIDIA ekran kartı ve güncel sürücü; `ollama` servisi GPU ayırır
- Boş disk alanı: imajlar ve modeller için 15 GB civarı ayırın

Host'ta Python ya da Node gerekmez; her şey konteynerlerde çalışır.

## Çalıştırma

Arayüz ayrı bir repodadır ve bu reponun yanına klonlanmış olmalıdır; `docker-compose.yml` onu `../ragllm-next-web` yolundan derler (farklı bir yerdeyse `.env` içinde `FRONTEND_DIR` ile gösterin):

```
RagLLM/
├── ragllm-api/        (bu repo: backend, docker-compose.yml, eval/)
└── ragllm-next-web/   (arayüz)
```

Komutların hepsi `ragllm-api` klasöründen çalıştırılır.

```powershell
Copy-Item .env.example .env
```

```powershell
docker compose up -d --build
```

`.env` zaten varsa kopyalama adımını atlayın, yoksa ayarlarınızın üzerine yazılır.

İlk açılışta imajlar derlenir ve `ollama-pull` modelleri indirir (`bge-m3` yaklaşık 1,2 GB, `gemma3:4b` yaklaşık 3,3 GB). Bağlantı hızına göre birkaç dakikadan yarım saate kadar sürebilir. Backend modellerin inmesini beklemeden açılır; inmeden yapılan yükleme ve sorular hata verir. İlerlemeyi izleyin:

```powershell
docker compose logs -f ollama-pull
```

Hazır olup olmadığını kontrol edin (`embed_ready` ve `llm_ready` değerleri `True` olmalı):

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

Sonra http://localhost:3000 adresini açın. Durdurmak için `docker compose down` kullanın; veriler ve modeller volume'larda kalır.

## Değerlendirme

`eval/docs/` içinde 10 örnek belge, `eval/questions.jsonl` içinde 60 soru vardır (ilk 30'u dalga 0'ın soruları; kalanı çok parçalı, çok belgeli ve cevabı belgelerde olmayan sorular). Her sorunun referans cevabı ve türü kayıtlıdır. İki şey ölçülür:

- **Arama:** İsabet@1/@3/@K, MRR, nDCG, çok belgeli sorularda recall, parça düzeyinde "cevabı içeren parça geldi mi", aşama süreleri (p50/p95); hepsi soru türüne göre kırılımla.
- **Cevap kalitesi:** referans cevaba göre doğruluk, bağlama sadakat, `[n]` atıflarının doğruluğu, cevapsız sorularda çekimser kalma, cevap dili. Sayılar ve kodlar kurala dayalı kontrol edilir; gerisi için yerel bir LLM hakemi kullanılır (güvenilirliği elle etiketli örneklerle ölçülmüştür).

Belgeleri yükledikten sonra:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

İlk satır olmadan Windows PowerShell 5.1 Türkçe harfleri `?` olarak gönderir. Bu komut yalnızca aramayı ölçer (LLM çağrılmaz). Betik `--mode {hybrid,vector,keyword}` ve `--top-k N` seçeneklerini alır. Cevap kalitesini de ölçmek için `--answers` ekleyin (60 soru için birkaç dakika):

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --answers
```

Herhangi bir `RagOptions` alanı `--option rerank=true` biçiminde verilir; `--grid mode=hybrid,vector --grid top_k=3,6` bir deney matrisi çalıştırıp tek tabloda özetler; `--save` sonuçları veritabanına yazar. Kayıtlı çalıştırmalar, karşılaştırma ve deney matrisi API üzerinden de kullanılır (`/api/evaluation`).

- Soru biçimi, bayraklar, metriklerin tanımı ve sınırlar: [eval/README.md](eval/README.md)
- Uç noktalar: [docs/api/evaluation.md](docs/api/evaluation.md)
- Ölçülmüş taban çizgisi (mod ve `top_k` karşılaştırması, hata türleri, hakemin güvenilirliği): [docs/evaluation-baseline.md](docs/evaluation-baseline.md)

## Model değiştirme

Modeller `.env` dosyasından seçilir.

### Cevap modeli

`LLM_MODEL` değerini değiştirin (ör. 12 GB VRAM boşsa `gemma3:12b`), sonra:

```powershell
docker compose up -d
```

Yeni model indirilir. Veritabanına dokunmak gerekmez.

Yeniden başlatmadan da değiştirilebilir: `POST /api/models/pull` modeli indirir, `PUT /api/models/default` varsayılan yapar (ayar veritabanında durur ve `LLM_MODEL` değerinin önüne geçer); tek bir istek için `options.model` yeterlidir. `GET /api/health` cevabındaki `llm_model` ve `llm_ready` alanları yalnızca `LLM_MODEL` değerine bakar.

### Embedding modeli

Farklı modellerin vektörleri birbiriyle karşılaştırılamaz ve vektör boyutu tablo şemasına yazılır. Bu yüzden `EMBED_MODEL` değişince `EMBED_DIM` yeni modelin boyutu yapılmalı, veritabanı sıfırlanmalı ve belgeler yeniden yüklenmelidir.

Yalnızca veritabanını ve yüklenen dosyaları silmek (indirilen modeller kalır):

```powershell
docker compose down
```

```powershell
docker volume rm ragllm_pgdata ragllm_uploads
```

```powershell
docker compose up -d
```

`docker compose down -v` de çalışır ama modelleri de siler, hepsi yeniden indirilir. Her iki yol da belgeleri ve sohbet geçmişini kalıcı olarak siler.

## Sorun giderme

| Belirti | Olası neden ve çözüm |
|---|---|
| `ollama` başlamıyor, `could not select device driver "nvidia"` | Docker GPU'yu göremiyor. NVIDIA sürücüsünü ve WSL2 arka ucunu kontrol edin. GPU'suz denemek için `docker-compose.yml` içindeki `deploy:` bloğunu kaldırın (çok yavaşlar). |
| Cevaplar çok yavaş | `docker compose exec ollama ollama ps` çıktısında modelin GPU'da mı CPU'da mı çalıştığına bakın. VRAM yetmiyorsa daha küçük model seçin. |
| `model "..." not found` | İndirme bitmemiş ya da başarısız. `docker compose logs ollama-pull`; gerekirse `docker compose up -d ollama-pull`. |
| `port is already allocated` | `.env` içinde ilgili `*_PORT` değerini değiştirin. `BACKEND_PORT` değişirse arayüz için `docker compose up -d --build` gerekir. |
| Belge `failed` durumunda | Hata metni belge kaydında görünür (`GET /api/documents`). Ayrıntı için `docker compose logs backend`. |
| `... boyutlu vektör üretiyor, ancak EMBED_DIM=...` | `EMBED_DIM` yanlış; düzeltip veritabanını sıfırlayın (yukarıya bakın). |
| Sonuçlarda aynı parça iki kez çıkıyor | Aynı dosya `on_duplicate=allow` ile ya da kopya tespitinden önce iki kez yüklenmiş; birini silin. (`content_hash` alanı aynı olan belgeler kopyadır.) |
| OCR sonucu bozuk | Taramanın çözünürlüğü düşük ya da sayfa eğik olabilir. PDF sayfasında 50 karakterden fazla (bozuk) bir metin katmanı varsa OCR hiç çalışmaz. |
| Kod değiştirdim, etkisi yok | Kod imaja kopyalanır: `docker compose up -d --build`. |
| Yeni uç nokta 404 veriyor | Router modülü içe aktarılamamış olabilir. `GET /api/health` cevabındaki `router_errors` alanına ve `docker compose logs backend` çıktısına bakın. |
| Backend açılmıyor, `... uygulanamadı` | Bir migration hata vermiş; yalnızca o dosya geri alınır. Dosyayı düzeltip `docker compose up -d --build backend`. |
| `POSTGRES_PASSWORD` değiştirdim, bağlanamıyor | Parola yalnızca volume ilk oluşturulurken uygulanır; veritabanını sıfırlayın. |

## Denenecekler

Her deneyde **tek bir şeyi** değiştirin, `eval` betiğini çalıştırın, İsabet@K ve MRR'yi not edin. Küme küçük olduğu için varsayılan `TOP_K=6` ile sonuçlar tavana yakın çıkabilir; karşılaştırmaları `--top-k 1` ve `--top-k 3` ile de yapın:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --top-k 3
```

Aşağıdaki beklentiler hipotezdir, ölçülmüş sonuç değildir. Tahmininizi önce yazın, sonra ölçün.

### 1. Parça boyutu ve örtüşme

Tek tek belgelerde denemek için silip yüklemek gerekmez: `POST /api/documents/{id}/reindex` gövdesinde `strategy`, `chunk_size`, `chunk_overlap` verin (toplu: `POST /api/documents/reindex` ve `document_ids`). Sonucu `GET /api/documents/{id}/stats` ve `/chunks` ile inceleyin. Değerlendirme belgelerini yeniden indekslemek taban çizgisini değiştirir; karşılaştırma yapacaksanız önce ölçün.

**Değiştirin:** `.env` içinde `CHUNK_SIZE` (400, 800, 1200, 2400) ve `CHUNK_OVERLAP` (0, 200, 400). Sonra `docker compose up -d` çalıştırın, tüm belgeleri silip yeniden yükleyin (`.env` değerleri yalnızca ayar verilmeyen yüklemelerde kullanılır):

```powershell
(Invoke-RestMethod http://localhost:8000/api/documents) | ForEach-Object { Invoke-RestMethod -Method Delete "http://localhost:8000/api/documents/$($_.id)" }
```

Bu komut veritabanındaki **tüm** belgeleri siler.

**Ölçün:** İsabet@1, MRR, belge başına parça sayısı (`chunk_count`) ve birkaç soruda cevabın doğruluğu.

**Beklenen:** Küçük parçalar daha keskin eşleşir ama bağlamı böler (başlık bir parçada, sayı ötekinde kalır). Büyük parçalarda vektör birçok konunun ortalamasına dönüşür. `eval` belge düzeyinde ölçtüğü için bölünmüş cevapları yakalamaz; cevapları elle de kontrol edin.

### 2. `TOP_K`

**Değiştirin:** 1, 3, 6, 12 (`--top-k N` ile ölçüm; sohbette istek başına `options.top_k`, kalıcı olarak `.env` içinde `TOP_K` ve `docker compose up -d`).

**Ölçün:** İsabet@K, cevap süresi, cevaptaki yanlış veya ilgisiz bilgi.

**Beklenen:** İsabet@K, K arttıkça düşmez. Cevap kalitesi ise bir noktadan sonra ilgisiz parçalar yüzünden düşebilir ve küçük model yavaşlar. Büyük `TOP_K` ve büyük parçalar birlikte `LLM_NUM_CTX=8192` sınırını zorlayabilir.

### 3. Yalnızca vektör, yalnızca anahtar kelime, hibrit

**Değiştirin:** arama modunu. Kod ya da SQL değiştirmek gerekmez; `eval` betiği `--mode` alır:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3
```

Aynı seçim `POST /api/search` gövdesinde `"mode"`, sohbette `"options": {"mode": "..."}` ile yapılır.

**Ölçün:** Üç modda İsabet@1, İsabet@3, MRR ve hangi soruların kaybedildiği.

**Ölçülen sonuç** (`eval/` kümesi: 10 belge, 30 parça, 30 soru; `bge-m3`, `CHUNK_SIZE=1200`, 30 aday, RRF k=60):

| Mod | İsabet@1 | İsabet@3 | İsabet@6 | MRR (K=6) |
|---|---|---|---|---|
| `hybrid`, dalga 0 ayarı (`rrf_k=60`, ağırlık 1:1) | 23/30 (%77) | 26/30 (%87) | 29/30 (%97) | 0,829 |
| `hybrid`, bugünkü varsayılan (`rrf_k=2`, anahtar kelime 0,3) | 28/30 (%93) | 30/30 (%100) | 30/30 (%100) | 0,967 |
| `vector` | 27/30 (%90) | 30/30 (%100) | 30/30 (%100) | 0,950 |
| `keyword` | 19/30 (%63) | 24/30 (%80) | 24/30 (%80) | 0,700 |

Bu kümede yalnızca vektör araması dalga 0'ın eşit ağırlıklı hibritinden **daha iyi** çıktı. Nedenleri soru bazında görülüyor:

- Anahtar kelime araması 6 soruyu hiç bulamıyor; hepsi farklı kelimelerle ya da başka dilde sorulmuş sorular ("Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm?", "My work laptop was stolen...": belge Türkçe). `MK-DIN35`, `MK-SEC-2026-014` gibi kodlarda ise 1. sırada.
- Hibrit, bu sorularda zayıf anahtar kelime eşleşmelerine de tam sıra puanı verdiği için doğru parçayı aşağı itiyor: vektörün 1. sırada bulduğu 4 soru hibritte 3–5. sıraya düşüyor, bir başkası ("How many days per week can office staff work from home?") ilk 6'dan çıkıyor. Olası neden (ayrıca ölçülmedi): PostgreSQL'in Türkçe durak kelime listesi kısa ve 30 parçalık kümede hemen her parça birkaç ortak kelimeyle eşleşiyor.
- Hibritin kazandığı yer kodlar: `MK-SEC-2026-014 hangi sürümde giderildi?` ve "Ekip planının aylık ücreti nedir?" vektörde 2., hibritte 1. sırada.

30 soruda bir soru yaklaşık 3 puandır ve küme küçüktür; "vektör her zaman daha iyidir" sonucu çıkmaz.

**Yapılan deney (dalga 1): ağırlıklı RRF.** `rrf_k` (2–60) ve anahtar kelime ağırlığı (0,1–1,0) tarandı; ayrıca anahtar kelime sıralaması için BM25 denendi. Sorunun kaynağı, `rrf_k=60` ve eşit ağırlıkla iki listede de geçen her parçanın, tek listede birinci olan parçayı geçmesiydi. `rrf_k=2`, anahtar kelime ağırlığı 0,3 ile hibrit 23/30'dan 28/30'a çıktı ve vektörü 1 soru geçti; ayar seçiminde kullanılmayan 22 soruluk ikinci kümede vektörle aynı İsabet@1'i verdi (17/22). BM25 net bir kazanç getirmedi. Vektöre üstünlük gürültü düzeyindedir; kesin olan, hibritin artık vektörden kötü olmadığıdır. Izgaranın tamamı, soru bazında inceleme ve gerekçe: [docs/retrieval-experiments.md](docs/retrieval-experiments.md). Kendi ayarlarınızı denemek için:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.bench_retrieval --preset modes --config "deneme:rrf_k=10,keyword_weight=0.5"
```

### 4. HNSW parametreleri

İndeks varsayılan ayarlarla kurulur (`m=16`, `ef_construction=64`; sorguda `hnsw.ef_search=40`). Veritabanına bağlanın:

```powershell
docker compose exec postgres psql -U ragllm -d ragllm
```

**Değiştirin:**

```sql
DROP INDEX chunks_embedding_idx;
CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 8, ef_construction = 32);
ALTER DATABASE ragllm SET hnsw.ef_search = 100;
```

`ef_search` yeni bağlantılarda geçerli olur: `docker compose restart backend`.

**Ölçün:** İndeksin kullanılıp kullanılmadığı ve süre:

```sql
EXPLAIN ANALYZE SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 30;
```

**Beklenen:** Bu küçük kümede PostgreSQL büyük olasılıkla indeksi hiç kullanmaz (sıralı tarama daha ucuzdur) ve ölçümler değişmez. Bu da bir derstir. Etkiyi görmek için `SET enable_seqscan = off;` ile indeksi zorlayın ya da on binlerce parça yükleyin; sonuçları indekssiz (tam) aramayla karşılaştırıp recall hesaplayın. `ef_search` artınca recall ve süre artar.

**Hazır araçlar (dalga 1):** `ef_search` artık istek başına verilebilir (`options.ef_search`; pgvector ve Qdrant için), indeks parametreleri `GET /api/vector-stores` cevabında görünür. `scripts/bench_hnsw.py` asıl tabloya dokunmadan 10.000 sentetik vektörle `m`, `ef_construction`, `ef_search` değerlerini iki depoda tarar (recall@10, p50/p95 gecikme, indeks kurma süresi):

```powershell
docker compose exec -T backend python -m scripts.bench_hnsw
```

Bu betiğin sonuç tablosu henüz alınmadı (bkz. [docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 6).

### 5. Farklı embedding modeli

**Değiştirin:** `EMBED_MODEL` ve `EMBED_DIM`, ardından veritabanını sıfırlayın (bkz. "Model değiştirme"). Örnekler: `nomic-embed-text` (768), `mxbai-embed-large` (1024). Boyutu model sayfasından doğrulayın.

**Ölçün:** İsabet@1 ve MRR; özellikle Türkçe sorular ve diller arası sorular; yükleme süresi.

**Beklenen:** Bu iki model İngilizce ağırlıklıdır, Türkçe ve diller arası sorularda `bge-m3`'ün gerisinde kalmaları olasıdır. Bazı modeller sorgu ve belge için özel önek ister (`nomic-embed-text`: `search_query:` / `search_document:`); kod bunları eklemez, sonucu yorumlarken hesaba katın. Farkı net görmek için deney 3'teki "yalnızca vektör" modunu kullanın.

### 6. Reranker (yapıldı)

**Ne eklendi:** `reranker` servisi (`BAAI/bge-reranker-v2-m3`, Hugging Face text-embeddings-inference, GPU) ve `app/rag/rerank.py` aşaması: arama ilk 20 adayı getirir, cross-encoder soru–parça çiftlerini puanlar, ilk `TOP_K` kalır. İstek başına `options.rerank`, kalıcı olarak `.env` içinde `RERANK=true`. Servis kapalıysa arama reranker'sız sürer.

**Ölçülen** (52 soru: özgün 30 + sonradan eklenen 22; K=6):

| Yapılandırma | İsabet@1 | MRR | Ek gecikme (p50) |
|---|---|---|---|
| `vector` | 43/52 | 0,913 | - |
| `hybrid` (varsayılan) | 44/52 | 0,920 | - |
| `hybrid` + reranker (10 / 20 / 30 aday) | 46/52 | 0,939 | 50 / 74 / 92 ms |
| `keyword` + reranker | 41/52 | 0,833 | 51 ms |

**Beklenenle karşılaştırma:** İsabet@1 ve MRR iyileşti (+2–3 soru), aday sayısı bu kümede fark etmedi, aday kümesinde olmayan belge geri gelmedi (`keyword` + reranker İsabet@6'da 46/52'de kaldı). VRAM yaklaşık 1,6 GB. Masaüstü uygulamaları 6 GB VRAM kullanırken LLM ile birlikte 12 GB'ı aştığı için varsayılan kapalıdır; boş VRAM varsa açılması önerilir. CPU üzerinde kullanılabilir hızda çalışmadı. Ayrıntı: [docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 4.

**Sorgu genişletme de ölçüldü:** `multi_query` bu kümede zarar verdi (vektörde 43 → 38), `hyde` nötr kaldı (43 → 43; dört soru kazandı, dört soru kaybetti); ikisi de soru başına 0,6–1,2 sn ekliyor. Varsayılan kapalı (bölüm 5).

### 7. pgvector yanında Qdrant (yapıldı, karşılaştırma ölçümü eksik)

**Ne eklendi:** `qdrant` servisi ve `app/vectorstores/` altında ortak bir arayüz (`VectorStore`) ile iki uygulama. Depo `VECTOR_STORE` ayarıyla ya da istek başına `options.vector_store` ile seçilir. PostgreSQL doğruluk kaynağı olarak kalır; belge işleme kodu Qdrant'ı bilmez. `chunks` tablosundaki tetikleyici `NOTIFY` gönderir, backend dinler ve kimlik karşılaştırarak Qdrant'ı eşitler (belge silinince noktaları da silinir; embedding yeniden hesaplanmaz). Elle: `POST /api/vector-stores/qdrant/sync` ve `/rebuild`. Qdrant'ta her parça yoğun vektörün yanında BM25 ağırlıklı seyrek vektör de taşır; `options.native_hybrid=true` ile birleştirmeyi Qdrant'ın kendisi yapar.

**Doğrulanan:** aynı soruda iki depo aynı parçaları aynı benzerlik puanıyla döndürüyor; Qdrant'ın seyrek araması PostgreSQL'deki BM25 sorgusuyla aynı puanı veriyor; Qdrant kapalıyken arama pgvector ile sürüyor.

**Henüz ölçülmeyen:** iki deponun aynı sorularla isabet, MRR ve p50/p95 gecikme karşılaştırması ile HNSW parametrelerinin etkisi. Betikler hazır (`scripts/bench_retrieval.py --preset stores --preset ef`, `scripts/bench_hnsw.py`); komutlar ve beklentiler [docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 6'da.

**Beklenen (ölçülmedi):** Aynı embedding ve aynı mesafe ölçüsüyle bu boyutta sonuçlar aynıdır. Asıl fark işletimdedir: filtreleme, hibrit aramanın nasıl kurulduğu ve iki veri deposunu tutarlı tutma yükü.

## Testler

Host'ta Python gerekmez; ikisi de backend imajının içinde çalışır.

Birim testleri ve lint (veritabanı, Ollama ve GPU gerektirmez; GitHub Actions'ta her push ve pull request'te de çalışır, bkz. `.github/workflows/ci.yml`):

```powershell
powershell -ExecutionPolicy Bypass -File tests\unit.ps1
```

Uçtan uca smoke testi (servisler çalışıyor olmalı; kendi yüklediği belge ve sohbetleri siler, backend'i bir kez yeniden başlatır):

```powershell
powershell -ExecutionPolicy Bypass -File tests\smoke.ps1
```

Sohbet/ürün alanının uçtan uca kontrolleri (gerçek LLM çağrıları yapar, birkaç dakika sürer; açtığı sohbetleri siler, değiştirdiği ayarları geri yükler, backend'i yeniden başlatmaz). `SMOKE_PULL_MODEL` verilirse model indirme ve silme de denenir:

```powershell
docker compose run --rm --no-deps -T -e API_URL=http://backend:8000 -v "${PWD}\tests:/tests" backend python /tests/smoke_chat.py
```

## Yeni özellik ekleme

Yapı, birden çok kişinin birbirinin dosyasına dokunmadan çalışabilmesi için kuruldu. Kural: **yeni dosya aç, ortak dosyaya en fazla bir satır ekle.**

### Yeni uç nokta

`app/routers/` altına yeni bir dosya açın; `app/main.py` dosyasına dokunmayın, klasördeki her modül kendiliğinden yüklenir.

```python
# app/routers/stats.py
from fastapi import APIRouter

from .. import db

router = APIRouter(prefix="/api/stats", tags=["istatistik"])


@router.get("")
async def stats():
    return await db.fetch_one("SELECT count(*) AS documents FROM documents")
```

- Modül `router` adında bir `APIRouter` tanımlamalıdır. İsteğe bağlı `async def startup()` ve `async def shutdown()` fonksiyonları açılışta ve kapanışta çağrılır (veritabanı havuzu açıldıktan ve migration'lar uygulandıktan sonra).
- Adı `_` ile başlayan modüller yüklenmez (yardımcı kod için).
- Modül içe aktarılamazsa API yine açılır; hata loglanır ve `GET /api/health` cevabındaki `router_errors` alanında görünür.
- Var olan uç noktaların alanlarını kaldırmayın ya da anlamını değiştirmeyin; alan eklemek serbesttir.

### Veritabanı değişikliği

`app/migrations/` altına `NNNN_ad.sql` adında yeni bir dosya ekleyin (dört rakam, küçük harf ve alt çizgi). Dosyalar açılışta numara sırasıyla, her biri kendi transaction'ında ve yalnızca bir kez uygulanır; uygulananlar `schema_migrations` tablosunda tutulur.

Numara aralıkları (çakışmayı önlemek için alan başına ayrılmıştır; aynı numarayı iki dosya kullanırsa uygulama açılmaz):

| Aralık | Alan |
|---|---|
| 0001–0009 | iskelet |
| 0010–0019 | arama |
| 0020–0029 | belge işleme |
| 0030–0039 | değerlendirme |
| 0040–0049 | sohbet / ürün |
| 0050+ | genel |

- Uygulanmış bir dosyayı değiştirmeyin; yeni dosya açın. (Değiştirilirse açılışta uyarı loglanır, dosya yeniden çalışmaz.)
- Dosyayı tekrar çalıştırılabilir yazın (`CREATE TABLE IF NOT EXISTS`, `ADD COLUMN IF NOT EXISTS`) ve var olan veriyi silmeyin.
- Sıra, "en son uygulanandan büyük olanlar" değildir: `0020` uygulanmışken sonradan eklenen `0012` de uygulanır. Bu yüzden başka bir alanın migration'ına bağımlı olmayın.
- Vektör boyutu için `__EMBED_DIM__` yer tutucusunu kullanın. `CREATE INDEX CONCURRENTLY` kullanılamaz (transaction içinde çalışmaz).

### RAG hattına aşama (reranker, sorgu genişletme...)

1. `app/rag/` altında yeni bir dosyada `async def stage(ctx: RagContext) -> None` yazın. Aşama `ctx.query`, `ctx.embedding`, `ctx.hits` alanlarını okuyup değiştirir; kendi seçeneği kapalıysa hiçbir şey yapmadan döner.
2. Süreyi `with ctx.trace.span("rerank"):` ile ölçün (ize `rerank_ms` olarak yazılır); ek veriyi `ctx.trace.extra["rerank"]` içine koyun. Parçalara eklediğiniz sayısal alanlar (ör. `rerank_score`) ize kendiliğinden yazılır. Bunlar için migration gerekmez.
3. Fonksiyonu `app/rag/pipeline.py` içindeki `RETRIEVAL_STAGES` listesinde doğru sıraya ekleyin. Liste sohbette, `POST /api/search` içinde ve `eval` betiğinde aynı şekilde çalışır; yeni aşama hemen ölçülebilir.
4. Yeni bir ayar gerekiyorsa `RagOptions` sınıfına, varsayılanı eski davranışı koruyan bir alan ekleyin. Alan `POST /api/chat` gövdesindeki `options` içinde kendiliğinden kabul edilir ve ize yazılır.

Her yeni özelliği `eval` betiğiyle önce/sonra ölçün ve sonucu bu dosyaya ekleyin. Değişiklikten sonra `tests\unit.ps1` ve `tests\smoke.ps1` geçmelidir.
