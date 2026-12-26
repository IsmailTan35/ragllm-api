# RagLLM

Tamamen yerelde çalışan bir RAG (Retrieval-Augmented Generation) deneme projesi. Belge yüklersiniz, soru sorarsınız, yerel bir LLM yalnızca bu belgelere dayanarak ve kaynak göstererek cevap verir. Amaç RAG ve vektör veritabanlarını elle kurup ölçerek öğrenmektir. Yayına alınmak üzere tasarlanmamıştır: kimlik doğrulama yoktur ve portlar yalnızca `127.0.0.1` adresine açılır.

- Belgeler: PDF (taranmış sayfalar OCR ile), DOCX, Markdown/TXT ve görseller (PNG, JPG, TIFF, BMP, WEBP). Türkçe ve İngilizce.
- Arama: pgvector (kosinüs, HNSW) ile PostgreSQL tam metin araması, RRF ile birleştirilir. Mod istek başına seçilir: `hybrid`, `vector`, `keyword`.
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
│   ├── retrieval.py   arama sorgusu (hibrit / vektör / anahtar kelime, belge filtresi)
│   ├── prompts.py     sistem istemi, sorgu yeniden yazma istemi, bağlam kurma
│   ├── pipeline.py    RagOptions ve aşamalar: yeniden yazma → embedding → arama → LLM
│   └── tracing.py     izleme (trace) kaydı
├── ingest/
│   ├── parsing.py     metin çıkarma ve OCR
│   ├── chunking.py    parçalama
│   └── service.py     belge işleme (çıkarma → parçalama → embedding → kayıt)
└── llm/
    └── ollama.py      Ollama istemcisi (embedding, sohbet, model durumu)
scripts/eval.py        arama değerlendirmesi
tests/unit/            birim testleri (pytest; veritabanı ve model gerektirmez)
tests/smoke.ps1        uçtan uca smoke testi (çalışan servislere karşı)
```

### Belge yükleme yolu

1. **Yükleme** (`POST /api/documents`, `app/routers/documents.py`): dosya diske yazılır, işleme arka planda başlar (`app/ingest/service.py`). Belge durumu `processing`, sonra `ready` ya da `failed` olur. Sınır 50 MB.
2. **Metin çıkarma** (`app/ingest/parsing.py`): PDF sayfa sayfa okunur; bir sayfada 50 karakterden az metin varsa sayfa 200 DPI ile görüntüye çevrilip Tesseract (`tur+eng`) uygulanır. Görseller doğrudan OCR'a gider. DOCX'te paragraflar ve tablo satırları alınır.
3. **Parçalama** (`app/ingest/chunking.py`): her sayfa en fazla yaklaşık 1200 karakterlik parçalara bölünür; önce paragraf, sonra satır, cümle ve kelime sınırı denenir. Komşu parçalar 200 karaktere kadar örtüşür.
4. **Embedding** (`app/llm/ollama.py`): parçalar 16'lık gruplar halinde `bge-m3` modeline gönderilir.
5. **Saklama** (`app/migrations/0001_initial.sql`): metin, sayfa numarası ve vektör `chunks` tablosuna yazılır. Aynı satırda Türkçe ve İngilizce köklerden oluşan `tsv` sütunu otomatik üretilir.

### Soru yolu

Sohbet uç noktası (`app/routers/chat.py`) sohbeti ve mesajları yönetir; cevabı `app/rag/pipeline.py` içindeki `answer` üretir. Aşamalar ayrı fonksiyonlardır ve her birinin süresi ölçülür:

1. **Sorgu yeniden yazma** (`rewrite_query`): sohbette önceki mesaj varsa LLM, son 6 mesaja bakarak "peki ya o?" gibi bir soruyu tek başına anlaşılır hale getirir. İlk soruda bu adım atlanır.
2. **Embedding** (`embed_query`): arama sorgusu `bge-m3` ile vektöre çevrilir (`keyword` modunda atlanır).
3. **Arama** (`retrieve`, sorgu `app/rag/retrieval.py` içinde): `hybrid` modunda iki ayrı aday listesi alınır (her biri en fazla 30 parça):
   - vektör: soru embedding'ine kosinüs uzaklığı en küçük parçalar,
   - anahtar kelime: sorudaki kelimelerden herhangi birini içeren parçalar, `ts_rank_cd` ile sıralanır.

   **RRF** (Reciprocal Rank Fusion) ile birleştirilir: her parçanın puanı, listelerdeki sırasına göre `1 / (60 + sıra)` değerlerinin toplamıdır. İki listede de üstte olan parça öne çıkar; ham puanların ölçeklerini eşitlemek gerekmez. En iyi `TOP_K` (6) parça seçilir. `vector` ve `keyword` modlarında yalnızca ilgili liste kullanılır.
4. **LLM** (`generate`, istemler `app/rag/prompts.py` içinde): parçalar numaralandırılıp bağlam olarak verilir. Sistem istemi yalnızca bağlamı kullanmasını, kaynağı `[1]` biçiminde belirtmesini ve sorunun dilinde cevaplamasını ister.
5. **Kaynaklı cevap** (`POST /api/chat`): yanıt satır satır JSON (NDJSON) olarak akar: `meta`, `sources`, `token`..., `done`. `done` olayı isteğin `trace_id` değerini taşır.

İstek gövdesindeki isteğe bağlı `options` nesnesi (`RagOptions`) o isteğin ayarlarını değiştirir; verilmeyen alanlar `.env` değerlerine düşer:

| Alan | Varsayılan | Anlamı |
|---|---|---|
| `mode` | `hybrid` | `hybrid`, `vector` ya da `keyword` |
| `top_k` | `TOP_K` (6) | modele verilen parça sayısı |
| `candidates` | 30 | her aramadan alınan aday sayısı |
| `temperature` | 0.2 | cevap üretim sıcaklığı |
| `model` | `LLM_MODEL` | cevap modeli (Ollama'da indirilmiş olmalı) |
| `document_ids` | yok | verilirse arama yalnızca bu belgelerde yapılır |
| `rerank`, `query_expansion` | `false`, `"none"` | yer tutucu; henüz davranışı yok |

### İzleme (trace)

Her sohbet isteği `traces` tablosuna bir kayıt bırakır (`app/rag/tracing.py`): soru, aramada kullanılan (yeniden yazılmış) sorgu, çözülmüş seçenekler, model, üretilen cevabın `message_id` değeri, hata metni, bulunan parçalar (kimlik, vektör ve anahtar kelime sırası ile puanı, RRF puanı) ve aşama süreleri:

| Süre | Ölçülen |
|---|---|
| `rewrite_ms` | sorgu yeniden yazma (yalnızca takip sorularında) |
| `embed_ms` | soru embedding'i (`keyword` modunda yok) |
| `search_ms` | veritabanı araması |
| `first_token_ms` | LLM isteğinin başından ilk token'a kadar |
| `llm_ms` | LLM isteğinin başından cevabın sonuna kadar |
| `total_ms` | tüm hat |

`GET /api/traces?limit=20&offset=0` yeniden eskiye bir sayfa döndürür (`{items, total, limit, offset}`; öğelerde parçalar yerine `hit_count` vardır, `conversation_id` ile süzülebilir). `GET /api/traces/{id}` parçalarıyla birlikte tek kaydı verir. Sohbet silinince izleri de silinir.

Modeli karıştırmadan yalnızca aramayı incelemek için:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType "application/json" -Body '{"query": "XR-2040 pil omru", "top_k": 5, "mode": "hybrid"}'
```

Sonuçtaki `vector_rank` ve `keyword_rank` alanları, her parçanın hangi aramadan geldiğini gösterir; `vector_score` kosinüs benzerliği, `keyword_score` `ts_rank_cd` puanıdır. `mode` (`hybrid`, `vector`, `keyword`) ve `document_ids` isteğe bağlıdır.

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

`eval/docs/` içinde 10 örnek belge, `eval/questions.jsonl` içinde 30 soru vardır. Belgeleri yükledikten sonra:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

İlk satır olmadan Windows PowerShell 5.1 Türkçe harfleri `?` olarak gönderir. Betik `--mode {hybrid,vector,keyword}` ve `--top-k N` seçeneklerini alır. Ayrıntılar ve çıktının anlamı için [eval/README.md](eval/README.md).

## Model değiştirme

Modeller `.env` dosyasından seçilir.

### Cevap modeli

`LLM_MODEL` değerini değiştirin (ör. 12 GB VRAM boşsa `gemma3:12b`), sonra:

```powershell
docker compose up -d
```

Yeni model indirilir. Veritabanına dokunmak gerekmez.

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
| Sonuçlarda aynı parça iki kez çıkıyor | Aynı dosya iki kez yüklenmiş; kopya kontrolü yoktur, birini silin. |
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

**Değiştirin:** `.env` içinde `CHUNK_SIZE` (400, 800, 1200, 2400) ve `CHUNK_OVERLAP` (0, 200, 400). Sonra `docker compose up -d` çalıştırın, tüm belgeleri silip yeniden yükleyin (parçalar yalnızca yükleme sırasında üretilir):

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
| `hybrid` (varsayılan) | 23/30 (%77) | 26/30 (%87) | 29/30 (%97) | 0,829 |
| `vector` | 27/30 (%90) | 30/30 (%100) | 30/30 (%100) | 0,950 |
| `keyword` | 19/30 (%63) | 24/30 (%80) | 24/30 (%80) | 0,700 |

Bu kümede yalnızca vektör araması hibritten **daha iyi** çıktı. Nedenleri soru bazında görülüyor:

- Anahtar kelime araması 6 soruyu hiç bulamıyor; hepsi farklı kelimelerle ya da başka dilde sorulmuş sorular ("Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm?", "My work laptop was stolen...": belge Türkçe). `MK-DIN35`, `MK-SEC-2026-014` gibi kodlarda ise 1. sırada.
- Hibrit, bu sorularda zayıf anahtar kelime eşleşmelerine de tam sıra puanı verdiği için doğru parçayı aşağı itiyor: vektörün 1. sırada bulduğu 4 soru hibritte 3–5. sıraya düşüyor, bir başkası ("How many days per week can office staff work from home?") ilk 6'dan çıkıyor. Olası neden (ayrıca ölçülmedi): PostgreSQL'in Türkçe durak kelime listesi kısa ve 30 parçalık kümede hemen her parça birkaç ortak kelimeyle eşleşiyor.
- Hibritin kazandığı yer kodlar: `MK-SEC-2026-014 hangi sürümde giderildi?` ve "Ekip planının aylık ücreti nedir?" vektörde 2., hibritte 1. sırada.

30 soruda bir soru yaklaşık 3 puandır ve küme küçüktür; "vektör her zaman daha iyidir" sonucu çıkmaz. Sıradaki deneyler bu tabloyu taban alabilir: anahtar kelime listesine ağırlık vermek (ağırlıklı RRF), anahtar kelime adaylarına puan eşiği koymak, `RRF_K` ve `candidates` değerlerini oynatmak (`app/rag/retrieval.py`), ya da reranker eklemek (deney 6).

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

### 5. Farklı embedding modeli

**Değiştirin:** `EMBED_MODEL` ve `EMBED_DIM`, ardından veritabanını sıfırlayın (bkz. "Model değiştirme"). Örnekler: `nomic-embed-text` (768), `mxbai-embed-large` (1024). Boyutu model sayfasından doğrulayın.

**Ölçün:** İsabet@1 ve MRR; özellikle Türkçe sorular ve diller arası sorular; yükleme süresi.

**Beklenen:** Bu iki model İngilizce ağırlıklıdır, Türkçe ve diller arası sorularda `bge-m3`'ün gerisinde kalmaları olasıdır. Bazı modeller sorgu ve belge için özel önek ister (`nomic-embed-text`: `search_query:` / `search_document:`); kod bunları eklemez, sonucu yorumlarken hesaba katın. Farkı net görmek için deney 3'teki "yalnızca vektör" modunu kullanın.

### 6. Reranker eklemek (deney, projede yok)

**Değiştirin:** `app/rag/pipeline.py` içindeki `RETRIEVAL_STAGES` listesine `retrieve` aşamasından sonra çalışan bir aşama ekleyin (bkz. "Yeni özellik ekleme"): arama geniş bir aday kümesi getirsin (ör. 30), aşama soru–parça çiftlerini puanlayan bir cross-encoder (ör. `bge-reranker-v2-m3`) ile yeniden sıralayıp ilk `TOP_K` kadarını bıraksın. `RagOptions.rerank` alanı bunun için ayrılmıştır. Bunun için yeni bir Python bağımlılığı ya da ayrı bir servis gerekir. Daha kolay ama daha yavaş bir başlangıç: adayları LLM'e puanlatmak.

**Ölçün:** İsabet@1, MRR ve soru başına süre.

**Beklenen:** En çok İsabet@1 ve MRR iyileşir; aday kümesinde hiç olmayan belge geri gelmez. Gecikme ve bellek kullanımı artar.

### 7. pgvector yerine Qdrant (deney, projede yok)

**Değiştirin:** `docker-compose.yml` dosyasına bir `qdrant` servisi ekleyin; `app/ingest/service.py` vektörleri oraya da yazsın, `app/rag/retrieval.py` vektör adaylarını oradan alsın. Anahtar kelime araması ve RRF başlangıçta PostgreSQL'de kalabilir. Silme işleminde Qdrant kayıtlarını da silmeyi unutmayın.

**Ölçün:** İsabet@K, MRR, arama süresi, bellek kullanımı ve kod karmaşıklığı.

**Beklenen:** Aynı embedding ve aynı mesafe ölçüsüyle bu boyutta sonuçlar neredeyse aynıdır. Asıl fark işletimdedir: filtreleme, hibrit aramanın nasıl kurulduğu ve iki veri deposunu tutarlı tutma yükü.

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
