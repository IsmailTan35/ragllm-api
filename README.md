# RagLLM

Tamamen yerelde çalışan bir RAG (Retrieval-Augmented Generation) deneme projesi. Belge yüklersiniz, soru sorarsınız, yerel bir LLM yalnızca bu belgelere dayanarak ve kaynak göstererek cevap verir. Amaç RAG ve vektör veritabanlarını elle kurup ölçerek öğrenmektir. Yayına alınmak üzere tasarlanmamıştır: kimlik doğrulama yoktur ve portlar yalnızca `127.0.0.1` adresine açılır.

- Belgeler: PDF (taranmış sayfalar OCR ile), DOCX, Markdown/TXT ve görseller (PNG, JPG, TIFF, BMP, WEBP). Türkçe ve İngilizce.
- Arama: pgvector (kosinüs, HNSW) ile PostgreSQL tam metin araması, RRF ile birleştirilir.
- Modeller: embedding `bge-m3` (1024 boyut), cevap `gemma3:4b`; ikisi de Ollama üzerinde.

## Mimari

| Servis | Görev | Adres |
|---|---|---|
| `frontend` | Next.js arayüzü (ayrı repo: [ragllm-next-web](https://github.com/IsmailTan35/ragllm-next-web)) | http://localhost:3000 |
| `backend` | FastAPI: yükleme, işleme, arama, sohbet | http://localhost:8000 (API belgesi: `/docs`) |
| `postgres` | pgvector eklentili PostgreSQL 17 | `127.0.0.1:5432` |
| `ollama` | Embedding ve LLM, GPU üzerinde | `127.0.0.1:11434` |
| `ollama-pull` | Modelleri indirip kapanan tek seferlik iş | |

### Belge yükleme yolu

1. **Yükleme** (`POST /api/documents`): dosya diske yazılır, işleme arka planda başlar. Belge durumu `processing`, sonra `ready` ya da `failed` olur. Sınır 50 MB.
2. **Metin çıkarma** (`parsing.py`): PDF sayfa sayfa okunur; bir sayfada 50 karakterden az metin varsa sayfa 200 DPI ile görüntüye çevrilip Tesseract (`tur+eng`) uygulanır. Görseller doğrudan OCR'a gider. DOCX'te paragraflar ve tablo satırları alınır.
3. **Parçalama** (`chunking.py`): her sayfa en fazla yaklaşık 1200 karakterlik parçalara bölünür; önce paragraf, sonra satır, cümle ve kelime sınırı denenir. Komşu parçalar 200 karaktere kadar örtüşür.
4. **Embedding** (`ollama.py`): parçalar 16'lık gruplar halinde `bge-m3` modeline gönderilir.
5. **Saklama** (`schema.sql`): metin, sayfa numarası ve vektör `chunks` tablosuna yazılır. Aynı satırda Türkçe ve İngilizce köklerden oluşan `tsv` sütunu otomatik üretilir.

### Soru yolu

1. **Sorgu yeniden yazma** (`main.py`): sohbette önceki mesaj varsa LLM, son 6 mesaja bakarak "peki ya o?" gibi bir soruyu tek başına anlaşılır hale getirir. İlk soruda bu adım atlanır.
2. **Hibrit arama** (`retrieval.py`): iki ayrı aday listesi alınır (her biri en fazla 30 parça):
   - vektör: soru embedding'ine kosinüs uzaklığı en küçük parçalar,
   - anahtar kelime: sorudaki kelimelerden herhangi birini içeren parçalar, `ts_rank_cd` ile sıralanır.
3. **RRF** (Reciprocal Rank Fusion): her parçanın puanı, listelerdeki sırasına göre `1 / (60 + sıra)` değerlerinin toplamıdır. İki listede de üstte olan parça öne çıkar; ham puanların ölçeklerini eşitlemek gerekmez. En iyi `TOP_K` (6) parça seçilir.
4. **LLM**: parçalar numaralandırılıp bağlam olarak verilir. Sistem istemi yalnızca bağlamı kullanmasını, kaynağı `[1]` biçiminde belirtmesini ve sorunun dilinde cevaplamasını ister.
5. **Kaynaklı cevap** (`POST /api/chat`): yanıt satır satır JSON (NDJSON) olarak akar: `meta`, `sources`, `token`..., `done`.

Modeli karıştırmadan yalnızca aramayı incelemek için:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType "application/json" -Body '{"query": "XR-2040 pil omru", "top_k": 5}'
```

Sonuçtaki `vector_rank` ve `keyword_rank` alanları, her parçanın hangi aramadan geldiğini gösterir.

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

İlk satır olmadan Windows PowerShell 5.1 Türkçe harfleri `?` olarak gönderir. Ayrıntılar ve çıktının anlamı için [eval/README.md](eval/README.md).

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
| `POSTGRES_PASSWORD` değiştirdim, bağlanamıyor | Parola yalnızca volume ilk oluşturulurken uygulanır; veritabanını sıfırlayın. |

## Denenecekler

Her deneyde **tek bir şeyi** değiştirin, `eval` betiğini çalıştırın, İsabet@K ve MRR'yi not edin. Küme küçük olduğu için varsayılan `TOP_K=6` ile sonuçlar tavana yakın çıkabilir; karşılaştırmaları `TOP_K=1` ve `TOP_K=3` ile de yapın:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T -e TOP_K=3 backend python -m scripts.eval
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

**Değiştirin:** 1, 3, 6, 12 (`-e TOP_K=...` ile ölçüm; sohbet için `.env` ve `docker compose up -d`).

**Ölçün:** İsabet@K, cevap süresi, cevaptaki yanlış veya ilgisiz bilgi.

**Beklenen:** İsabet@K, K arttıkça düşmez. Cevap kalitesi ise bir noktadan sonra ilgisiz parçalar yüzünden düşebilir ve küçük model yavaşlar. Büyük `TOP_K` ve büyük parçalar birlikte `LLM_NUM_CTX=8192` sınırını zorlayabilir.

### 3. Yalnızca vektör, yalnızca anahtar kelime, hibrit

Bunun için hazır bir ayar yoktur; `app/retrieval.py` içindeki `HYBRID_SQL` sorgusunda iki satırı değiştirin:

| Mod | `FROM (SELECT id FROM vec UNION SELECT id FROM kw) hits` yerine | `ORDER BY score DESC, c.id` yerine |
|---|---|---|
| Yalnızca vektör | `FROM vec hits` | `ORDER BY vec.rank` |
| Yalnızca anahtar kelime | `FROM kw hits` | `ORDER BY kw.rank` |

Her değişiklikten sonra `docker compose up -d --build backend`. Deney bitince eski haline getirin.

**Ölçün:** Üç modda İsabet@1, İsabet@3, MRR ve hangi soruların kaybedildiği.

**Beklenen:** Anahtar kelime araması `MK-DIN35`, `E-41` gibi kodlarda güçlü, Türkçe soru–İngilizce belge eşleşmelerinde zayıftır. Vektör araması farklı kelimelerle sorulanlarda ve diller arasında güçlüdür, benzer kodları karıştırabilir. Hibrit genelde ikisinin de zayıf yanını azaltır ama her soruda en iyisi olmak zorunda değildir. Aynı dosyadaki `RRF_K` ve `CANDIDATES` sabitlerini de oynatabilirsiniz.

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

**Değiştirin:** `retrieval.search` içinde önce geniş bir aday kümesi alın (ör. 30), sonra soru–parça çiftlerini puanlayan bir cross-encoder (ör. `bge-reranker-v2-m3`) ile yeniden sıralayıp ilk `TOP_K` kadarını döndürün. Bunun için yeni bir Python bağımlılığı ya da ayrı bir servis gerekir. Daha kolay ama daha yavaş bir başlangıç: adayları LLM'e puanlatmak.

**Ölçün:** İsabet@1, MRR ve soru başına süre.

**Beklenen:** En çok İsabet@1 ve MRR iyileşir; aday kümesinde hiç olmayan belge geri gelmez. Gecikme ve bellek kullanımı artar.

### 7. pgvector yerine Qdrant (deney, projede yok)

**Değiştirin:** `docker-compose.yml` dosyasına bir `qdrant` servisi ekleyin; `ingest.py` vektörleri oraya da yazsın, `retrieval.py` vektör adaylarını oradan alsın. Anahtar kelime araması ve RRF başlangıçta PostgreSQL'de kalabilir. Silme işleminde Qdrant kayıtlarını da silmeyi unutmayın.

**Ölçün:** İsabet@K, MRR, arama süresi, bellek kullanımı ve kod karmaşıklığı.

**Beklenen:** Aynı embedding ve aynı mesafe ölçüsüyle bu boyutta sonuçlar neredeyse aynıdır. Asıl fark işletimdedir: filtreleme, hibrit aramanın nasıl kurulduğu ve iki veri deposunu tutarlı tutma yükü.
