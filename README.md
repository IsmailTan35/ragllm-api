# RagLLM

Tamamen yerelde çalışan bir RAG (Retrieval-Augmented Generation) deneme projesi. Belge yüklersiniz, soru sorarsınız; yerel bir LLM yalnızca bu belgelere dayanarak ve kaynak göstererek cevap verir.

Amaç RAG ve vektör veritabanlarını elle kurup ölçerek öğrenmektir. Bu yüzden her arama özelliği istek başına açılıp kapanır, her istek iz bırakır ve varsayılanlar bir değerlendirme kümesinde ölçülerek seçilmiştir. Proje yayına alınmak üzere tasarlanmadı: kimlik doğrulama yoktur ve portlar yalnızca `127.0.0.1` adresine açılır.

Bu repo backend'i, `docker-compose.yml` dosyasını ve değerlendirme kümesini içerir. Arayüz ayrı repodadır: [ragllm-next-web](https://github.com/IsmailTan35/ragllm-next-web).

İçindekiler: [Hızlı başlangıç](#hızlı-başlangıç) · [Mimari](#mimari) · [Özellikler](#özellikler) · [Ölçüm sonuçları](#ölçüm-sonuçları) · [Testler](#testler) · [Model değiştirme](#model-değiştirme) · [Sorun giderme](#sorun-giderme) · [Denenecekler](#denenecekler) · [Yeni özellik ekleme](#yeni-özellik-ekleme) · [Belgeler](docs/README.md)

## Hızlı başlangıç

### Gereksinimler

- Windows 11 ve Docker Desktop (WSL2 arka ucu), Docker Compose v2
- NVIDIA ekran kartı ve güncel sürücü; `ollama` ve `reranker` servisleri GPU ayırır
- Boş disk alanı: imajlar ve modeller için 15 GB civarı ayırın

Host'ta Python ya da Node gerekmez; her şey konteynerlerde çalışır.

### Çalıştırma

Arayüz reposu bu reponun yanına klonlanmış olmalıdır; `docker-compose.yml` onu `../ragllm-next-web` yolundan derler (farklı bir yerdeyse `.env` içinde `FRONTEND_DIR` ile gösterin):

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

Bu komut `reranker` ve `qdrant` servislerini de başlatır. İkisi de isteğe bağlıdır; kullanmayacaksanız `docker compose stop reranker qdrant` ile durdurabilirsiniz, arama onlarsız çalışır.

### İlk deneme

Örnek belgeleri yükleyin (`eval/docs` içindeki 10 belge):

```powershell
Get-ChildItem eval\docs -File | ForEach-Object { curl.exe -s -F "files=@$($_.FullName)" http://localhost:8000/api/documents }
```

Arayüzde soru sorun ya da LLM'i karıştırmadan yalnızca aramayı deneyin:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType "application/json" -Body '{"query": "XR-2040 pil omru", "top_k": 5, "mode": "hybrid"}'
```

Sonuçtaki `vector_rank` ve `keyword_rank` alanları her parçanın hangi aramadan geldiğini gösterir; `vector_score` kosinüs benzerliği, `keyword_score` `ts_rank_cd` puanıdır.

## Mimari

Ayrıntılı anlatım, diyagramlar, veri modeli ve tasarım kararları: [docs/architecture.md](docs/architecture.md).

| Servis | Görev | Adres |
|---|---|---|
| `frontend` | Next.js arayüzü (ayrı repo) | http://localhost:3000 |
| `backend` | FastAPI: yükleme, işleme, arama, sohbet, değerlendirme | http://localhost:8000 (API belgesi: `/docs`) |
| `postgres` | pgvector eklentili PostgreSQL 17; doğruluk kaynağı | `127.0.0.1:5432` |
| `ollama` | Embedding ve LLM, GPU üzerinde | `127.0.0.1:11434` |
| `ollama-pull` | Modelleri indirip kapanan tek seferlik iş | |
| `reranker` | İsteğe bağlı: cross-encoder (`bge-reranker-v2-m3`, text-embeddings-inference), GPU üzerinde | `127.0.0.1:8081` |
| `qdrant` | İsteğe bağlı: ikinci vektör deposu; backend PostgreSQL'den kendiliğinden eşitler | `127.0.0.1:6333` (gRPC 6334) |

Modeller: embedding `bge-m3` (1024 boyut), cevap `gemma3:4b`; ikisi de Ollama üzerinde.

**Belge yükleme:** dosya diske yazılır ve SHA-256 özeti alınır → metin çıkarılır (gerekirse OCR) → parçalanır → parçalar 16'lık gruplarla embedding'e çevrilir → metin, vektör ve tam metin sütunu tek transaction'da `chunks` tablosuna yazılır. İşleme arka planda yürür; aşama ve yüzde belge kaydından izlenir.

**Soru:** sorgu yeniden yazma (yalnızca takip sorularında) → sorgu genişletme (isteğe bağlı) → embedding → vektör ve anahtar kelime aramaları, ağırlıklı RRF ile birleştirme → reranker (isteğe bağlı) → bağlam bütçesi → LLM (akış) → atıf ve sayı denetimi → mesaj ve iz kaydı.

### Kod yapısı

```
app/
├── main.py            uygulamayı kurar; routers/ içindeki her modülü kendiliğinden yükler
├── config.py          ortam değişkenlerinden ayarlar
├── db.py              bağlantı havuzu ve sorgu yardımcıları
├── migrate.py         migration uygulayıcısı (açılışta çalışır)
├── migrations/        NNNN_ad.sql dosyaları
├── routers/           uç noktalar: health, documents, chunks, collections, search, chat, conversations,
│                      feedback, traces, stats, settings, models, evaluation
├── rag/
│   ├── pipeline.py    RagOptions ve arama aşamaları: yeniden yazma → genişletme → embedding → arama → reranker
│   ├── retrieval.py   aday listeleri (vektör deposu + tam metin), ağırlıklı RRF, belge filtresi
│   ├── expansion.py   sorgu genişletme aşaması (çoklu sorgu, HyDE)
│   ├── rerank.py      reranker aşaması (ayrı servise HTTP; kapalıysa atlanır)
│   ├── prompts.py     sistem istemi şablonları, sorgu yeniden yazma istemi, bağlam kurma
│   ├── generation.py  cevap üretimi: bağlam bütçesi, atıf doğrulama, sayısal denetim, takip soruları
│   └── tracing.py     izleme (trace) kaydı
├── vectorstores/      vektör deposu arayüzü; pgvector ve Qdrant uygulamaları; PostgreSQL → Qdrant eşitlemesi
├── ingest/
│   ├── parsing.py     metin çıkarma ve OCR (PDF, DOCX, metin, görsel); türe göre yönlendirme
│   ├── formats.py     HTML, PPTX, XLSX, CSV, EPUB, e-posta
│   ├── html_text.py   HTML'den ana metin (gezinme/altbilgi ayıklama)
│   ├── urlfetch.py    URL'den güvenli indirme (iç ağ adresleri engellenir)
│   ├── chunking.py    parçalama stratejileri: recursive, markdown, sentence, semantic
│   ├── collections.py koleksiyonlar
│   ├── store.py       belge kayıt sorguları (listeleme, süzme, kopya arama)
│   └── service.py     belge işleme (çıkarma → parçalama → embedding → kayıt), kuyruk ve ilerleme
├── evaluation/        ölçüm mantığı: metrikler, kurala dayalı kontroller, LLM hakemi, çalıştırıcı, karşılaştırma
└── llm/
    └── ollama.py      Ollama istemcisi (embedding, sohbet, model yönetimi, eşzamanlı üretim sınırı)
scripts/eval.py             arama ve cevap kalitesi değerlendirmesi
scripts/bench_retrieval.py  arama yapılandırmalarını karşılaştırır (isabet, MRR, aşama gecikmeleri)
scripts/bench_hnsw.py       HNSW parametreleri: pgvector ve Qdrant'ta recall ve gecikme (sentetik veri)
eval/                       değerlendirme kümesi: 10 belge, 60 soru
tests/unit/                 birim testleri (pytest; veritabanı ve model gerektirmez)
tests/smoke*.py             uçtan uca testler (çalışan servislere karşı)
```

## Özellikler

### Belge işleme

Uç noktalar ve alanlar: [docs/api/ingestion.md](docs/api/ingestion.md).

- **Kaynaklar:** dosya yükleme (`POST /api/documents`), URL'den içe aktarma (`/url`), yapıştırılan metin (`/text`). Dosya sınırı 50 MB.
- **Türler:** PDF, DOCX, PPTX, XLSX, CSV/TSV, HTML, EPUB, e-posta (`.eml`), Markdown, TXT ve görseller (PNG, JPG, TIFF, BMP, WEBP). Türkçe ve İngilizce.
- **Metin çıkarma:** PDF sayfa sayfa okunur; bir sayfada 50 karakterden az metin varsa sayfa 200 DPI ile görüntüye çevrilip Tesseract (`tur+eng`) uygulanır. Görseller doğrudan OCR'a gider. PPTX'te her slayt, XLSX'te her çalışma sayfası, EPUB'da her bölüm bir sayfadır; XLSX/CSV satırları `Başlık: değer; Başlık: değer` biçiminde metne çevrilir. HTML'de gezinme, altbilgi ve kenar çubuğu atılır. Başlıklar metne `#` ile yazılır.
- **Parçalama:** dört strateji. `recursive` (varsayılan; yaklaşık 1200 karakter, 200 karakter örtüşme), `markdown` (başlıklara göre), `sentence` (cümle sınırlarında; Türkçe kısaltmaları bölmez), `semantic` (ardışık cümlelerin embedding benzerliği düştüğü yerde). Strateji, boyut, örtüşme ve "bağlamsal parça" (embedding'e belge adı ve başlık yolu eklenir) yüklemede seçilir. `POST /api/documents/{id}/reindex` ile dosyayı yeniden yüklemeden değiştirilir.
- **Kopya tespiti:** aynı içerik (SHA-256) daha önce yüklenmişse yeni belge oluşturulmaz, var olan döner. `on_duplicate=allow` ile yine yüklenir.
- **Düzenleme:** koleksiyonlar (bir belge tek koleksiyonda), etiketler, serbest üstveri.
- **İlerleme:** aynı anda en fazla 2 belge işlenir. Aşama ve yüzde belge kaydında görünür (`stage`, `progress`). Başarısız belge `POST /api/documents/{id}/retry` ile yeniden denenir.
- **İnceleme:** çıkarılmış tam metin, parça listesi, parçanın metindeki karakter aralığı ve başlık yolu, parça uzunluğu istatistikleri.

### Arama

Uç noktalar ve alanlar: [docs/api/retrieval.md](docs/api/retrieval.md). Ölçümler ve varsayılanların gerekçesi: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).

`hybrid` modunda iki ayrı aday listesi alınır (her biri en fazla 30 parça):

- vektör: soru embedding'ine kosinüs uzaklığı en küçük parçalar (pgvector, HNSW),
- anahtar kelime: sorudaki kelimelerden herhangi birini içeren parçalar, `ts_rank_cd` ile sıralanır (PostgreSQL tam metin araması, Türkçe ve İngilizce kökler).

Listeler ağırlıklı **RRF** (Reciprocal Rank Fusion) ile birleştirilir: her parçanın puanı, geçtiği listelerdeki `ağırlık / (rrf_k + sıra)` değerlerinin toplamıdır. Ham puanların ölçeklerini eşitlemek gerekmez. Varsayılanlar `rrf_k=2`, vektör 1,0, anahtar kelime 0,3. Bu değerlerle anahtar kelime araması vektörün ilk iki adayı arasında hakemlik yapar, ama zayıf bir kelime eşleşmesi vektörün birincisini yerinden edemez. En iyi `TOP_K` (6) parça seçilir. `vector` ve `keyword` modlarında yalnızca ilgili liste kullanılır.

İsteğe bağlı ekler, hepsi istek başına açılır:

- **Kısa kod sorgusu artışı** (`code_boost`, varsayılan açık): sorgu en fazla üç kelimeyse ve kod benzeri bir sözcük içeriyorsa (`RMA-4471`), anahtar kelime listesi öne alınır.
- **Reranker** (`rerank`, varsayılan kapalı): ilk 20 adayı cross-encoder ile yeniden sıralar.
- **Sorgu genişletme** (`query_expansion`, varsayılan kapalı): LLM soruyu birkaç biçimde yeniden yazar (`multi_query`) ya da varsayımsal bir cevap yazar (`hyde`); her sorgu ayrı aranır, listeler aynı RRF ile birleşir.
- **Qdrant** (`vector_store`): vektör adayları pgvector yerine Qdrant'tan alınır. `native_hybrid` ile birleştirmeyi Qdrant'ın kendisi yapar (yoğun + seyrek vektör).

Reranker ve Qdrant ayrı servislerdir; kapalıysa arama onlarsız tamamlanır ve durum ize yazılır.

İstek gövdesindeki `options` nesnesi (`RagOptions`) o isteğin ayarlarını değiştirir:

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
| `code_boost` | `true` | kısa kod sorgularında anahtar kelime listesini öne al |
| `rerank`, `rerank_candidates` | `RERANK` (`false`), 20 | cross-encoder ile yeniden sıralama ve ona verilen aday sayısı |
| `query_expansion`, `expansion_queries` | `"none"`, 3 | `none`, `multi_query` ya da `hyde`; çoklu sorguda üretilen sorgu sayısı |
| `vector_store`, `native_hybrid` | `VECTOR_STORE` (`pgvector`), `false` | `pgvector` ya da `qdrant`; Qdrant'ın kendi hibrit araması |
| `ef_search` | deponun varsayılanı | HNSW arama genişliği |

### Sohbet ve cevap üretimi

Uç noktalar ve NDJSON olaylarının tam listesi: [docs/api/chat.md](docs/api/chat.md).

- **Akış** (`POST /api/chat`): yanıt satır satır JSON (NDJSON) olarak gelir: `meta`, `sources`, `token`..., `done`. `done` olayı isteğin `trace_id` değerini ve denetim sonuçlarını taşır.
- **Sorgu yeniden yazma:** sohbette önceki mesaj varsa LLM, son mesajlara (varsayılan 6) bakarak "peki ya o?" gibi bir soruyu tek başına anlaşılır hale getirir. İlk soruda bu adım atlanır.
- **İstem:** parçalar numaralandırılıp bağlam olarak verilir. Sistem istemi yalnızca bağlamı kullanmasını, kaynağı `[1]` biçiminde belirtmesini ve sorunun dilinde cevaplamasını ister. Şablonlar: `default`, `concise`, `detailed`, `bullets`, `quotes`, `custom`.
- **Bağlam bütçesi:** geçmiş ve parçalar modelin bağlam penceresine (`LLM_NUM_CTX`, 8192) sığdırılır; sığmayan parçalar `done` olayında bildirilir. Pencerenin dışında kalan eski mesajlar LLM ile özetlenir.
- **Cevap denetimi:** cevap bitince `[n]` işaretleri ayıklanır (`used_sources`, `invalid_citations`) ve cevaptaki sayı ile kodların parçalarda geçip geçmediğine bakılır (`warnings`). Denetim cevabı değiştirmez.
- **"Bulunamadı" kısa yolu** (`no_answer_mode: "skip"`): parça yoksa ya da en iyi benzerlik eşiğin altındaysa LLM çağrılmaz.
- **Sohbet işlemleri** (`/api/conversations`): yeniden üretme (eski cevap sürüm olarak saklanır), mesaj düzenleme, yeniden adlandırma, sabitleme, arşivleme, metin arama, LLM ile başlık, Markdown/JSON dışa aktarma, sohbet bazında kalıcı seçenekler (belge ya da koleksiyon filtresi).
- **Geri bildirim** (`/api/messages/{id}/feedback`, `/api/feedback`): beğeni/beğenmeme, neden etiketi, yorum; beğenilmeyenlerin değerlendirme kümesi biçiminde JSONL dışa aktarımı.
- **Sağlamlık:** Ollama'ya erişilemediğinde ve model bulunamadığında `error` olayı `code` taşır (`ollama_unreachable`, `model_not_found`, `timeout`). Eşzamanlı üretim sınırı aşılınca istek sıraya girer ve `queue` olayı alır. İstemci bağlantıyı keserse o ana kadarki cevap "yarıda kesildi" işaretiyle kaydedilir.

Sayısal denetimin sınırı: yalnızca "bu sayı ya da kod parçalarda hiç geçiyor mu" sorusuna bakar. Doğru sayının yanlış şeye atfedilmesini (14 ay yerine 4 ay) yakalayamaz.

### Çalışma zamanı ayarları ve modeller

- **Ayarlar** (`/api/settings`): varsayılan `RagOptions` değerleri, sistem istemi şablonu ve cevap üretimi ayarları veritabanında durur, yeniden başlatmadan değişir. Öncelik sırası: `.env` → ayar → sohbetin kalıcı seçenekleri → istekteki `options` / `generation`. `GET /api/settings/schema` alanları türü, sınırları ve açıklamasıyla listeler; `RagOptions`'a eklenen alan kendiliğinden görünür.
- **Modeller** (`/api/models`): indirilmiş modeller (boyut, aile, bağlam penceresi, bellekte mi, yaklaşık VRAM), indirme (ilerleme akışıyla), silme, varsayılan sohbet modeli. Embedding modeli buradan değiştirilemez.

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

`GET /api/traces?limit=20&offset=0` yeniden eskiye bir sayfa döndürür (`{items, total, limit, offset}`; öğelerde parçalar yerine `hit_count` vardır). `GET /api/traces/{id}` parçalarıyla birlikte tek kaydı verir. `POST /api/traces/{id}/replay` bir izin sorusunu aynı ya da değiştirilmiş seçeneklerle yeniden çalıştırır. Sohbet silinince izleri de silinir.

`GET /api/stats` izlerden özet çıkarır: günlük soru sayısı, aşama gecikmelerinin p50/p95'i, model kullanımı, geri bildirim ve "bulunamadı" oranı.

### Değerlendirme

`eval/docs/` içinde 10 örnek belge, `eval/questions.jsonl` içinde 60 soru vardır. İlk 30 soru projenin ilk sürümünden kalır (belgelerde "dalga 0"); kalanı sonradan eklenen çok parçalı, çok belgeli ve cevabı belgelerde olmayan sorulardır. Her sorunun referans cevabı ve türü kayıtlıdır. İki şey ölçülür:

- **Arama:** İsabet@1/@3/@K, MRR, nDCG, çok belgeli sorularda recall, parça düzeyinde "cevabı içeren parça geldi mi", aşama süreleri (p50/p95); hepsi soru türüne göre kırılımla.
- **Cevap kalitesi:** referans cevaba göre doğruluk, bağlama sadakat, `[n]` atıflarının doğruluğu, cevapsız sorularda çekimser kalma, cevap dili. Sayılar ve kodlar kurala dayalı kontrol edilir; gerisi için yerel bir LLM hakemi kullanılır. Hakem 71 etiketli örnekle sınandı: doğruluk kararında uyum %96 (kappa 0,92), sadakat kararında %71 (kappa 0,40); yani sadakat kararına güvenilmemeli ([ayrıntı](docs/evaluation-baseline.md#hakem-güvenilirliği)).

Kayıtlı çalıştırmalar, iki çalıştırmanın karşılaştırması ve deney matrisi API üzerinden de kullanılır (`/api/evaluation`); arayüzde ayrı bir sayfası vardır.

- Soru biçimi, bayraklar, metriklerin tanımı ve sınırlar: [eval/README.md](eval/README.md)
- Uç noktalar: [docs/api/evaluation.md](docs/api/evaluation.md)

## Ölçüm sonuçları

Kaynak: [docs/evaluation-baseline.md](docs/evaluation-baseline.md) (26 Aralık 2026). Ortam: 10 belge, 30 parça (`CHUNK_SIZE=1200`), embedding `bge-m3`, cevap ve hakem modeli `gemma3:4b`, RTX 4070 Ti. Her satır tek çalıştırmadır; 1–2 soruluk farklar gürültü sayılmalıdır.

Özet:

- Arama güçlü, darboğaz cevap modeli. Doğru belge 52 sorunun 52'sinde ilk 3 parçada; cevap ise cevaplanabilir 52 sorunun 39'unda doğru (%75).
- Bağlam cevabı içerdiği halde cevabın yanlış olduğu soru: 10 / 49.
- Atıflar zayıf: cevapların %88'i kaynak gösteriyor, ama atıf yalnızca %58'inde doğru parçayı işaret ediyor.
- Hibrit arama ilk sürümde vektörden kötüydü; ağırlıklı RRF ile düzeldi. Bugün vektöre üstünlüğü 1 sorudur.

### Arama (beklenen belgesi olan 52 soru, `top_k=6`)

| Mod | İsabet@1 | İsabet@6 | MRR | Cevabı içeren parça ilk 6'da |
|---|---|---|---|---|
| `hybrid` (varsayılan) | 50/52 (%96) | 52/52 | 0,981 | 49/52 (%94) |
| `vector` | 49/52 | 52/52 | 0,971 | 49/52 (%94) |
| `keyword` | 35/52 | 44/52 | 0,739 | 40/52 (%77) |

`top_k`'yı büyütmenin kazancı belge değil parça düzeyindedir: cevabı içeren parça hibritte `top_k=3` ile %90, 6 ile %94, 12 ile %100 bağlama giriyor. Bunun cevap doğruluğuna etkisi ölçülmedi.

### Hibrit arama: önce ve sonra (ilk 30 soru)

| Durum | Mod | İsabet@1 | İsabet@6 | MRR |
|---|---|---|---|---|
| İlk sürüm | `hybrid` (`rrf_k=60`, ağırlık 1:1) | 23/30 | 29/30 | 0,829 |
| İlk sürüm | `vector` | 27/30 | 30/30 | 0,950 |
| İlk sürüm | `keyword` | 19/30 | 24/30 | 0,700 |
| Bugün | `hybrid` (`rrf_k=2`, anahtar kelime 0,3) | 28/30 | 30/30 | 0,967 |
| Bugün | `vector` | 27/30 | 30/30 | 0,950 |

İsabet@1 sütunu [docs/retrieval-experiments.md](docs/retrieval-experiments.md) içindeki aynı 30 soruluk ölçümden, diğer sütunlar taban çizgisi belgesinden alınmıştır.

İlk sürümde hibrit, tek başına vektörden kötüydü. Nedeni `rrf_k=60` ve eşit ağırlıktı: iki listede de geçen her parça, tek listede birinci olan parçayı geçiyor, zayıf kelime eşleşmeleri vektörün doğru bulduğu parçayı aşağı itiyordu. `rrf_k=2` ve anahtar kelime ağırlığı 0,3 ile hibrit 23/30'dan 28/30'a çıktı. Yeni ağırlıklar bu 30 soruya bakılarak seçildi; ayar seçiminde kullanılmayan 22 soruda hibrit vektörle aynı İsabet@1'i verdi (ızgara ölçümünde ikisi de 17/22). Kesin olan, hibritin artık vektörden kötü olmadığıdır. Izgara araması ve soru bazında inceleme: [docs/retrieval-experiments.md](docs/retrieval-experiments.md).

### Cevap kalitesi (60 soru, varsayılan yapılandırma)

| Metrik | Değer |
|---|---|
| Doğruluk (cevapsız sorular dahil) | 45/60 (%75) |
| Doğruluk (cevaplanabilir sorular) | 39/52 (%75) |
| Hakem: bağlama sadık | 54/60 (%90) |
| Kural: cevaptaki tüm sayılar bağlamda var | 60/60 (%100) |
| Kaynak gösterilen cevaplar | 46/52 (%88) |
| Atıf doğru parçayı gösteriyor | 30/52 (%58) |
| Cevapsız sorularda çekimser kalma | 6/8 (%75) |
| Cevaplanabilir soruda yersiz "bilgi yok" | 6/52 (%12) |
| Cevap dili = soru dili | 58/58 (%100) |

Hakem kararları (sadakat) doğrulanmamış sayılardır; kurala dayalı satırlar hakemden bağımsızdır. Soru türüne göre kırılım, hata türleri ve örnekler taban çizgisi belgesindedir. En zayıf türler kod/numara soruları (4/8), çok parçalı (3/5) ve çok belgeli (5/8) sorulardır.

### Gecikme (aynı çalıştırma)

| Aşama | p50 | p95 |
|---|---|---|
| Soru embedding'i | 61 ms | 1034 ms |
| Veritabanı araması | 5 ms | 21 ms |
| İlk token | 3,9 sn | 7,2 sn |
| LLM (cevabın tamamı) | 7,9 sn | 26,0 sn |
| Hattın tamamı | 8,2 sn | 26,1 sn |

Bu süreler etkileşimli kullanımdakinden yüksektir: çalıştırma sırasında cevap ve hakem aynı modeli sırayla kullandı ve ekran kartı başka uygulamalarla paylaşımlıydı.

### Arama deneyleri

Kaynak: [docs/retrieval-experiments.md](docs/retrieval-experiments.md). Bu ölçümler `scripts/bench_retrieval.py` ile alındı. Bu tablo betiğin eski sayımıyla alındı: çok belgeli sorularda yalnızca tek beklenen belge sayılıyordu, bu yüzden hibrit burada 44/52, taban çizgisinde 50/52 görünür. Betik sonradan düzeltildi ve aynı yapılandırma yeni sayımla 50/52 verdi; aşağıdaki satırlar yeniden ölçülmedi. Yapılandırmalar arası farklar geçerlidir, mutlak sayılar taban çizgisiyle karşılaştırılmamalıdır.

| Yapılandırma (52 soru, K=6) | İsabet@1 | MRR | Ek gecikme (p50) |
|---|---|---|---|
| `vector` | 43/52 | 0,913 | - |
| `hybrid` (varsayılan) | 44/52 | 0,920 | - |
| `hybrid` + reranker (10 / 20 / 30 aday) | 46/52 | 0,939 | 50 / 74 / 92 ms |
| `keyword` + reranker | 41/52 | 0,833 | 51 ms |
| `vector` + `multi_query` | 38/52 | 0,859 | ~600 ms |
| `vector` + `hyde` | 43/52 | 0,913 | ~1200 ms |

- **Reranker** İsabet@1'i 2–3 soru artırdı; aday sayısı bu kümede fark etmedi. Yaklaşık 1,6 GB VRAM ister. Masaüstü uygulamalarının 6 GB VRAM kullandığı durumda LLM ile birlikte 12 GB'ı aştığı için varsayılan kapalıdır. CPU üzerinde kullanılabilir hızda çalışmadı.
- **Sorgu genişletme:** `multi_query` bu kümede zarar verdi, `hyde` nötr kaldı (dört soru kazandı, dört soru kaybetti). İkisi de soru başına bir LLM çağrısı ekler. Varsayılan kapalı.
- **BM25** `ts_rank_cd`'ye karşı net bir kazanç getirmedi ve sorgusu yaklaşık 3 kat yavaş. Varsayılan `ts_rank_cd`.
- **Qdrant:** aynı soruda iki depo aynı parçaları aynı benzerlik puanıyla döndürdü; Qdrant kapalıyken arama pgvector ile sürdü.

### Ölçülmeyenler

- Reranker, sorgu genişletme, `top_k` ve parçalama stratejisinin **cevap** doğruluğuna etkisi (yalnızca arama metrikleri var).
- Aynı yapılandırmanın tekrarlı çalıştırmalardaki dağılımı.
- Daha büyük bir cevap modeliyle karşılaştırma.
- pgvector ile Qdrant'ın isabet, MRR ve gecikme karşılaştırması; HNSW parametrelerinin etkisi. Betikler hazır, sonuç tablosu alınmadı.
- `code_boost`'un değerlendirme kümesindeki etkisi.

### Ölçümü yeniden çalıştırma

Örnek belgeler yüklü olmalıdır ([İlk deneme](#ilk-deneme)). Önce PowerShell'in Docker'a UTF-8 göndermesini sağlayın; bu satır olmadan Windows PowerShell 5.1 Türkçe harfleri `?` olarak gönderir:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

Yalnızca arama (LLM çağrılmaz):

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

Betik `--mode {hybrid,vector,keyword}` ve `--top-k N` seçeneklerini alır. Cevap kalitesini de ölçmek için `--answers` ekleyin. Taban çizgisi çalıştırması (60 soru, hakemle) bu makinede yaklaşık 30 dakika sürdü:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --answers
```

Herhangi bir `RagOptions` alanı `--option rerank=true` biçiminde verilir. `--grid mode=hybrid,vector --grid top_k=3,6` bir deney matrisi çalıştırıp tek tabloda özetler. `--scope` aramayı değerlendirme belgeleriyle sınırlar (veritabanında başka belgeler varsa gerekir). `--save` sonuçları veritabanına yazar. Taban çizgisini üreten tam komutlar [docs/evaluation-baseline.md](docs/evaluation-baseline.md) sonundadır.

## Testler

Host'ta Python gerekmez; testler backend imajının içinde çalışır.

Birim testleri ve lint (veritabanı, Ollama ve GPU gerektirmez; GitHub Actions'ta her push ve pull request'te de çalışır, bkz. `.github/workflows/ci.yml`):

```powershell
powershell -ExecutionPolicy Bypass -File tests\unit.ps1
```

Uçtan uca smoke testi (servisler çalışıyor olmalı; kendi yüklediği belge ve sohbetleri siler, backend'i bir kez yeniden başlatır):

```powershell
powershell -ExecutionPolicy Bypass -File tests\smoke.ps1
```

Sohbet alanının uçtan uca kontrolleri (gerçek LLM çağrıları yapar, birkaç dakika sürer; açtığı sohbetleri siler, değiştirdiği ayarları geri yükler, backend'i yeniden başlatmaz). `SMOKE_PULL_MODEL` verilirse model indirme ve silme de denenir:

```powershell
docker compose run --rm --no-deps -T -e API_URL=http://backend:8000 -v "${PWD}\tests:/tests" backend python /tests/smoke_chat.py
```

Diğer alanların uçtan uca betikleri de hedef adresi `API_URL` ortam değişkeninden okur: `tests/smoke_ingestion.py` (belge işleme), `tests/smoke_retrieval.py` (arama; reranker ve Qdrant ayaktaysa onları da dener), `tests/smoke_evaluation.py` (değerlendirme API'si). Her betiğin başında ne yüklediği ve neyi sildiği yazılıdır.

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

Qdrant kullanıyorsanız koleksiyonu da yeniden kurun (`POST /api/vector-stores/qdrant/rebuild`): var olan koleksiyon eski vektör boyutuyla kalır.

## Sorun giderme

| Belirti | Olası neden ve çözüm |
|---|---|
| `ollama` başlamıyor, `could not select device driver "nvidia"` | Docker GPU'yu göremiyor. NVIDIA sürücüsünü ve WSL2 arka ucunu kontrol edin. GPU'suz denemek için `docker-compose.yml` içinde `ollama` servisindeki `deploy:` bloğunu kaldırın (çok yavaşlar). `reranker` servisi de GPU ayırır; kullanmayacaksanız başlatmayın. |
| Cevaplar çok yavaş | `docker compose exec ollama ollama ps` çıktısında modelin GPU'da mı CPU'da mı çalıştığına bakın. VRAM yetmiyorsa daha küçük model seçin. |
| `model "..." not found` | İndirme bitmemiş ya da başarısız. `docker compose logs ollama-pull`; gerekirse `docker compose up -d ollama-pull`. |
| `port is already allocated` | `.env` içinde ilgili `*_PORT` değerini değiştirin. `BACKEND_PORT` değişirse arayüz için `docker compose up -d --build` gerekir. |
| Belge `failed` durumunda | Hata metni belge kaydında görünür (`GET /api/documents`). Ayrıntı için `docker compose logs backend`. |
| `... boyutlu vektör üretiyor, ancak EMBED_DIM=...` | `EMBED_DIM` yanlış; düzeltip veritabanını sıfırlayın (bkz. "Model değiştirme"). |
| Sonuçlarda aynı parça iki kez çıkıyor | Aynı dosya `on_duplicate=allow` ile ya da kopya tespitinden önce iki kez yüklenmiş; birini silin. (`content_hash` alanı aynı olan belgeler kopyadır.) |
| OCR sonucu bozuk | Taramanın çözünürlüğü düşük ya da sayfa eğik olabilir. PDF sayfasında 50 karakterden fazla (bozuk) bir metin katmanı varsa OCR hiç çalışmaz. |
| Kod değiştirdim, etkisi yok | Kod imaja kopyalanır: `docker compose up -d --build`. |
| Yeni uç nokta 404 veriyor | Router modülü içe aktarılamamış olabilir. `GET /api/health` cevabındaki `router_errors` alanına ve `docker compose logs backend` çıktısına bakın. |
| Backend açılmıyor, `... uygulanamadı` | Bir migration hata vermiş; yalnızca o dosya geri alınır. Dosyayı düzeltip `docker compose up -d --build backend`. |
| `POSTGRES_PASSWORD` değiştirdim, bağlanamıyor | Parola yalnızca volume ilk oluşturulurken uygulanır; veritabanını sıfırlayın. |
| `rerank=true` verdim, sıra değişmedi | Reranker servisi kapalı olabilir; arama onsuz tamamlanır. İzdeki `extra.rerank` alanına ya da `GET /api/search/config` cevabındaki `reranker.available` değerine bakın. |

## Denenecekler

Her deneyde **tek bir şeyi** değiştirin, `eval` betiğini çalıştırın, sonucu not edin. Küme küçük olduğu için varsayılan `TOP_K=6` ile belge düzeyindeki isabet tavandadır; karşılaştırmaları `--top-k 1` ve `--top-k 3` ile ve parça düzeyindeki metrikle de yapın:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --top-k 3
```

Aşağıda "Beklenen" başlığı altında yazanlar hipotezdir, ölçülmüş sonuç değildir. Tahmininizi önce yazın, sonra ölçün. Ölçülmüş olanlar ayrıca belirtilmiştir.

### 1. Parça boyutu ve strateji (ölçülmedi)

Tek tek belgelerde denemek için silip yüklemek gerekmez: `POST /api/documents/{id}/reindex` gövdesinde `strategy`, `chunk_size`, `chunk_overlap` verin (toplu: `POST /api/documents/reindex` ve `document_ids`). Sonucu `GET /api/documents/{id}/stats` ve `/chunks` ile inceleyin. Değerlendirme belgelerini yeniden indekslemek taban çizgisini değiştirir; karşılaştırma yapacaksanız önce ölçün.

**Değiştirin:** `.env` içinde `CHUNK_SIZE` (400, 800, 1200, 2400) ve `CHUNK_OVERLAP` (0, 200, 400). Sonra `docker compose up -d` çalıştırın, tüm belgeleri silip yeniden yükleyin (`.env` değerleri yalnızca ayar verilmeyen yüklemelerde kullanılır):

```powershell
(Invoke-RestMethod http://localhost:8000/api/documents) | ForEach-Object { Invoke-RestMethod -Method Delete "http://localhost:8000/api/documents/$($_.id)" }
```

Bu komut veritabanındaki **tüm** belgeleri siler.

**Ölçün:** İsabet@1, MRR, "cevabı içeren parça" oranı, belge başına parça sayısı (`chunk_count`) ve `--answers` ile cevap doğruluğu.

**Beklenen:** Küçük parçalar daha keskin eşleşir ama bağlamı böler (başlık bir parçada, sayı ötekinde kalır). Büyük parçalarda vektör birçok konunun ortalamasına dönüşür. Belge düzeyindeki isabet bölünmüş cevapları göstermez; parça düzeyindeki metriğe bakın.

### 2. `TOP_K` (arama ölçüldü, cevap etkisi ölçülmedi)

**Ölçülen:** belge düzeyinde isabet `top_k=3`'te de tam. Cevabı içeren parçanın bağlama girme oranı hibritte 3 / 6 / 12 için %90 / %94 / %100 ([docs/evaluation-baseline.md](docs/evaluation-baseline.md)).

**Değiştirin:** 1, 3, 6, 12 (`--top-k N` ile ölçüm; sohbette istek başına `options.top_k`, kalıcı olarak `.env` içinde `TOP_K` ve `docker compose up -d`).

**Ölçün:** `--answers` ile cevap doğruluğu, cevap süresi, cevaptaki yanlış veya ilgisiz bilgi.

**Beklenen:** Cevap kalitesi bir noktadan sonra ilgisiz parçalar yüzünden düşebilir ve küçük model yavaşlar. Büyük `TOP_K` ve büyük parçalar birlikte `LLM_NUM_CTX=8192` sınırını zorlar. Sohbette sığmayan parçalar bağlam bütçesi tarafından atılır ve `done` olayında bildirilir; `eval` betiği bağlam bütçesi uygulamaz.

### 3. Yalnızca vektör, yalnızca anahtar kelime, hibrit (ölçüldü)

Sonuçlar [Ölçüm sonuçları](#ölçüm-sonuçları) bölümündedir. Kısaca: ilk sürümün eşit ağırlıklı hibriti vektörden kötüydü; ağırlıklı RRF ile bu düzeldi. Soru bazında görülenler:

- Anahtar kelime araması ilk 30 sorunun 6'sında doğru belgeyi ilk 6 parçaya sokamıyor; hepsi farklı kelimelerle ya da başka dilde sorulmuş sorular ("Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm?", "My work laptop was stolen...": belge Türkçe). `MK-DIN35`, `MK-SEC-2026-014` gibi kodlarda ise 1. sırada.
- Eski hibrit bu sorularda zayıf anahtar kelime eşleşmelerine de tam sıra puanı veriyordu: vektörün 1. sırada bulduğu sorular hibritte 2–5. sıraya düşüyor, biri ("How many days per week can office staff work from home?") ilk 6'dan çıkıyordu.
- Hibritin kazandığı yer kodlar: `MK-SEC-2026-014 hangi sürümde giderildi?` ve "Ekip planının aylık ücreti nedir?" vektörde 2., hibritte 1. sırada.

Mod `eval` betiğinde `--mode` ile, `POST /api/search` gövdesinde `"mode"` ile, sohbette `"options": {"mode": "..."}` ile seçilir:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3
```

Kendi ağırlıklarınızı denemek için (`rrf_k=60, keyword_weight=1` ilk sürümün davranışını verir):

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.bench_retrieval --preset modes --config "deneme:rrf_k=10,keyword_weight=0.5"
```

### 4. HNSW parametreleri (ölçülmedi)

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

`ef_search` yeni bağlantılarda geçerli olur: `docker compose restart backend`. İstek başına da verilebilir (`options.ef_search`; pgvector ve Qdrant için). İndeks parametreleri `GET /api/vector-stores` cevabında görünür.

**Ölçün:** İndeksin kullanılıp kullanılmadığı ve süre:

```sql
EXPLAIN ANALYZE SELECT id FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 30;
```

**Beklenen:** Bu küçük kümede PostgreSQL büyük olasılıkla indeksi hiç kullanmaz (sıralı tarama daha ucuzdur) ve ölçümler değişmez. Bu da bir derstir. Etkiyi görmek için `SET enable_seqscan = off;` ile indeksi zorlayın ya da on binlerce parça yükleyin; sonuçları indekssiz (tam) aramayla karşılaştırıp recall hesaplayın. `ef_search` artınca recall ve süre artar.

**Hazır araç:** `scripts/bench_hnsw.py` asıl tabloya dokunmadan 10.000 sentetik vektörle `m`, `ef_construction`, `ef_search` değerlerini iki depoda tarar (recall@10, p50/p95 gecikme, indeks kurma süresi):

```powershell
docker compose exec -T backend python -m scripts.bench_hnsw
```

Bu betiğin sonuç tablosu henüz alınmadı ([docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 6).

### 5. Farklı embedding modeli (ölçülmedi)

**Değiştirin:** `EMBED_MODEL` ve `EMBED_DIM`, ardından veritabanını sıfırlayın (bkz. "Model değiştirme"). Örnekler: `nomic-embed-text` (768), `mxbai-embed-large` (1024). Boyutu model sayfasından doğrulayın.

**Ölçün:** İsabet@1 ve MRR; özellikle Türkçe sorular ve diller arası sorular; yükleme süresi.

**Beklenen:** Bu iki model İngilizce ağırlıklıdır, Türkçe ve diller arası sorularda `bge-m3`'ün gerisinde kalmaları olasıdır. Bazı modeller sorgu ve belge için özel önek ister (`nomic-embed-text`: `search_query:` / `search_document:`); kod bunları eklemez, sonucu yorumlarken hesaba katın. Farkı net görmek için "yalnızca vektör" modunu kullanın.

### 6. Reranker ve sorgu genişletme (arama ölçüldü, cevap etkisi ölçülmedi)

**Ne eklendi:** `reranker` servisi (`BAAI/bge-reranker-v2-m3`, Hugging Face text-embeddings-inference, GPU) ve `app/rag/rerank.py` aşaması. İstek başına `options.rerank`, kalıcı olarak `.env` içinde `RERANK=true`. Sorgu genişletme `options.query_expansion` ile açılır. Sayılar [Arama deneyleri](#arama-deneyleri) tablosundadır.

**Görülen:** reranker İsabet@1 ve MRR'yi iyileştirdi (+2–3 soru). Aday sayısı bu kümede fark etmedi. Aday kümesinde olmayan belge geri gelmedi (`keyword` + reranker İsabet@6'da 46/52'de kaldı). Ayrıntı: [docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 4 ve 5.

**Sıradaki:** aynı yapılandırmaları `--answers` ile çalıştırıp cevap doğruluğuna ve atıf doğruluğuna etkisine bakın. Belge düzeyindeki isabet, reranker'ın asıl işini (doğru parçayı öne almak) göstermez.

### 7. pgvector yanında Qdrant (çalışıyor, karşılaştırma ölçülmedi)

**Ne eklendi:** `qdrant` servisi ve `app/vectorstores/` altında ortak bir arayüz (`VectorStore`) ile iki uygulama. Depo `VECTOR_STORE` ayarıyla ya da istek başına `options.vector_store` ile seçilir. PostgreSQL doğruluk kaynağı olarak kalır; belge işleme kodu Qdrant'ı bilmez. `chunks` tablosundaki tetikleyici `NOTIFY` gönderir, backend dinler ve kimlik karşılaştırarak Qdrant'ı eşitler (belge silinince noktaları da silinir; embedding yeniden hesaplanmaz). Elle: `POST /api/vector-stores/qdrant/sync` ve `/rebuild`. Qdrant'ta her parça yoğun vektörün yanında BM25 ağırlıklı seyrek vektör de taşır; `options.native_hybrid=true` ile birleştirmeyi Qdrant'ın kendisi yapar.

**Doğrulanan:** aynı soruda iki depo aynı parçaları aynı benzerlik puanıyla döndürüyor; Qdrant'ın seyrek araması PostgreSQL'deki BM25 sorgusuyla aynı puanı veriyor; Qdrant kapalıyken arama pgvector ile sürüyor.

**Ölçülmeyen:** iki deponun aynı sorularla isabet, MRR ve p50/p95 gecikme karşılaştırması. Betikler hazır (`scripts/bench_retrieval.py --preset stores --preset ef`, `scripts/bench_hnsw.py`); komutlar ve beklentiler [docs/retrieval-experiments.md](docs/retrieval-experiments.md), bölüm 6'da.

**Beklenen:** Aynı embedding ve aynı mesafe ölçüsüyle bu boyutta sonuçlar aynıdır. Asıl fark işletimdedir: filtreleme, hibrit aramanın nasıl kurulduğu ve iki veri deposunu tutarlı tutma yükü.

### 8. Daha büyük cevap modeli (ölçülmedi)

Taban çizgisinde darboğaz cevap modelidir: bağlam doğru olduğu halde 10 soruda cevap yanlış ve atıf cevapların yalnızca %58'inde doğru parçayı gösteriyor. `--option model=gemma3:12b --answers` ile aynı ölçümü tekrarlayın (model önce indirilmiş olmalı). VRAM yetmezse Ollama modeli kısmen CPU'ya taşır ve süreler anlamını yitirir.

Bu ölçüldü: aynı arama ile `bonsai-2:9b` 57/60 (%95), `qwen3:8b` 56/60 (%93), varsayılan `gemma3:4b` 45/60 (%75) doğru cevap verdi (tek çalıştırma; [ayrıntı](docs/evaluation-baseline.md#cevap-modeli-karşılaştırması)). Büyük modellerde kalan hatalar, cevabı içeren parçanın ilk 6'ya girmediği sorulardır.

## Yeni özellik ekleme

Kural: **yeni dosya aç, ortak dosyaya en fazla bir satır ekle.**

### Yeni uç nokta

`app/routers/` altına yeni bir dosya açın; `app/main.py` dosyasına dokunmayın, klasördeki her modül kendiliğinden yüklenir.

```python
# app/routers/counts.py
from fastapi import APIRouter

from .. import db

router = APIRouter(prefix="/api/counts", tags=["sayılar"])


@router.get("")
async def counts():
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

### RAG hattına aşama

1. `app/rag/` altında yeni bir dosyada `async def stage(ctx: RagContext) -> None` yazın. Aşama `ctx.query`, `ctx.queries`, `ctx.hits` alanlarını okuyup değiştirir; kendi seçeneği kapalıysa hiçbir şey yapmadan döner.
2. Süreyi `with ctx.trace.span("ad"):` ile ölçün (ize `ad_ms` olarak yazılır); ek veriyi `ctx.trace.extra["ad"]` içine koyun. Parçalara eklediğiniz sayısal alanlar (ör. `rerank_score`) ize kendiliğinden yazılır. Bunlar için migration gerekmez.
3. Fonksiyonu `app/rag/pipeline.py` içindeki `RETRIEVAL_STAGES` listesinde doğru sıraya ekleyin. Liste sohbette, `POST /api/search` içinde ve `eval` betiğinde aynı şekilde çalışır; yeni aşama hemen ölçülebilir.
4. Yeni bir ayar gerekiyorsa `RagOptions` sınıfına, varsayılanı eski davranışı koruyan bir alan ekleyin. Alan `POST /api/chat` gövdesindeki `options` içinde kendiliğinden kabul edilir, ize yazılır ve ayar şemasında görünür.

Her yeni özelliği `eval` betiğiyle önce/sonra ölçün ve sonucu `docs/` altındaki ilgili belgeye yazın. Değişiklikten sonra `tests\unit.ps1` ve `tests\smoke.ps1` geçmelidir.
