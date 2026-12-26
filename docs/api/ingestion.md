# Belge işleme API'si

Belgeler, parçalar ve koleksiyonlar. Kod: `app/routers/documents.py`, `app/routers/chunks.py`,
`app/routers/collections.py`; iş mantığı `app/ingest/`. Kimlik doğrulama yoktur. Hata cevapları
`{"detail": "..."}` biçimindedir (doğrulama hatalarında FastAPI'nin 422 gövdesi: `{"detail": [{loc, msg, type}]}`).

İçindekiler: [Belge nesnesi](#belge-nesnesi) · [Listeleme](#listeleme-ve-süzme) · [Yükleme](#yükleme) ·
[URL](#urlden-içe-aktarma) · [Metin](#yapıştırılan-metin) · [Kopya tespiti](#kopya-tespiti) ·
[Parçalama ayarları](#parçalama-ayarları) · [Yeniden indeksleme](#yeniden-indeksleme) ·
[İlerleme](#ilerleme-ve-yeniden-deneme) · [Tek belge](#tek-belge) · [Parçalar](#parçalar) ·
[Koleksiyonlar](#koleksiyonlar) · [Python yardımcıları](#diğer-modüller-için-python-yardımcıları)

## Belge nesnesi

Belge döndüren her uç nokta aynı nesneyi verir. İlk dokuz alan dalga 0'dan beri aynıdır; kalanı dalga 1 ile eklendi.

```json
{
  "id": "cdfacf15-5b3e-4146-8d60-56a485456f2c",
  "filename": "izin-politikasi.md",
  "size_bytes": 1935,
  "status": "ready",
  "error": null,
  "page_count": 1,
  "chunk_count": 6,
  "used_ocr": false,
  "created_at": "2026-12-26T08:41:40.139630+00:00",

  "stage": "done",
  "progress": 100,
  "stage_detail": null,
  "file_type": "md",
  "source_type": "file",
  "source_url": null,
  "content_hash": "e3ce95e3258a97f37f671f33929bfbc1b54af4303946a5be7a7524a5f78d545b",
  "collection_id": "00000000-0000-0000-0000-000000000001",
  "collection_name": "Varsayılan",
  "tags": ["İK", "politika"],
  "metadata": {"yazar": "Ayşe Kara", "yıl": 2026},
  "chunking": {"strategy": "markdown", "size": 1200, "overlap": 200, "contextual": false, "semantic_threshold": null},
  "char_count": 1727,
  "token_estimate": 432,
  "reindex_error": null,
  "processed_at": "2026-12-26T08:42:00.104247+00:00",
  "updated_at": "2026-12-26T08:42:00.104247+00:00"
}
```

| Alan | Anlamı |
|---|---|
| `status` | `processing`, `ready`, `failed` (dalga 0 ile aynı üç değer) |
| `error` | `failed` durumunda hata metni |
| `page_count` | sayfa / slayt / çalışma sayfası / EPUB bölümü sayısı; sayfa kavramı olmayan türlerde 1 |
| `stage` | `queued`, `extracting`, `ocr`, `chunking`, `embedding`, `writing`, `done`, `failed` |
| `progress` | 0–100; bir işleme boyunca geri gitmez |
| `stage_detail` | aşamanın ayrıntısı, gösterilmeye hazır metin: `OCR: sayfa 2/3`, `Sayfa 14/120`, `32/87 parça`, `48/210 cümle`; yoksa `null` |
| `file_type` | saklanan dosyanın uzantısı, noktasız: `pdf`, `docx`, `html`, `pptx`, `xlsx`, `csv`, `epub`, `eml`, `md`, `txt`, `png`... |
| `source_type` | `file` (yükleme), `url` (URL'den), `text` (yapıştırılan metin) |
| `source_url` | `url` kaynağında yönlendirmelerden sonraki son adres |
| `content_hash` | dosya içeriğinin SHA-256 özeti (kopya tespiti) |
| `chunking` | belgenin şu anki parçalarının üretildiği ayarlar; dalga 0'da işlenmiş belgelerde `null` (o zamanki `.env` değerleri: recursive, 1200/200) |
| `char_count`, `token_estimate` | çıkarılmış metnin karakter sayısı ve yaklaşık token sayısı (`karakter / 4`, yukarı yuvarlanır). Dalga 0 belgelerinde metin ilk kez istenene kadar `null` |
| `reindex_error` | son yeniden indeksleme başarısız olduysa nedeni. Belge o durumda **`ready` kalır ve eski parçalarıyla aranabilir** |
| `processed_at` | son başarılı işlemenin zamanı |

Yükleme uç noktalarının (`POST /api/documents`, `/url`, `/text`) cevabındaki nesnede iki alan daha vardır:
`duplicate` (`true` ise yeni belge oluşturulmadı, var olan döndü) ve `duplicate_of` (o belgenin kimliği ya da `null`).

## Listeleme ve süzme

### `GET /api/documents`

Parametresiz çağrı dalga 0 ile aynıdır: tüm belgelerin **düz listesi**, yeniden eskiye.

| Sorgu parametresi | Anlamı |
|---|---|
| `tag` | etiket; tekrarlanabilir (`?tag=a&tag=b`: ikisini de taşıyanlar). Büyük/küçük harf ayırmaz |
| `collection_id` | koleksiyon |
| `type` | dosya türü (`pdf`, `html`...); tekrarlanabilir (herhangi biri) |
| `status` | `processing`, `ready`, `failed` |
| `source_type` | `file`, `url`, `text` |
| `q` | belge adında geçen metin (büyük/küçük harf ayırmaz) |
| `sort` | `created_at` (varsayılan), `updated_at`, `filename`, `size_bytes`, `chunk_count`, `page_count`, `status` |
| `order` | `desc` (varsayılan), `asc` |
| `limit`, `offset` | sayfalama; `limit` 1–500 |

Cevabın biçimi `limit` parametresine bağlıdır:

- `limit` **yoksa**: `[belge, belge, ...]` (süzgeçler ve sıralama yine uygulanır).
- `limit` **varsa**: `{"items": [belge, ...], "total": 37, "limit": 20, "offset": 0}`; `total` süzgeçlere uyan toplam sayıdır.

```powershell
Invoke-RestMethod "http://localhost:8000/api/documents?tag=politika&type=md&status=ready&sort=filename&order=asc&limit=20"
```

Hatalar: geçersiz `sort`, `order`, `status`, `limit` → 422.

### `GET /api/documents/tags`

Kullanılan etiketler, çoktan aza: `[{"tag": "politika", "count": 4}, {"tag": "İK", "count": 2}]`.

### `GET /api/documents/options`

Yükleme formunu kurmak için gerekenler:

```json
{
  "extensions": [".bmp", ".csv", ".docx", ".eml", ".epub", ".htm", ".html", ".jpeg", ".jpg", ".markdown", ".md",
                 ".pdf", ".png", ".pptx", ".tif", ".tiff", ".tsv", ".txt", ".webp", ".xhtml", ".xlsx"],
  "strategies": ["recursive", "markdown", "sentence", "semantic"],
  "defaults": {"strategy": "recursive", "size": 1200, "overlap": 200, "contextual": false, "semantic_threshold": null},
  "limits": {"chunk_size_min": 100, "chunk_size_max": 8000, "max_upload_mb": 50, "url_max_mb": 10,
             "url_timeout_seconds": 20.0, "max_text_chars": 5000000, "ingest_concurrency": 2},
  "stages": ["queued", "extracting", "ocr", "chunking", "embedding", "writing", "done", "failed"],
  "default_collection_id": "00000000-0000-0000-0000-000000000001"
}
```

## Yükleme

### `POST /api/documents` (multipart/form-data)

| Form alanı | Zorunlu | Anlamı |
|---|---|---|
| `files` | evet | bir ya da daha çok dosya |
| `on_duplicate` | | `return` (varsayılan) ya da `allow`; bkz. [Kopya tespiti](#kopya-tespiti) |
| `collection_id` | | verilmezse varsayılan koleksiyon |
| `tags` | | tekrarlanabilir alan; tek alanda virgülle ayrılmış da olabilir (`İK, politika`) |
| `metadata` | | JSON nesnesi metni: `{"yazar": "Ayşe"}` |
| `strategy`, `chunk_size`, `chunk_overlap`, `contextual`, `semantic_threshold` | | bkz. [Parçalama ayarları](#parçalama-ayarları) |

Form alanları istekteki tüm dosyalara uygulanır. Cevap **202** ve dosya sırasıyla belge listesidir; işleme arka
planda yürür, `status` alanı `GET /api/documents/{id}` ile izlenir.

```powershell
curl.exe -s -F "files=@rapor.pdf" -F "files=@stok.xlsx" -F "tags=envanter" -F "strategy=markdown" http://localhost:8000/api/documents
```

```json
[{"id": "…", "filename": "rapor.pdf", "status": "processing", "stage": "queued", "progress": 0, "duplicate": false, "duplicate_of": null, "…": "…"}]
```

Desteklenen türler ve metne çevrilme biçimi:

| Tür | Sayfa (`page`) | Metin |
|---|---|---|
| PDF | sayfa | metin katmanı; 50 karakterden az metni olan sayfaya OCR (`tur+eng`) |
| DOCX | yok | paragraflar ve tablo satırları (` \| ` ile); başlık stilleri `#` başlığına çevrilir |
| PPTX | slayt | `# slayt başlığı`, metin kutuları, tablolar, `Konuşmacı notu: …` |
| XLSX | çalışma sayfası | `# sayfa adı`, sonra her satır `Başlık: değer; Başlık: değer` (ilk dolu satır başlıktır) |
| CSV, TSV | 1 | XLSX ile aynı; ayırıcı (`,` `;` sekme `\|`) ve kodlama (UTF-8, Windows-1254) kendiliğinden bulunur |
| HTML | yok | ana içerik (`<main>`, `<article>`…); gezinme, altbilgi, kenar çubuğu, çerez bandı, betik ve stil atılır; başlıklar `#`, listeler `-`, tablo satırları ` \| ` |
| EPUB | bölüm sırası | her bölüm bir sayfa; içindekiler (nav) belgesi atlanır |
| EML | yok | `# konu`, `Kimden/Kime/Bilgi/Tarih`, gövde (düz metin tercih edilir, yoksa HTML gövde), `Ekler: ad1, ad2` (ek içerikleri işlenmez) |
| MD, TXT | yok | olduğu gibi |
| Görseller | yok | OCR |

Hatalar:

| Kod | Durum |
|---|---|
| 400 | desteklenmeyen uzantı; geçersiz `metadata` JSON'u; geçersiz etiket/üstveri; boyutun yarısını aşan örtüşme |
| 404 | `collection_id` yok |
| 413 | dosya `MAX_UPLOAD_MB` (50) sınırını aşıyor |
| 422 | alan türü ya da aralığı hatalı (ör. `chunk_size=50`, `strategy=yok`) |

Çok dosyalı istekte bir dosya reddedilirse ondan önceki dosyalar oluşturulmuş kalır (dalga 0 davranışı).
İçeriği okunamayan dosya 202 ile kabul edilir, sonra `status: "failed"` olur ve nedeni `error` alanına yazılır.

### Etiket ve üstveri kuralları

- Etiket: en fazla 64 karakter, belge başına en fazla 50. Baştaki/sondaki boşluk kırpılır; büyük/küçük harf farkıyla
  tekrar eden etiketlerden ilki kalır (`["İK", "ik"]` → `["İK"]`).
- Üstveri: düz anahtar-değer nesnesi, en fazla 50 anahtar. Anahtar 1–64 karakter; değer metin (en fazla 2000
  karakter), sayı, mantıksal ya da `null`. İç içe nesne ve dizi reddedilir (400).

## URL'den içe aktarma

### `POST /api/documents/url` (JSON)

```json
{"url": "https://example.com/kilavuz", "filename": null, "tags": ["web"], "collection_id": null,
 "metadata": {}, "on_duplicate": "return", "strategy": "markdown"}
```

Yalnızca `url` zorunludur; `filename` verilmezse sayfa başlığından (`<title>`) üretilir. Sayfa istek sırasında
indirilir (hata hemen döner), ana metin ayıklanır, indirilen dosya saklanır ve işleme arka planda başlar.
Cevap **202** ve belge nesnesidir (`source_type: "url"`, `source_url`: son adres).

Kabul edilen içerik türleri: `text/html`, `application/xhtml+xml`, `text/plain`, `text/markdown`, `application/pdf`.
Sınırlar: toplam süre `URL_FETCH_TIMEOUT` (20 sn), açılmış gövde `URL_MAX_MB` (10 MB), en fazla 5 yönlendirme.

İç ağ koruması (SSRF): yalnızca `http`/`https`; adreste kullanıcı adı/parola kabul edilmez; alan adı çözülür ve
çözülen adreslerden herhangi biri herkese açık değilse (`localhost`, `127.0.0.0/8`, `10/8`, `172.16/12`, `192.168/16`,
`169.254/16` dahil `169.254.169.254`, CGNAT, IPv6 yerel adresleri, IPv6 içine gömülü IPv4) istek reddedilir. Bağlantı
denetlenen IP'ye kurulur, yönlendirmelerin her adımı aynı denetimden geçer.

| Kod | Durum | Örnek `detail` |
|---|---|---|
| 400 | engelli ya da geçersiz adres (ilk adreste ya da yönlendirme hedefinde) | `İç ağ adreslerine istek atılamaz.` · `Yalnızca http ve https adresleri kabul edilir.` |
| 404 | `collection_id` yok | |
| 413 | sayfa boyut sınırını aşıyor | `Sayfa 10 MB sınırını aşıyor.` |
| 415 | içerik türü desteklenmiyor | `Desteklenmeyen içerik türü: application/json (…)` |
| 422 | sayfada metin yok | `Sayfada metin bulunamadı (içerik JavaScript ile yükleniyor olabilir).` |
| 502 | indirilemedi (DNS, bağlantı, 4xx/5xx, çok fazla yönlendirme) | `Sayfa indirilemedi: HTTP 404` |
| 504 | süre sınırı aşıldı | `Sayfa süre sınırı içinde indirilemedi.` |

JavaScript çalıştırılmaz: içeriğini tarayıcıda kuran sayfalardan metin çıkmaz.

## Yapıştırılan metin

### `POST /api/documents/text` (JSON)

```json
{"text": "# Not\n\nToplantı perşembe günü.", "title": "Toplantı notu", "format": "markdown", "tags": ["not"]}
```

`text` zorunlu (en fazla 5.000.000 karakter). `format`: `text` (varsayılan, `.txt`) ya da `markdown` (`.md`).
`title` verilmezse metnin ilk satırından üretilir. Diğer alanlar URL gövdesiyle aynıdır. Cevap **202** ve belge
nesnesi (`source_type: "text"`). Metin dosya olarak saklanır; indirilebilir ve yeniden indekslenebilir.
Hatalar: boş metin 400/422, olmayan koleksiyon 404.

## Kopya tespiti

Her yüklemede (dosya, URL, metin) içeriğin SHA-256 özeti alınır. Aynı özetle `processing` ya da `ready` durumunda bir
belge varsa (adı ve koleksiyonu fark etmez):

- `on_duplicate=return` (varsayılan): yeni belge **oluşturulmaz**; cevapta var olan belge `duplicate: true`,
  `duplicate_of: <kimlik>` ile döner. Kod yine 202'dir. İstekteki etiket, koleksiyon ve parçalama ayarları var olan
  belgeye **uygulanmaz**.
- `on_duplicate=allow`: yeni belge oluşturulur (`duplicate: false`).

`failed` belgeler kopya sayılmaz (aynı dosya yeniden yüklenebilir). Dalga 0'da yüklenmiş belgelerin özeti açılışta
doldurulur, yani onlar da yakalanır.

## Parçalama ayarları

Yüklemede (form alanı ya da JSON) ve yeniden indekslemede aynı alanlar kullanılır:

| Alan | Varsayılan | Anlamı |
|---|---|---|
| `strategy` | `recursive` | aşağıya bakın |
| `chunk_size` | `CHUNK_SIZE` (1200) | parça başına en fazla karakter; 100–8000 |
| `chunk_overlap` | `CHUNK_OVERLAP` (200) | komşu parçaların paylaştığı karakter; 0 ile `chunk_size / 2` arası. Yalnızca `chunk_size` verilirse `min(varsayılan, chunk_size / 4)` |
| `contextual` | `false` | bağlamsal parça: embedding'e parça metninin önüne `Belge: <ad>` ve `Başlık: A > B` satırları eklenerek gönderilir. **Saklanan metin (`content`) ve anahtar kelime araması değişmez** |
| `semantic_threshold` | `null` | yalnızca `semantic`: 0–1 arası kosinüs benzerliği eşiği; `null` ise belgenin kendi dağılımının alt %30'u |

| Strateji | Nasıl böler | Örtüşme |
|---|---|---|
| `recursive` | sabit boyut; önce paragraf, sonra satır, cümle, kelime sınırı | son `overlap` karakter, kelime sınırından |
| `markdown` | her başlık (`#`…`######`) yeni parça başlatır; gövdesiz başlık bir sonraki bölüme eklenir; boyutu aşan bölüm kendi içinde `recursive` ile bölünür. Başlığı olmayan metinde `recursive` ile aynıdır | yalnızca bölünen bölümün içinde |
| `sentence` | tam cümleleri `chunk_size` dolana kadar birleştirir. Türkçe kısaltmalar (`Dr.`, `Prof.`, `bkz.`, `örn.`, `A.Ş.`, `T.C.`…), ad baş harfleri ve sıra sayıları (`3. madde`) cümle sonu sayılmaz | toplamı `overlap` karakteri aşmayan son cümleler |
| `semantic` | cümleleri embedding'e çevirir; her sınırın solundaki ve sağındaki ikişer cümlenin benzerliği eşiğin altına düştüğü yerde ya da bir başlıkta böler; `chunk_size` yine üst sınırdır | yok (`overlap` yok sayılır) |

Tüm stratejilerde: parçalar sayfa (slayt, çalışma sayfası) sınırını aşmaz; her parça çıkarılmış metnin kesintisiz
bir aralığıdır ve `heading_path`, `char_start`, `char_end`, `page` taşır. HTML, DOCX, PPTX, XLSX, EPUB ve e-postada
başlıklar metne `#` ile yazıldığı için `markdown` stratejisi ve başlık yolu bu türlerde de çalışır.

`semantic` her cümle için bir embedding çağrısı yapar: uzun belgelerde işleme süresi diğer stratejilerin birkaç
katıdır (`chunking` aşamasında `stage_detail`: `48/210 cümle`).

## Yeniden indeksleme

Belge, saklanan özgün dosyasından yeniden işlenir. Eski parçalar yenileri hazır olana kadar yerinde kalır ve tek
bir veritabanı işleminde değiştirilir: arama hiçbir an boş ya da karışık parça görmez. Yeni parçaların `id`
değerleri yenidir (eski parça kimlikleri geçersiz olur).

### `POST /api/documents/{id}/reindex` (JSON, gövde isteğe bağlı)

```json
{"strategy": "markdown", "chunk_size": 800, "chunk_overlap": 100, "contextual": true}
```

Verilmeyen alanlar **belgenin mevcut ayarından** gelir (ör. yalnızca `{"contextual": true}` göndermek strateji ve
boyutu korur). Cevap **202** ve belge nesnesi (`status: "processing"`, `stage: "queued"`).

Başarısız olursa belge `ready` durumuna döner, eski parçaları ve `chunking` kaydı aynen kalır, neden
`reindex_error` alanına yazılır.

| Kod | Durum |
|---|---|
| 400 | boyutun yarısını aşan örtüşme |
| 404 | belge yok |
| 409 | belge şu anda işleniyor; ya da saklanan dosya diskte yok |
| 422 | alan türü ya da aralığı hatalı |

### `POST /api/documents/reindex` (JSON, toplu)

```json
{"document_ids": ["…", "…"], "strategy": "sentence", "chunk_size": 500, "chunk_overlap": 0}
```

`document_ids` zorunludur (1–200 kimlik). İşlem **yalnızca bu listedeki** belgelere uygulanır; "tümü" ya da
koleksiyon/etiket ile seçim bilerek yoktur (değerlendirme belgeleri yanlışlıkla yeniden parçalanmasın). Cevap **202**:

```json
{"results": [{"document_id": "…", "result": "queued"}, {"document_id": "…", "result": "not_found"}], "queued": 1}
```

`result`: `queued`, `not_found`, `busy` (şu anda işleniyor), `missing_file` (saklanan dosya yok).
Liste boşsa ya da yoksa 422.

## İlerleme ve yeniden deneme

İşleme sırası ve yüzdeleri: `queued` (0) → `extracting` / `ocr` (1–30) → `chunking` (30–40) → `embedding` (40–95)
→ `writing` (95) → `done` (100). Hata olursa `stage: "failed"`.

- Aynı anda en fazla `INGEST_CONCURRENCY` (2) belge işlenir; fazlası `stage: "queued"` ile bekler.
- Taranmış PDF'te OCR sayfa sayfa ilerler: `stage: "ocr"`, `stage_detail: "OCR: sayfa 7/40"`.
- Arayüz `GET /api/documents/{id}` (ya da liste) uç noktasını `status` `processing` olduğu sürece yoklar; bir
  saniyede bir yeterlidir (kayıt en sık 0,3 saniyede bir güncellenir).
- Sunucu işleme sırasında kapanırsa belge `failed` olur (`error`: "Sunucu yeniden başlatıldığı için işlem yarıda
  kaldı…"); çöken bir süreçte bu, yaşam işareti 90 saniye eskiyince yapılır.

### `POST /api/documents/{id}/retry`

Başarısız belgeyi yüklendiği ayarlarla, saklanan dosyadan yeniden işler. Gövde yok. Cevap **202** ve belge nesnesi
(`status: "processing"`).

| Kod | Durum |
|---|---|
| 404 | belge yok |
| 409 | belge `failed` değil (yeni ayar denemek için `reindex` kullanın); ya da saklanan dosya yok |

## Tek belge

### `GET /api/documents/{id}`

Belge nesnesi. 404: belge yok.

### `PATCH /api/documents/{id}` (JSON)

```json
{"filename": "Yeni ad.pdf", "tags": ["İK"], "metadata": {"yıl": 2026}, "collection_id": "…"}
```

Yalnızca gönderilen alanlar değişir. `tags` ve `metadata` **bütünüyle** yenisiyle değiştirilir (birleştirilmez;
etiketleri silmek için `[]`). Ad değiştirmek saklanan dosyayı ve parçaları etkilemez; arama sonuçlarında yeni ad
görünür. Cevap: güncel belge nesnesi.
Hatalar: 400 (boş ad, geçersiz etiket/üstveri), 404 (belge ya da koleksiyon yok), 422.

### `DELETE /api/documents/{id}`

Belgeyi, parçalarını, çıkarılmış metnini ve saklanan dosyasını siler; işleniyorsa işleme iptal edilir. **204**. 404: belge yok.

### `GET /api/documents/{id}/text`

Belgenin çıkarılmış tam metni. Parçaların `char_start` / `char_end` değerleri bu metne göredir:
`content == text[char_start:char_end]`.

```json
{
  "document_id": "…", "filename": "server-maintenance.pdf", "char_count": 1204, "token_estimate": 301,
  "text": "Server Maintenance Handbook\n…",
  "pages": [{"page": 1, "char_start": 0, "char_end": 612}, {"page": 2, "char_start": 614, "char_end": 1204}]
}
```

Sayfalar metinde `\n\n` ile birleşiktir; `pages` her sayfanın aralığını verir (`page` sayfasız türlerde `null`).
Dalga 0'da işlenmiş belgelerde metin ilk istekte dosyadan çıkarılıp saklanır (taranmış PDF'te bu istek OCR süresi
kadar sürebilir); o belgelerin parçalarında `char_start` / `char_end` `null`'dır, parça metni tam metinde aranarak
bulunabilir. Hatalar: 404 (belge yok ya da metin yok), 409 (belge henüz işleniyor).

### `GET /api/documents/{id}/file`

Saklanan özgün dosya (`Content-Disposition: attachment; filename="<belge adı>"`). URL kaynağında indirilen sayfa
(HTML, UTF-8), metin kaynağında yapıştırılan metin. 404: belge ya da dosya yok.

### `GET /api/documents/{id}/stats`

```json
{
  "document_id": "…", "filename": "xr-3100-datasheet.md", "status": "ready", "chunking": null,
  "page_count": 1, "chunk_count": 3,
  "char_count": 2379, "token_estimate": 595,
  "chunk_char_count": 2766, "chunk_token_estimate": 692, "overlap_ratio": 0.163,
  "chunk_length": {"min": 601, "max": 1193, "mean": 922.0, "median": 972, "p90": 1193},
  "histogram": [{"from": 0, "to": 149, "count": 0}, {"from": 600, "to": 749, "count": 1}]
}
```

- `chunk_length`: parça uzunluklarının (karakter) dağılımı; parça yoksa `null`.
- `histogram`: eşit genişlikte (50'nin katı), 0'dan en uzun parçaya kadar kesintisiz kovalar; boş kovalar da gelir.
- `chunk_char_count`: parçaların toplam uzunluğu; örtüşme yüzünden `char_count` değerinden büyük olabilir.
  `overlap_ratio = chunk_char_count / char_count - 1` (`char_count` bilinmiyorsa `null`).
- Token sayıları yaklaşıktır (`karakter / 4`); gerçek tokenizer çalıştırılmaz.

## Parçalar

Parça nesnesi (embedding dönmez):

```json
{
  "id": 412, "document_id": "…", "idx": 1, "page": null,
  "content": "## İzin Süreleri\n\nŞirkette bir yılını dolduran…",
  "heading_path": ["Yıllık İzin Politikası", "İzin Süreleri"],
  "char_start": 244, "char_end": 614, "char_count": 370, "token_estimate": 93,
  "metadata": {}
}
```

`idx` belge içindeki sıra (0'dan). `heading_path` parçanın başladığı yerde geçerli başlıklar, dıştan içe; başlık
yoksa `[]`. `char_start` / `char_end`, `GET /api/documents/{id}/text` metnindeki aralıktır (dalga 0 parçalarında `null`).

### `GET /api/documents/{id}/chunks`

| Sorgu parametresi | Varsayılan | Anlamı |
|---|---|---|
| `limit` | 20 | 1–200 |
| `offset` | 0 | |
| `page` | | yalnızca bu sayfanın (slayt, çalışma sayfası) parçaları |
| `q` | | parça metninde geçen ifade (büyük/küçük harf ayırmaz) |

```json
{"items": [parça, …], "total": 6, "limit": 20, "offset": 0,
 "document": {"id": "…", "filename": "izin-politikasi.md", "status": "ready"}}
```

Belge yeniden indekslenirken eski parçalar dönmeye devam eder. 404: belge yok.

### `GET /api/chunks/{chunk_id}?neighbors=1`

Kaynak görüntüleyici için: parça ve aynı belgedeki önceki/sonraki `neighbors` (0–10, varsayılan 1) parça.
`chunk_id`, arama sonuçlarındaki ve sohbet kaynaklarındaki `id` / `chunk_id` değeridir.

```json
{"chunk": parça, "previous": [parça], "next": [parça],
 "document": {"id": "…", "filename": "…", "status": "ready", "chunk_count": 6}}
```

`previous` ve `next` belge sırasındadır; ilk parçada `previous`, son parçada `next` boş listedir.
404: parça yok (belge yeniden indekslendiyse eski kimlikler de 404 verir).

## Koleksiyonlar

Bir belge tek bir koleksiyondadır. Varsayılan koleksiyon (`is_default: true`, sabit kimlik
`00000000-0000-0000-0000-000000000001`) koleksiyon seçilmeden yüklenen ve dalga 0'dan kalan belgeleri içerir;
yeniden adlandırılabilir, silinemez.

Koleksiyon nesnesi:

```json
{"id": "…", "name": "Sözleşmeler", "description": "", "is_default": false,
 "created_at": "2026-12-26T09:10:00+00:00", "document_count": 4, "chunk_count": 57}
```

| Uç nokta | Gövde / parametre | Cevap |
|---|---|---|
| `GET /api/collections` | | koleksiyon listesi; önce varsayılan, sonra ada göre |
| `POST /api/collections` | `{"name": "…", "description": "…"}` (`name` 1–100 karakter) | **201**, koleksiyon |
| `GET /api/collections/{id}` | | koleksiyon |
| `PATCH /api/collections/{id}` | `{"name": "…", "description": "…"}` (ikisi de isteğe bağlı) | koleksiyon |
| `POST /api/collections/{id}/documents` | `{"document_ids": ["…"]}` (1–1000) | `{"moved": 2, "missing": ["…"]}` |
| `DELETE /api/collections/{id}` | `?documents=move\|delete`, `&target_collection_id=…` | aşağıya bakın |

- Ad büyük/küçük harf ayırmadan tekildir: aynı adla oluşturma ya da yeniden adlandırma **409**.
- Belge taşıma: belgeler bu koleksiyona alınır (eskisinden çıkar). Bulunamayan kimlikler `missing` içinde döner,
  diğerleri yine taşınır. Varsayılana geri almak için varsayılan koleksiyonun kimliği kullanılır. Tek belge için
  `PATCH /api/documents/{id}` ile `collection_id` göndermek de aynıdır.
- Koleksiyondaki belgeleri listelemek: `GET /api/documents?collection_id=…`.

### Silme

`DELETE /api/collections/{id}?documents=move&target_collection_id=…`

Koleksiyonda belge varsa belgelere ne olacağı **açıkça** seçilmelidir:

| `documents` | Sonuç |
|---|---|
| verilmedi | koleksiyon boşsa silinir; doluysa **409** (`Koleksiyonda 4 belge var. Belgelere ne olacağını seçin: …`) |
| `move` | belgeler `target_collection_id` koleksiyonuna, verilmezse varsayılana taşınır |
| `delete` | belgeler parçaları ve dosyalarıyla birlikte **kalıcı olarak** silinir |

Cevap 200: `{"deleted_collection": "…", "documents_moved": 4, "documents_deleted": 0}`.
Hatalar: 404 (koleksiyon ya da hedef yok), 409 (varsayılan koleksiyon silinemez; dolu koleksiyonda seçim yok),
400 (hedef, silinen koleksiyonun kendisi), 422 (`documents` değeri geçersiz).

### Koleksiyonla arama

Arama ve sohbet belge kimlikleriyle süzer (`document_ids`). Arayüz bir koleksiyonda aramak için ya
`GET /api/documents?collection_id=…` ile kimlikleri alıp gönderir ya da sohbet tarafının sunduğu koleksiyon
seçeneğini kullanır (sohbet API belgesine bakın).

## Diğer modüller için Python yardımcıları

```python
from app.ingest.collections import DEFAULT_COLLECTION_ID, document_ids_for_collection

ids = await document_ids_for_collection(collection_id)                    # list[UUID], yeniden eskiye
ids = await document_ids_for_collection(collection_id, ready_only=True)   # yalnızca işlenmesi bitmiş belgeler
options = RagOptions(document_ids=ids)
```

`collection_id` `UUID` ya da metin olabilir (geçersiz metin `ValueError`). Koleksiyon boşsa **ya da yoksa** boş liste
döner; `RagOptions.document_ids=[]` "sonuç yok" demektir (`None` "tüm belgeler"), yani olmayan bir koleksiyon
yanlışlıkla tüm belgelerde aramaya dönüşmez. Var olup olmadığını ayırt etmek için
`await app.ingest.collections.get_collection(collection_id)` (`None` ise yok).

## Veritabanı (migration `0020_ingestion.sql`)

- `collections (id, name, description, is_default, created_at)`.
- `documents`: `collection_id`, `content_hash`, `source_type`, `source_url`, `file_type`, `tags text[]`,
  `metadata jsonb`, `chunking jsonb`, `stage`, `progress`, `stage_detail`, `heartbeat_at`, `char_count`,
  `reindex_error`, `processed_at`, `updated_at` eklendi.
- `chunks`: `heading_path text[]`, `char_start`, `char_end`, `metadata jsonb` eklendi. Var olan sütunlar
  (`id, document_id, idx, page, content, embedding, tsv`) aynıdır; `chunks` doğruluk kaynağı olmaya devam eder.
- `document_pages (document_id, idx, page, char_start, content)`: çıkarılmış sayfa metinleri.

## Ayarlar (ortam değişkenleri)

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 1200, 200 | ayar verilmeyen yüklemelerin parçalama boyutu ve örtüşmesi |
| `MAX_UPLOAD_MB` | 50 | dosya başına yükleme sınırı |
| `INGEST_CONCURRENCY` | 2 | aynı anda işlenen belge sayısı (süreç başına) |
| `URL_FETCH_TIMEOUT` | 20 | URL indirme için toplam süre (saniye) |
| `URL_MAX_MB` | 10 | URL'den indirilen sayfanın (açılmış) boyut sınırı |
| `OCR_LANGUAGES` | `tur+eng` | Tesseract dilleri |

`CHUNK_SIZE` ve `CHUNK_OVERLAP` dışındakiler `docker-compose.yml` içinde `backend` servisine aktarılmaz;
değiştirmek için servisin `environment` bölümüne eklenmelidir.
