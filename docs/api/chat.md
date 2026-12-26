# Sohbet ve ürün API'si

Bu belge sohbet/ürün alanının tüm uç noktalarını anlatır: sohbet akışı, sohbet işlemleri, çalışma zamanı ayarları, model yönetimi, geri bildirim, istatistikler ve izler. Taban adres `http://localhost:8000`. Kimlik doğrulama yoktur. Gövdeler JSON'dur; zaman damgaları ISO 8601 (UTC).

Hata cevapları FastAPI biçimindedir: `{"detail": "..."}`. Model uç noktalarında `detail` bir nesnedir: `{"message": "...", "code": "..."}`. Doğrulama hataları 422 döner.

İçindekiler: [Sohbet akışı](#sohbet-akışı) · [NDJSON olayları](#ndjson-olayları) · [Seçenek katmanları](#seçenek-katmanları) · [Sohbetler](#sohbetler) · [Ayarlar](#çalışma-zamanı-ayarları) · [Modeller](#modeller) · [Geri bildirim](#geri-bildirim) · [İstatistikler](#istatistikler) · [İzler](#izler)

## Sohbet akışı

Üç uç nokta aynı NDJSON akışını üretir (`Content-Type: application/x-ndjson`, her satır bir JSON nesnesi):

| Yol | Ne yapar |
|---|---|
| `POST /api/chat` | Yeni soru sorar; `conversation_id` yoksa sohbet açar. |
| `POST /api/conversations/{id}/regenerate` | Son cevabı yeniden üretir. |
| `POST /api/conversations/{id}/messages/{message_id}/edit` | Kullanıcı mesajını değiştirir, sonrasını siler, oradan devam eder. |

### `POST /api/chat`

```json
{
  "message": "XR-2040'ın pilleri kaç ay dayanır?",
  "conversation_id": null,
  "options": {"mode": "vector", "top_k": 4, "model": "gemma3:4b"},
  "generation": {"template": "bullets", "followups": true}
}
```

| Alan | Zorunlu | Anlamı |
|---|---|---|
| `message` | evet | 1–4000 karakter. |
| `conversation_id` | hayır | Var olan sohbetin kimliği; `null` ise yeni sohbet açılır. |
| `options` | hayır | Arama seçenekleri (`RagOptions`). Alan listesi: `GET /api/settings/schema`, bölüm `rag`. |
| `generation` | hayır | Cevap üretimi seçenekleri. Alan listesi aşağıda ve şemada, bölüm `generation`. |

Eski biçimdeki istek (`{"message": ..., "conversation_id": null}`) eskisi gibi çalışır ve aynı olay sırasını verir: `meta`, `sources`, `token`..., `done`.

Hatalar: 404 sohbet yok; 422 geçersiz alan (bilinmeyen `options`/`generation` alanı dahil); 400 mesaj yalnızca boşluk. Akış başladıktan sonraki hatalar HTTP koduyla değil `error` olayıyla gelir.

`generation` alanları (hepsi isteğe bağlı):

| Alan | Varsayılan | Anlamı |
|---|---|---|
| `template` | `default` | Sistem istemi şablonu: `default`, `concise` (en fazla iki cümle), `detailed` (ayrıntılı açıklama), `bullets` (madde madde), `quotes` (yalnızca alıntı; `> cümle [n]` satırları), `custom`. |
| `custom_system_prompt` | yok | `template: "custom"` iken kullanılan sistem istemi (en fazla 8000 karakter). Boşsa varsayılan istem. |
| `num_ctx` | `LLM_NUM_CTX` (8192) | Bağlam penceresi (token). Parçalar buna göre kırpılır. |
| `max_tokens` | yok | Cevabın en fazla token sayısı. |
| `top_p`, `seed` | yok | Örnekleme ayarları. |
| `history_messages` | 6 | Modele ve sorgu yeniden yazmaya verilen önceki mesaj sayısı. |
| `summarize_history` | `true` | Pencerenin dışında kalan eski mesajlar LLM ile özetlenir (cevap gönderildikten sonra, arka planda) ve sonraki isteklerde sistem istemine eklenir. |
| `language_reminder` | `true` | Soruya "sorunun dilinde cevap ver" hatırlatması eklenir. |
| `fidelity_reminder` | `true` | Soruya "sayıları ve kodları bağlamdaki gibi aynen aktar" hatırlatması eklenir. |
| `no_answer_mode` | `llm` | `skip`: parça yoksa ya da en iyi vektör benzerliği `min_vector_score` altındaysa LLM çağrılmadan hazır "bulunamadı" cevabı verilir. |
| `min_vector_score` | yok | `skip` modunun eşiği (0–1, kosinüs benzerliği). `keyword` modunda vektör puanı olmadığından yalnızca "hiç parça yok" kuralı işler. |
| `no_answer_text` | yok | Hazır cevabın metni. Boşsa sorunun diline göre Türkçe ya da İngilizce metin. |
| `verify_citations` | `true` | Cevaptaki `[n]` işaretleri ayıklanır. |
| `numeric_check` | `true` | Cevaptaki sayılar ve kodlar parçalarda aranır. |
| `followups` | `false` | Cevaptan sonra takip soruları üretilir (ek LLM çağrısı, `followups` olayı). |
| `followup_count` | 3 | Takip sorusu sayısı (1–5). |

### `POST /api/conversations/{id}/regenerate`

Gövde isteğe bağlıdır: `{"options": {...}, "generation": {...}}` (farklı seçeneklerle yeniden üretmek için).

- Son mesaj asistanınsa onun yerine yazılır: mesajın `id` değeri **değişmez**, eski içerik sürüm olarak saklanır (`GET .../messages/{message_id}/versions`), mesajın `meta.version` değeri bir artar, mesaja verilmiş geri bildirim eski sürümün `meta.feedback` alanına taşınır.
- Son mesaj kullanıcınınsa (önceki üretim hata verdiyse) yalnızca eksik cevap üretilir.
- Yeni cevap boş kalırsa (hata) eski cevap yerinde durur.
- `meta` olayına `regenerated_message_id` eklenir. Hatalar: 404 sohbet yok, 409 sohbette mesaj yok.

### `POST /api/conversations/{id}/messages/{message_id}/edit`

```json
{"message": "XR-2040 hangi pillerle çalışır?", "options": null, "generation": null}
```

Kullanıcı mesajının metnini değiştirir, ondan sonraki **tüm mesajları siler** ve yeni metne cevap üretir. Özgün metin mesajın `meta.original_content` alanında kalır (`meta.edited: true`). Sohbetin başlığı ilk mesajdan kendiliğinden türetilmişse yeni metne uyarlanır. `meta` olayına `edited: true` ve `removed_messages` eklenir. Hatalar: 404 sohbet ya da mesaj yok, 409 mesaj asistan mesajı.

## NDJSON olayları

Sıra: `meta` → `sources` → (`queue`) → `token`... → (`followups`) → (`error`) → (`title`) → `done`. Parantez içindekiler yalnızca ilgili durumda gelir. Arayüz tanımadığı olay türünü yok saymalıdır.

| Olay | Ne zaman | Alanlar |
|---|---|---|
| `meta` | Her zaman, ilk satır (iz yeniden çalıştırmada yok) | `conversation_id`, `user_message_id`; yeniden üretmede `regenerated_message_id`; düzenlemede `edited`, `removed_messages` |
| `sources` | Arama bitince | `sources[]`, `query` (aramada kullanılan, gerekirse yeniden yazılmış sorgu) |
| `queue` | Eşzamanlı üretim sınırı doluysa, ilk `token`'dan önce | `position` (sıradaki yeri, 1'den başlar), `active`, `waiting`, `limit` |
| `token` | Cevap üretilirken, çok kez | `text` |
| `followups` | `generation.followups` açıksa, cevap bitince | `questions[]` |
| `error` | Hata olursa | `message`, `code` |
| `title` | Sunucu ayarı `auto_title` açıksa, yeni sohbetin ilk cevabından sonra | `title` |
| `done` | Her zaman, son satır | aşağıda |

`sources[]` öğesi: `n` (cevaptaki `[n]`), `document_id`, `filename`, `page`, `snippet` (ilk 400 karakter), `score`, `chunk_id`. Listede yalnızca modele verilen parçalar vardır (bağlam bütçesine sığmayanlar yoktur).

`done` alanları:

| Alan | Anlamı |
|---|---|
| `trace_id` | İsteğin iz kimliği (`GET /api/traces/{id}`); iz kaydedilemediyse `null`. |
| `message_id` | Kaydedilen asistan mesajı; cevap boşsa `null`. |
| `used_sources` | Cevapta gerçekten atıf yapılan kaynak numaraları, ör. `[1, 3]`. |
| `invalid_citations` | Cevapta geçen ama kaynak listesinde olmayan numaralar, ör. `[7]`. |
| `warnings` | `[{type, value, message}]`. Türler: `invalid_citation`, `unsupported_number` (sayı parçalarda geçmiyor), `unsupported_code` (kod parçalarda geçmiyor). Cevap metni değiştirilmez. |
| `no_answer` | Cevap "bulunamadı" mı: LLM atlandı ya da model kaynak göstermeden "bu bilgi belgelerde yok" dedi (kalıp eşleşmesi; yaklaşık). |
| `interrupted` | `null`, `"timeout"` ya da `"error"` (yarım cevap kaydedildi). İstemci koparsa `done` gönderilmez; kayıtlı mesajda `"client_disconnected"` olur. |
| `usage` | `prompt_tokens`, `completion_tokens`, `done_reason` (Ollama'nın sayaçları; LLM atlandıysa boş). |
| `context` | `hits_total`, `hits_used`, `dropped` (bütçeye sığmayan kaynak numaraları), `truncated`, `summary_used`. |

`error.code` değerleri:

| Kod | Anlamı |
|---|---|
| `model_not_found` | İstenen model Ollama'da indirilmemiş. |
| `ollama_unreachable` | Ollama servisine bağlanılamadı. |
| `timeout` | Üretim `generation_timeout_s` süresini aştı; o ana kadarki metin kaydedildi. |
| `ollama_error` | Ollama başka bir hata döndürdü. |
| `internal_error` | Beklenmeyen sunucu hatası. |

Örnek akış (kısaltılmış):

```
{"type": "meta", "conversation_id": "0106b570-…", "user_message_id": 79}
{"type": "sources", "sources": [{"n": 1, "document_id": "e7539a55-…", "filename": "xr-2040-teknik-ozellikler.md", "page": null, "snippet": "# XR-2040 …", "score": 0.4333, "chunk_id": 49}], "query": "XR-2040'ın pilleri kaç ay dayanır?"}
{"type": "token", "text": "XR"}
{"type": "token", "text": "-2040"}
{"type": "done", "trace_id": "15890521-…", "message_id": 80, "used_sources": [1], "invalid_citations": [], "warnings": [], "no_answer": false, "interrupted": null, "usage": {"prompt_tokens": 1901, "completion_tokens": 47, "done_reason": "stop"}, "context": {"hits_total": 6, "hits_used": 6, "dropped": [], "truncated": [], "summary_used": false}}
```

Davranış notları:

- **Bağlantı kesilirse** üretim durur ve o ana kadarki cevap `meta.interrupted: "client_disconnected"` ile kaydedilir; iz de kaydedilir.
- **Sayısal denetim** yalnızca "bu değer parçalarda ya da soruda hiç geçiyor mu" sorusuna bakar. Doğru sayının yanlış şeye atfedilmesini (14 ay yerine 4 ay) yakalayamaz. Ondalık ve binlik ayırıcı farkları (`1.200` = `1200`, `0,3` = `0.3`) ve bağlamda yazıyla geçen küçük sayılar (`iki` = `2`) eşit sayılır.
- **Bağlam bütçesi** tahminidir (3 karakter ≈ 1 token). Sığmayan parçalar sondan atılır; izin `hits` alanında aramanın bulduğu tüm parçalar durur, `extra.generation.context` modele verilenleri gösterir.

## Seçenek katmanları

Bir istekte geçerli değer şu sırayla belirlenir; sonraki öncekini ezer:

1. modelin varsayılanı
2. `.env` (`TOP_K`, `LLM_MODEL`, `LLM_NUM_CTX`)
3. çalışma zamanı ayarı (`PUT /api/settings`)
4. sohbetin kalıcı seçenekleri (`PATCH /api/conversations/{id}`)
5. istekteki `options` ve `generation`

İstekte yalnızca açıkça verilen alanlar ezer. `server` bölümü (eşzamanlılık sınırı, zaman aşımı, otomatik başlık) istekle değiştirilemez.

## Sohbetler

### `GET /api/conversations`

Sabitlenenler önce, sonra son güncellenen. Arşivlenenler varsayılan olarak **gizlidir**.

| Parametre | Varsayılan | Anlamı |
|---|---|---|
| `limit` | yok | 1–200. Verilmezse cevap düz listedir (eski biçim); verilirse `{items, total, limit, offset}`. |
| `offset` | 0 | |
| `archived` | `false` | `false`, `true` (yalnızca arşiv) ya da `all`. |
| `pinned` | yok | `true`/`false` ile süzer. |
| `q` | yok | Başlıkta arar. |

Öğe: `id`, `title`, `created_at`, `updated_at`, `pinned`, `archived`, `message_count`.

### `GET /api/conversations/search?q=...`

Başlıklarda ve mesaj metinlerinde büyük/küçük harf ayırmadan arar (`q` en az 2 karakter; `limit`, `offset`, `archived` varsayılan `all`).

```json
{
  "items": [{
    "id": "…", "title": "Smoke: pil sohbeti", "created_at": "…", "updated_at": "…",
    "pinned": true, "archived": false, "title_match": false, "match_count": 1,
    "matches": [{"message_id": 131, "role": "user", "snippet": "XR-2040 hangi pillerle çalışır?", "created_at": "…"}]
  }],
  "total": 1, "limit": 20, "offset": 0, "q": "hangi pillerle"
}
```

Sohbet başına en çok 3 eşleşme döner; `match_count` toplam eşleşen mesaj sayısıdır.

### `GET /api/conversations/{id}`

`id`, `title`, `created_at`, `updated_at`, `pinned`, `archived`, `options`, `has_summary`, `messages[]`.

Mesaj: `id`, `role`, `content`, `sources`, `created_at`, `meta`, `feedback`.

- Asistan mesajında `sources[]` öğelerine `used` (cevapta atıf yapıldı mı) eklenir.
- `meta` (asistan): `trace_id`, `model`, `template`, `used_sources`, `invalid_citations`, `warnings`, `no_answer`, `interrupted`, `followups`, `version` (yeniden üretildiyse 2+). Bu sürümden önce kaydedilmiş mesajlarda `meta` boş nesnedir.
- `meta` (kullanıcı): düzenlendiyse `edited`, `original_content`.
- `feedback`: `{rating: "up"|"down", reason, comment, updated_at}` ya da `null`.

### `PATCH /api/conversations/{id}`

Yalnızca verilen alanlar değişir.

```json
{
  "title": "Pil ömrü",
  "pinned": true,
  "archived": false,
  "options": {"document_ids": ["e7539a55-…"], "top_k": 3},
  "generation": {"template": "concise"},
  "collection_ids": ["00000000-0000-0000-0000-000000000001"]
}
```

- `options` (`RagOptions` alt kümesi) ve `generation` sohbetin kalıcı seçenekleridir. `null` vermek temizler.
- `collection_ids`: "yalnızca şu koleksiyonlarda ara". Her istekte belge işleme tarafının `document_ids_for_collection` fonksiyonuyla belge listesine çevrilir ve `options.document_ids` ile birleştirilir. Boş ya da var olmayan koleksiyon sonuçsuz arama demektir. İstekte `options.document_ids` verilirse o geçerli olur.
- Cevap: liste öğesi alanları + `options`. Ad, sabitleme ve seçenek değişikliği `updated_at` değerini değiştirmez.
- Hatalar: 404; 422 geçersiz seçenek ya da geçersiz koleksiyon kimliği.

### `POST /api/conversations/{id}/title`

İlk kullanıcı mesajından LLM ile kısa başlık üretir ve kaydeder. Cevap: `{id, title, generated, model}`. `generated: false` ise model kullanılabilir bir başlık vermemiştir ve başlık ilk mesajdan kesilmiştir. Hatalar: 404, 409 (sohbette mesaj yok).

### `GET /api/conversations/{id}/messages/{message_id}/versions`

```json
{"message_id": 80, "current_version": 2, "versions": [
  {"version": 1, "content": "…", "sources": [...], "meta": {...}, "created_at": "…", "replaced_at": "…"}
]}
```

### `GET /api/conversations/{id}/export?format=markdown|json&download=true`

- `markdown` (varsayılan, `text/markdown`): başlık, her mesaj bir bölüm, asistan mesajlarının altında kaynak listesi (`[1] dosya, sayfa 3 (atıf yapıldı): "alıntı…"`), uyarılar, yarıda kesilme notu ve geri bildirim.
- `json`: `{format: "ragllm.conversation", version: 1, exported_at, conversation: {...}, messages: [{id, role, content, created_at, sources, meta, feedback}]}`.
- `download=true` ise `Content-Disposition: attachment` eklenir.

### `DELETE /api/conversations/{id}`

204. Mesajlar, sürümler, geri bildirimler ve sohbetin izleri de silinir.

## Çalışma zamanı ayarları

Ayarlar veritabanında durur (`app_settings`) ve yeniden başlatmadan geçerli olur. Yalnızca varsayılandan farklı alanlar saklanır.

### `GET /api/settings`

```json
{
  "rag": {"mode": "hybrid", "top_k": 6, "temperature": 0.2, "model": "gemma3:4b", "...": "..."},
  "generation": {"template": "default", "num_ctx": 8192, "...": "..."},
  "server": {"max_concurrent_generations": 2, "generation_timeout_s": 180, "auto_title": false},
  "overrides": {"rag": {"top_k": 4}, "generation": {}, "server": {}},
  "defaults": {"rag": {...}, "generation": {...}, "server": {...}},
  "updated_at": "2026-12-26T08:40:11Z"
}
```

`rag`/`generation`/`server` geçerli değerlerdir; `overrides` yalnızca kayıtlı alanlar; `defaults` varsayılana dönünce geçerli olacak değerler.

`server` alanları: `max_concurrent_generations` (1–8, varsayılan 2), `generation_timeout_s` (1–3600, varsayılan 180), `auto_title` (varsayılan `false`).

### `PUT /api/settings`

Kısmi güncelleme. Bir alana `null` vermek o alanın kaydını siler.

```json
{"rag": {"top_k": 4, "mode": "vector"}, "generation": {"template": "bullets"}, "server": {"max_concurrent_generations": 1}}
```

Cevap `GET` ile aynıdır. Hatalar (422): bilinmeyen bölüm ya da alan, sınır dışı değer, `rag.model` Ollama'da indirilmemiş ya da embedding modeli.

### `POST /api/settings/reset`

| Gövde | Etki |
|---|---|
| `{}` ya da gövdesiz | Tüm ayarlar varsayılana döner. |
| `{"section": "rag"}` | Yalnızca o bölüm. |
| `{"section": "generation", "keys": ["template"]}` | Bölümün seçilen alanları. |

### `GET /api/settings/schema`

Arayüz formu bundan üretilir. `RagOptions`'a eklenen her alan kendiliğinden görünür.

```json
{"sections": [{
  "name": "rag", "title": "Arama", "request_field": "options",
  "fields": [
    {"name": "mode", "type": "string", "nullable": false, "default": "hybrid",
     "description": "Arama modu: …", "enum": ["hybrid", "vector", "keyword"]},
    {"name": "top_k", "type": "integer", "nullable": true, "default": 6, "description": "…", "minimum": 1, "maximum": 50},
    {"name": "model", "type": "string", "nullable": true, "default": "gemma3:4b", "description": "…", "widget": "model"}
  ]
}]}
```

Alan anahtarları: `name`, `type` (`string`, `integer`, `number`, `boolean`, `array`), `nullable`, `default` (`.env` değeri dahil), `description`; varsa `enum`, `enum_labels`, `minimum`, `maximum`, `exclusive_minimum`, `min_length`, `max_length`, `format`, `items`, `widget` (`model`: sohbet modeli seçici, `documents`: belge seçici, `textarea`). `request_field`, bölümün istek gövdesinde hangi alanla ezildiğini söyler (`server` için `null`).

### `GET /api/settings/templates`

Hazır şablonlar: `[{name, title, description, prompt, reminder}]`. `reminder` soruya bitişik yinelenen biçim hatırlatmasıdır. `custom` için `prompt` `null`dır.

## Modeller

### `GET /api/models?kind=chat|embedding`

```json
{
  "models": [{
    "name": "gemma3:4b", "kind": "chat", "size_bytes": 3350272403, "family": "gemma3",
    "parameter_size": "3.9B", "quantization": "Q4_K_M", "context_length": 131072,
    "embedding_length": 2560, "capabilities": ["completion", "vision"], "modified_at": "…",
    "digest": "68ceab7e468a", "loaded": true, "vram_bytes": 3012345678, "vram_estimated": false,
    "loaded_context_length": 8192, "expires_at": "…", "fits_gpu": true,
    "is_default_chat": true, "is_embedding_model": false, "selectable": true
  }],
  "chat": ["gemma3:4b"],
  "embedding": ["bge-m3:latest"],
  "defaults": {"chat_model": "gemma3:4b", "chat_model_source": "env", "env_chat_model": "gemma3:4b",
               "embedding_model": "bge-m3", "embedding_dim": 1024, "embedding_locked": true,
               "embedding_locked_reason": "Embedding modeli bu uç noktadan değiştirilemez. …"},
  "gpu_vram_bytes": 12884901888,
  "loaded_vram_bytes": 3676345943,
  "generation_queue": {"active": 0, "waiting": 0, "limit": 2}
}
```

- `kind`: Ollama'nın yetenek listesinden (`embedding` / `completion`).
- `vram_bytes`: model bellekteyse Ollama'nın bildirdiği değer; değilse dosya boyutunun 1,2 katı (`vram_estimated: true`). `fits_gpu` bunu `GPU_VRAM_GB` (varsayılan 12) ile karşılaştırır.
- `selectable`: sohbet için seçilebilir mi (`options.model` ya da varsayılan).
- Hata: 503 `{message, code: "ollama_unreachable"}`.

### `GET /api/models/default`, `PUT /api/models/default`, `DELETE /api/models/default`

`PUT` gövdesi: `{"chat_model": "gemma3:12b", "force": false}`. Varsayılan sohbet modelini seçer (çalışma zamanı ayarı `rag.model`). `DELETE` `LLM_MODEL` değerine döndürür. Üçü de `defaults` nesnesini döndürür.

| Durum | Cevap |
|---|---|
| `embedding_model` verildi ve bugünkünden farklı | 409 `embedding_model_locked`; `message` nedeni açıklar (vektör boyutu şemaya yazılı, vektörler karşılaştırılamaz, yeniden embedding gerekir). |
| Model indirilmemiş | 404 `model_not_found` |
| Model embedding modeli | 409 `not_a_chat_model` |
| Tahmini VRAM karttan büyük ve `force` yok | 409 `model_too_large` |

Sohbet modeli istek bazında `options.model` ile seçilir.

### `POST /api/models/pull`

Gövde: `{"name": "gemma3:270m"}`. NDJSON akışı:

```
{"type": "progress", "status": "pulling manifest", "digest": null, "total": null, "completed": null, "percent": null}
{"type": "progress", "status": "pulling 735af2139dc6", "digest": "sha256:735af…", "total": 291549920, "completed": 46137344, "percent": 15.8}
{"type": "done", "model": "gemma3:270m", "info": {…model nesnesi…}}
```

Hata olursa son satır `{"type": "error", "message": "...", "code": "model_not_found" | "ollama_unreachable" | "ollama_error"}`. İlerleme satırları durum ya da tam yüzde değiştiğinde gönderilir. Bağlantı kesilirse indirme durur; aynı istek kaldığı yerden sürdürür.

### `DELETE /api/models/{name}`

Cevap: `{"deleted": "gemma3:270m", "freed_bytes": 291554930}`. Hatalar: 409 `embedding_model_locked` (embedding modeli silinemez), 409 `default_model_in_use` (varsayılan sohbet modeli ve `LLM_MODEL`), 404 `model_not_found`, 503.

## Geri bildirim

### `PUT /api/messages/{message_id}/feedback`

```json
{"rating": "down", "reason": "wrong_info", "comment": "14 ay olmalıydı"}
```

`rating`: `up` ya da `down`. `reason` (isteğe bağlı): `wrong_info` (yanlış bilgi), `incomplete` (eksik), `wrong_source` (kaynak yanlış), `irrelevant` (alakasız), `other`. `comment` en fazla 2000 karakter. Mesaj başına tek kayıt vardır; yeniden gönderim günceller. Kayıt, cevabı üreten ize bağlanır (`trace_id`).

Cevap: `{id, message_id, trace_id, rating, reason, comment, created_at, updated_at}`. Hatalar: 404 mesaj yok, 409 kullanıcı mesajı, 422 geçersiz neden.

`GET /api/messages/{message_id}/feedback` kaydı döndürür (yoksa 404). `DELETE` siler (204). `GET /api/feedback/reasons` neden etiketlerini ve Türkçe adlarını verir: `[{value, label}]`.

### `GET /api/feedback?rating=down&reason=&limit=20&offset=0`

`rating`: `down` (varsayılan), `up` ya da `all`. Yeniden eskiye.

```json
{"items": [{
  "id": 3, "rating": "down", "reason": "wrong_info", "comment": "14 ay olmalıydı",
  "created_at": "…", "updated_at": "…", "message_id": 80, "conversation_id": "…", "trace_id": "…",
  "question": "XR-2040'ın pilleri kaç ay dayanır?", "search_query": "XR-2040'ın pilleri kaç ay dayanır?",
  "answer": "…", "model": "gemma3:4b", "options": {…}, "warnings": [],
  "chunks": [{"n": 1, "chunk_id": 49, "document_id": "…", "filename": "xr-2040-teknik-ozellikler.md",
              "page": null, "score": 0.4333, "used": true, "content": "parçanın tam metni"}]
}], "total": 1, "limit": 20, "offset": 0}
```

`chunks` modele verilen parçalardır; parça silinmişse `content` kayıtlı alıntıya (ilk 400 karakter) düşer.

### `GET /api/feedback/export?rating=down&reason=`

Değerlendirme veri kümesi biçiminde JSONL dosyası (`Content-Disposition: attachment`). Satır:

```json
{"question": "…", "expected_file": "xr-2040-teknik-ozellikler.md", "expected_file_verified": false,
 "answer": "…", "rating": "down", "reason": "wrong_info", "comment": "…",
 "retrieved_files": ["…"], "contexts": ["…"], "model": "gemma3:4b",
 "trace_id": "…", "message_id": 80, "feedback_at": "…"}
```

`question` ve `expected_file`, `eval/questions.jsonl` ile aynı anahtarlardır. `expected_file` **doğrulanmamış bir adaydır**: cevabın atıf yaptığı ilk kaynağın (yoksa en üstteki parçanın) dosyası. `wrong_source` ve `irrelevant` nedenlerinde `null` bırakılır. Kümeye eklemeden önce elle doğrulanmalıdır.

## İstatistikler

### `GET /api/stats?days=30&top=10`

`days` (1–365) dönemli bölümleri sınırlar; `counts` her zaman tüm veriyi sayar.

| Alan | İçerik |
|---|---|
| `counts` | `documents`, `documents_ready`, `chunks`, `conversations`, `conversations_archived`, `messages`, `user_messages`, `assistant_messages`, `traces`, `feedback` |
| `questions_per_day` | `[{date, questions, errors}]`, her gün için bir satır (soru olmayan günler 0) |
| `latency_ms` | Aşama başına `{p50, p95, avg, count}`. Anahtarlar izdeki sürelerden gelir: `rewrite`, `embed`, `search`, `first_token`, `llm`, `total`, `queue`, `followups` ve arama tarafının eklediği aşamalar. Hatalı izler katılmaz. |
| `models` | `[{model, requests, errors, p50_total_ms, p95_total_ms, prompt_tokens, completion_tokens, last_used_at}]` |
| `answers` | `total`, `answered`, `errors`, `no_answer`, `llm_skipped`, `interrupted`, `with_warnings`, `with_invalid_citations`, `checked`, `error_rate`, `interrupted_rate` |
| `no_answer` | `{count, answered, rate}` |
| `feedback` | `up`, `down`, `rated`, `answers`, `rate` (geri bildirim verilen cevap oranı), `satisfaction` (beğeni / verilen), `down_reasons[]` |
| `top_documents` | `[{document_id, filename, citations, retrieved, answers}]`; `citations` cevapta atıf yapılan, `retrieved` modele verilen parça sayısı |
| `generation_queue` | `{active, waiting, limit}` |

İz yeniden çalıştırmaları (replay) kullanım istatistiklerine katılmaz. Kaynak doğrulama eklenmeden önce kaydedilmiş mesajlarda `used` alanı olmadığından `citations` bu mesajlar için 0 sayılır.

## İzler

### `GET /api/traces`

Cevap biçimi değişmedi: `{items, total, limit, offset}`. Öğeye eklenen alanlar: `feedback` (`up`/`down`/`null`), `no_answer`, `interrupted`, `warning_count`, `replay_of`.

| Parametre | Anlamı |
|---|---|
| `limit` (1–100, varsayılan 20), `offset` | Sayfalama |
| `conversation_id` | Sohbete göre |
| `date_from`, `date_to` | ISO 8601 zaman damgası (dahil) |
| `model` | Tam model adı |
| `has_error` | `true` / `false` |
| `feedback` | `up`, `down`, `any`, `none` |
| `min_total_ms`, `max_total_ms` | Toplam süre eşiği |
| `no_answer` | `true` / `false` |
| `q` | Soru metninde arar |

`GET /api/traces/models` izlerde geçen model adlarını verir: `[{model, count}]`.

### `GET /api/traces/{id}`

Önceki alanlara `feedback` (`{rating, reason, comment, updated_at}` ya da `null`) eklendi. `extra.generation` cevap üretiminin kaydıdır: `options`, `context` (`num_ctx`, `available_tokens`, `context_tokens`, `hits_total`, `hits_used`, `dropped`, `truncated`, `history_messages`, `history_dropped`, `summary_used`), `used_sources`, `invalid_citations`, `warnings`, `no_answer`, `llm_skipped` (`no_hits` / `below_threshold`), `interrupted`, `error_code`, `followups`, `usage`, `answer_chars`. Yeni süreler: `queue_ms`, `followups_ms`.

### `POST /api/traces/{id}/replay`

```json
{"options": {"mode": "keyword", "top_k": 2}, "generation": {"template": "concise"}, "stream": false}
```

İzin sorusunu yeniden çalıştırır. Taban, izin o andaki çözülmüş seçenekleridir (bugünkü ayarlar değil); `options` ve `generation` bunların üstüne yazılır. Sohbete mesaj eklenmez; yeni bir iz kaydedilir (`extra.replay_of`, `conversation_id: null`). Sohbet geçmişi yeniden verilmez: takip sorularında özgün soru yerine izdeki yeniden yazılmış arama sorgusu sorulur.

- `stream: false` (varsayılan): tek JSON: `replay_of`, `answer`, `query`, `sources` (`used` ile), `trace_id`, `message_id` (`null`), `model`, `options`, `timings`, `followups`, `error` (`{message, code}` ya da `null`) ve `done` olayının alanları.
- `stream: true`: sohbetle aynı NDJSON akışı, `meta` olayı olmadan.

### `DELETE /api/traces/{id}`

Tek izi siler (204; yoksa 404). Sohbete bağlı olmayan replay izlerini temizlemek için.
