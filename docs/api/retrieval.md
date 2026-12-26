# Arama API'si

Bu belge arama alanının uç noktalarını anlatır: arama (cevap üretmeden), arama yapılandırması, vektör depolarının durumu ve Qdrant eşitlemesi. Taban adres `http://localhost:8000`. Kimlik doğrulama yoktur, gövdeler JSON'dur. Hata cevapları FastAPI biçimindedir (`{"detail": "..."}`); doğrulama hataları 422 döner.

Aynı arama seçenekleri sohbette de geçerlidir: `POST /api/chat` gövdesindeki `options` nesnesi (`RagOptions`) aşağıdaki [seçenekler](#arama-seçenekleri) tablosundaki alanları alır.

| Yol | Ne yapar |
|---|---|
| `POST /api/search` | Arama yapar, parça listesini döndürür. |
| `POST /api/search/detail` | Aynı arama; üretilen sorgular, aşama süreleri, reranker ve depo durumu ile. |
| `GET /api/search/config` | Seçilebilir değerler, varsayılanlar, reranker ve Qdrant durumu (ayar ekranı için). |
| `GET /api/vector-stores` | Her deponun kayıt sayısı, indeks parametreleri ve eşitleme durumu. |
| `POST /api/vector-stores/qdrant/sync` | Qdrant'ı şimdi eşitler. |
| `POST /api/vector-stores/qdrant/rebuild` | Qdrant koleksiyonunu silip baştan kurar. |

## Arama seçenekleri

`POST /api/search` ve `/api/search/detail` gövdesinde `query` ile birlikte düz alanlar olarak, `POST /api/chat` içinde `options` nesnesinde verilir. Hepsi isteğe bağlıdır.

| Alan | Tür | Varsayılan | Anlamı |
|---|---|---|---|
| `mode` | `hybrid` \| `vector` \| `keyword` | `hybrid` | Arama modu. |
| `top_k` | 1–50 | `TOP_K` (6) | Dönen parça sayısı. |
| `candidates` | 1–500 | 30 | Her aramadan (her sorgu için vektör ve anahtar kelime ayrı ayrı) alınan aday sayısı. |
| `document_ids` | UUID listesi | yok | Verilirse yalnızca bu belgelerde aranır; boş liste sonuç döndürmez. |
| `vector_weight` | 0–10 | 1.0 | Hibrit birleştirmede vektör listesinin ağırlığı. |
| `keyword_weight` | 0–10 | 0.3 | Hibrit birleştirmede anahtar kelime listesinin ağırlığı. 0: sıra yalnızca vektöre göre. |
| `rrf_k` | 1–1000 | 2 | RRF sabiti. Parçanın puanı = Σ `ağırlık / (rrf_k + listedeki sıra)`. Küçük değer ilk sıraları öne çıkarır. |
| `keyword_ranker` | `ts_rank_cd` \| `bm25` | `ts_rank_cd` | Anahtar kelime adaylarının sıralama formülü. `bm25` nadir terimlere daha çok ağırlık verir. |
| `code_boost` | bool | `true` | `mode=hybrid` iken, en çok 3 kelimelik ve kod benzeri bir kelime (harf + rakam; `RMA-4471`, `MK-XR2040-G`) içeren sorguda anahtar kelime listesinin ağırlığını `max(keyword_weight, 1,5 × vector_weight)` yapar; birebir kod eşleşmesi vektör benzerliğinin önüne geçer. Devreye girdiğinde izde `code_boost: true` görünür. |
| `rerank` | bool | `RERANK` ayarı (`false`) | Aramanın ilk adaylarını cross-encoder ile yeniden sıralar. Servis kapalıysa atlanır. |
| `rerank_candidates` | 1–200 | 20 | Reranker'a verilen aday sayısı. `top_k`'dan küçükse `top_k` kullanılır. |
| `query_expansion` | `none` \| `multi_query` \| `hyde` | `none` | Aramadan önce LLM ile sorgu üretme (aşağıya bakın). |
| `expansion_queries` | 1–6 | 3 | `multi_query` modunda üretilen ek sorgu sayısı. |
| `vector_store` | `pgvector` \| `qdrant` | `VECTOR_STORE` ayarı (`pgvector`) | Vektör adaylarının alındığı depo. Qdrant kapalıysa pgvector'e dönülür. |
| `native_hybrid` | bool | `false` | `mode=hybrid` iken birleştirmeyi deponun kendisi yapar (yalnızca Qdrant: yoğun + seyrek BM25 vektör, sunucuda RRF). `vector_weight`, `keyword_weight`, `rrf_k`, `keyword_ranker` bu durumda kullanılmaz. |
| `ef_search` | 1–10000 | deponun varsayılanı | HNSW arama genişliği (pgvector `hnsw.ef_search`, Qdrant `hnsw_ef`). |
| `model` | metin | `LLM_MODEL` | Sorgu genişletmede (ve sohbette cevapta) kullanılan LLM. |
| `temperature` | 0–2 | 0.2 | Yalnızca sohbette: cevap sıcaklığı. |

Sorgu genişletme modları:

- `multi_query`: LLM soruyu `expansion_queries` farklı biçimde yeniden yazar (biri öteki dilde). Özgün soru ve her biçim ayrı aranır, listeler RRF ile birleştirilir.
- `hyde`: LLM soruya varsayımsal bir cevap paragrafı yazar. Vektör araması özgün sorunun ve bu paragrafın embedding'leriyle, anahtar kelime araması yalnızca özgün soruyla yapılır. `mode=keyword` iken atlanır.

LLM'e ulaşılamazsa arama özgün soruyla sürer; hata `extra.expansion.error` alanına yazılır.

## `POST /api/search`

```json
{"query": "XR-2040 pil ömrü", "top_k": 2, "rerank": true}
```

Yalnızca `query` zorunludur (1–2000 karakter). Cevap, en iyiden kötüye parça listesidir: (bu belgedeki cevap örneklerinde alanlar ve biçim gerçektir; kimlikler, süreler ve bazı puanlar örnek değerlerdir)

```json
[
  {
    "id": 28,
    "content": "# XR-2040 Kablosuz Sıcaklık ve Nem Sensörü ...",
    "page": null,
    "document_id": "5d0c6a0e-...",
    "filename": "xr-2040-teknik-ozellikler.md",
    "score": 0.4333,
    "vector_rank": 1,
    "keyword_rank": 1,
    "vector_score": 0.593,
    "keyword_score": 1.7,
    "rerank_score": 0.976084,
    "rerank_rank": 1
  }
]
```

| Alan | Anlamı |
|---|---|
| `id` | Parça kimliği (`chunks.id`). |
| `score` | Birleştirme (RRF) puanı. Tek listeli modlarda `1 / (rrf_k + sıra)`. |
| `vector_rank`, `vector_score` | Vektör listesindeki sıra ve kosinüs benzerliği; `keyword` modunda `null`. Birden çok sorgu varsa en iyi sıra ve en yüksek puan. |
| `keyword_rank`, `keyword_score` | Anahtar kelime listesindeki sıra ve ham puan (`ts_rank_cd` ya da BM25); `vector` modunda ya da eşleşme yoksa `null`. |
| `rerank_score` | Cross-encoder ilgililik puanı (0–1). Reranker uygulanmadıysa `null`. |
| `rerank_rank` | Reranker sonrası sıra (1'den başlar). Uygulanmadıysa `null`. |

Reranker uygulandığında liste `rerank_score`'a göre sıralıdır; `score` ve `*_rank` alanları aramanın özgün değerlerini korur.

Hatalar: 422 geçersiz alan (`mode`, `vector_store`, `query_expansion`, `keyword_ranker`, sınır dışı sayılar); 503 Ollama'ya ulaşılamıyor ya da embedding modeli yok. Reranker ve Qdrant hataları hata döndürmez (arama onlarsız tamamlanır); ne olduğunu görmek için `/api/search/detail` kullanın.

## `POST /api/search/detail`

Gövde `/api/search` ile aynıdır. Cevap:

```json
{
  "query": "İade süresi kaç gün?",
  "queries": [
    {"kind": "original", "text": "İade süresi kaç gün?", "vector": true, "keyword": true},
    {"kind": "variant", "text": "ürün iade etme süresi", "vector": true, "keyword": true},
    {"kind": "variant", "text": "return period in days", "vector": true, "keyword": true}
  ],
  "options": {"mode": "hybrid", "top_k": 6, "rerank": true, "query_expansion": "multi_query", "vector_store": "qdrant", "...": "..."},
  "timings": {"expand_ms": 612.4, "embed_ms": 38.1, "search_ms": 6.2, "rerank_ms": 74.9, "total_ms": 731.9},
  "extra": {
    "expansion": {"mode": "multi_query", "queries": [{"kind": "variant", "text": "ürün iade etme süresi"}, {"kind": "variant", "text": "return period in days"}]},
    "vector_store": {"requested": "qdrant", "used": "qdrant", "native_hybrid": false, "lists": 6},
    "rerank": {"applied": true, "candidates": 20, "changed": 2}
  },
  "hits": [{"id": 4, "filename": "iade-politikasi.md", "...": "..."}]
}
```

| Alan | Anlamı |
|---|---|
| `queries` | Aramada kullanılan sorgular. `kind`: `original` (soru), `variant` (`multi_query` ürünü), `hyde` (varsayımsal cevap). `vector` / `keyword`: sorgunun hangi aramalarda kullanıldığı. |
| `options` | Çözülmüş seçenekler (varsayılanlar doldurulmuş). |
| `timings` | Aşama süreleri (ms). `expand_ms` yalnızca genişletme açıkken, `embed_ms` `keyword` modu dışında, `rerank_ms` reranker çağrıldığında vardır. |
| `extra.expansion` | `mode`, üretilen `queries`; varsa `error` (LLM hatası) ya da `skipped` (neden atlandığı). Genişletme kapalıyken yoktur. |
| `extra.vector_store` | `requested` (istenen depo), `used` (kullanılan), `native_hybrid`, `lists` (birleştirilen liste sayısı); depo hata verdiyse `error`, istenen özellik desteklenmiyorsa `note`. |
| `extra.rerank` | `applied` (uygulandı mı), `candidates` (reranker'a giden aday sayısı), `changed` (ilk `top_k` içinde sırası değişen parça sayısı); uygulanamadıysa `error`. Reranker kapalıyken yoktur. |
| `hits` | `/api/search` cevabıyla aynı liste. |

Sohbet izlerinde (`GET /api/traces/{id}`) aynı `timings` ve `extra` anahtarları bulunur; parçalara `rerank_score` ve `rerank_rank` da yazılır.

## `GET /api/search/config`

Ayar ekranının ihtiyaç duyduğu her şey tek cevapta:

```json
{
  "defaults": {
    "mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b", "document_ids": null,
    "vector_weight": 1.0, "keyword_weight": 0.3, "rrf_k": 2, "keyword_ranker": "ts_rank_cd",
    "rerank": false, "rerank_candidates": 20, "query_expansion": "none", "expansion_queries": 3,
    "vector_store": "pgvector", "native_hybrid": false, "ef_search": null
  },
  "modes": ["hybrid", "vector", "keyword"],
  "keyword_rankers": ["ts_rank_cd", "bm25"],
  "query_expansions": ["none", "multi_query", "hyde"],
  "vector_stores": [
    {"name": "pgvector", "default": true, "available": true, "supports_native_hybrid": false},
    {"name": "qdrant", "default": false, "available": true, "supports_native_hybrid": true}
  ],
  "reranker": {
    "available": true, "url": "http://reranker:80", "model": "BAAI/bge-reranker-v2-m3", "dtype": "float16",
    "max_input_length": 8192, "max_batch": 32, "enabled_by_default": false
  },
  "limits": {
    "top_k": {"min": 1, "max": 50}, "candidates": {"min": 1, "max": 500}, "vector_weight": {"min": 0, "max": 10},
    "keyword_weight": {"min": 0, "max": 10}, "rrf_k": {"min": 1, "max": 1000},
    "rerank_candidates": {"min": 1, "max": 200}, "expansion_queries": {"min": 1, "max": 6},
    "ef_search": {"min": 1, "max": 10000}
  },
  "embed_model": "bge-m3",
  "embed_dim": 1024
}
```

- `reranker.available` `false` ise cevapta `error` alanı vardır ve `model` gibi alanlar yoktur. Arayüz `rerank` anahtarını yine de gösterebilir; istek hata vermez, yalnızca reranker uygulanmaz.
- `vector_stores[].available` `false` olan depo seçilirse arama pgvector ile yapılır.
- Bu uç nokta hata döndürmez; servis durumlarını her çağrıda yeniden yoklar (kapalı servis için en çok yaklaşık 2 saniye bekler).

## `GET /api/vector-stores`

```json
{
  "default": "pgvector",
  "stores": [
    {
      "name": "pgvector",
      "available": true,
      "count": 30,
      "sync": {"state": "source", "pending": 0},
      "index": {"type": "hnsw", "name": "chunks_embedding_idx", "distance": "cosine", "m": 16, "ef_construction": 64, "ef_search": 40, "size_bytes": 475136}
    },
    {
      "name": "qdrant",
      "available": true,
      "url": "http://qdrant:6333",
      "collection": "ragllm_chunks",
      "collection_exists": true,
      "count": 30,
      "index": {
        "type": "hnsw", "distance": "cosine", "m": 16, "ef_construction": 100, "ef_search": null,
        "full_scan_threshold_kb": 10000, "indexed_vectors_count": 30, "segments_count": 6, "status": "green",
        "sparse": {"name": "sparse", "modifier": "idf", "weights": "bm25"}
      },
      "sync": {
        "state": "ok", "last_sync_at": "2026-12-26T08:34:08+00:00", "last_duration_ms": 19.9,
        "last_upserted": 0, "last_deleted": 0, "total_upserted": 30, "total_deleted": 0, "runs": 4,
        "error": null, "listening": true,
        "pending": {"missing": 0, "stale": 0, "postgres_count": 30},
        "in_sync": true
      }
    }
  ]
}
```

| Alan | Anlamı |
|---|---|
| `count` | Depodaki parça (nokta) sayısı. |
| `index.m`, `index.ef_construction`, `index.ef_search` | HNSW parametreleri. Qdrant'ta `ef_search` `null` ise sorguda verilmedikçe Qdrant'ın varsayılanı kullanılır. |
| `index.full_scan_threshold_kb` | Qdrant: bu boyutun altındaki segmentlerde HNSW kurulmaz, tam tarama yapılır (küçük kümelerde `indexed_vectors_count` bu yüzden 0 olabilir). |
| `sync.state` | pgvector için her zaman `source` (doğruluk kaynağı). Qdrant için: `idle` (henüz denenmedi), `syncing`, `ok`, `unavailable` (Qdrant'a ulaşılamadı), `error`. |
| `sync.pending.missing` | PostgreSQL'de olup Qdrant'a henüz yazılmamış (ya da yerinde güncellenmiş) parça sayısı. |
| `sync.pending.stale` | Qdrant'ta olup PostgreSQL'den silinmiş parça sayısı. |
| `sync.in_sync` | İkisi de 0 ise `true`. |
| `sync.listening` | Bu backend örneği `chunks_changed` bildirimlerini dinliyor mu. |
| `sync.last_*`, `sync.total_*`, `sync.runs` | Bu backend örneğinin yaptığı eşitlemeler (örnek yeniden başlayınca sıfırlanır). |

Qdrant kapalıysa kaydı `{"name": "qdrant", "available": false, "url": "...", "error": "...", "sync": {...}}` biçimindedir; `count`, `index` ve `sync.pending` yoktur. Uç nokta hata döndürmez.

## Qdrant eşitlemesi

PostgreSQL'deki `chunks` tablosu doğruluk kaynağıdır. Backend açılışta ve `chunks` her değiştiğinde (belge yükleme, silme, yeniden indeksleme) Qdrant'ı kendiliğinden eşitler; ayrıca 60 saniyede bir karşılaştırır. Aşağıdaki uç noktalar elle tetiklemek içindir.

### `POST /api/vector-stores/qdrant/sync`

Gövde yoktur. Eksikleri yazar, fazlaları siler:

```json
{"upserted": 3, "deleted": 0, "postgres_count": 33, "rebuilt": false, "collection_created": false, "duration_ms": 41.7}
```

Aynı anda başka bir backend örneği eşitliyorsa `{"skipped": true, "reason": "başka bir örnek eşitliyor"}` döner.

### `POST /api/vector-stores/qdrant/rebuild`

Gövde yoktur. Koleksiyonu siler, yeniden kurar ve tüm parçaları PostgreSQL'den kopyalar (embedding yeniden hesaplanmaz). `QDRANT_HNSW_M` ya da `QDRANT_HNSW_EF_CONSTRUCT` ayarı değiştiğinde ve seyrek vektör formülü değiştiğinde gerekir. Cevap `sync` ile aynı biçimdedir (`"rebuilt": true`). Yeniden kurma sırasında gelen Qdrant aramaları pgvector'e düşer.

İkisi için de: 503 Qdrant'a ulaşılamıyor.

## Arayüz için notlar

- Ayar ekranı `GET /api/search/config` cevabındaki `defaults` ile başlamalı, seçim listelerini `modes`, `keyword_rankers`, `query_expansions`, `vector_stores` alanlarından, sayı sınırlarını `limits` alanından almalıdır.
- `native_hybrid` yalnızca `supports_native_hybrid: true` olan depo seçiliyken ve `mode=hybrid` iken anlamlıdır.
- Sonuç listesinde gösterilebilecek yeni alanlar: `rerank_score`, `rerank_rank`. İz görüntüleyicide: `timings.expand_ms`, `timings.rerank_ms`, `extra.expansion.queries`, `extra.rerank`, `extra.vector_store`.
- Sorgu genişletme her soruya bir LLM çağrısı ekler (ölçülen: `multi_query` yaklaşık 0,6 sn, `hyde` yaklaşık 1,2 sn); arayüzde bunu belirtmek yararlı olur.
