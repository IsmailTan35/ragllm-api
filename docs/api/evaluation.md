# Değerlendirme API'si

Önek: `/api/evaluation`. Kod: `app/routers/evaluation.py`, mantık: `app/evaluation/`. Kimlik doğrulama yok.

Kavramlar:

- **Veri kümesi** (`dataset`): JSONL'den içe aktarılan soru listesi.
- **Çalıştırma** (`run`): bir veri kümesinin bir `RagOptions` yapılandırmasıyla ölçülmesi. Arka planda yürür; aynı anda tek çalıştırma işlenir (GPU ortak), diğerleri kuyrukta bekler.
- **Sonuç** (`result`): bir çalıştırmadaki tek sorunun kaydı (getirilen parçalar, cevap, ölçümler).
- **Deney** (`experiment`): aynı veri kümesinde sırayla çalıştırılan yapılandırma listesi; her yapılandırma bir çalıştırmadır.

Hata cevapları FastAPI biçimindedir: `{"detail": "..."}` (422 doğrulama hatalarında `detail` bir liste de olabilir). Tarihler ISO 8601 (UTC), süreler milisaniyedir.

Oran alanları her yerde aynı biçimdedir: `{"rate": 0.9, "count": 27, "total": 30}` (ölçülemediyse `null`). Ortalamalar düz sayıdır (`"mrr": 0.95`).

## Uç noktalar

| Yöntem | Yol | İş |
|---|---|---|
| GET | `/options` | Form kurmak için: `RagOptions` şeması ve varsayılanları, soru türleri, hata etiketleri |
| GET | `/datasets` | Veri kümelerini listele |
| POST | `/datasets/import` | JSONL içe aktar |
| GET | `/datasets/{id}` | Veri kümesi ve soruları |
| GET | `/datasets/{id}/export` | Soruları JSONL olarak indir |
| DELETE | `/datasets/{id}` | Veri kümesini sil |
| POST | `/runs` | Çalıştırma başlat |
| GET | `/runs` | Çalıştırmaları listele |
| GET | `/runs/{id}` | Durum, ilerleme, özet metrikler |
| GET | `/runs/{id}/results` | Soru bazında sonuçlar |
| POST | `/runs/{id}/cancel` | İptal et |
| DELETE | `/runs/{id}` | Sil |
| GET | `/runs/{id}/export?format=json\|markdown` | Dışa aktar |
| GET | `/compare?base=&candidate=` | İki çalıştırmayı karşılaştır |
| GET | `/compare/export?base=&candidate=&format=markdown\|json` | Karşılaştırmayı dışa aktar |
| POST | `/experiments` | Deney matrisi başlat |
| GET | `/experiments` | Deneyleri listele |
| GET | `/experiments/{id}` | Deneyin özet tablosu |
| POST | `/experiments/{id}/cancel` | Deneyin bekleyen ve süren çalıştırmalarını iptal et |
| DELETE | `/experiments/{id}` | Deneyi çalıştırmalarıyla sil |
| GET | `/experiments/{id}/export?format=json\|markdown` | Dışa aktar |

---

## Seçenekler

### `GET /api/evaluation/options`

```json
{
  "rag_options_schema": {"type": "object", "properties": {"mode": {"enum": ["hybrid", "vector", "keyword"], "default": "hybrid"}, "top_k": {}, "rerank": {}}},
  "rag_options_defaults": {"mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b"},
  "question_types": [{"id": "same_words", "label": "aynı kelimelerle"}, {"id": "multi_doc", "label": "çok belgeli"}],
  "error_tags": [{"id": "retrieval_miss", "label": "arama cevabı içeren parçayı getirmedi"}],
  "run_statuses": ["queued", "running", "completed", "failed", "cancelled", "skipped"],
  "max_experiment_configs": 64
}
```

`rag_options_schema`, `app.rag.pipeline.RagOptions` sınıfının JSON şemasıdır; arama hattına yeni bir seçenek eklendiğinde burada kendiliğinden görünür. Çalıştırma ve deney isteklerindeki `options` / `configs` / `grid` alanları bu şemadaki alan adlarını kullanır.

---

## Veri kümeleri

Soru satırının alanları (`question`, `expected_file`, `expected_files`, `expected_answer`, `type`, `lang`, `answerable`, `key_facts`, `evidence`, `id`) için bkz. [eval/README.md](../../eval/README.md).

### `POST /api/evaluation/datasets/import`

İstek (`jsonl` ya da `questions` alanlarından tam olarak biri):

```json
{
  "name": "mavikuyu-60",
  "description": "10 belge, 60 soru",
  "jsonl": "{\"question\": \"İade süresi kaç gün?\", \"expected_file\": \"iade-politikasi.md\"}\n{...}",
  "replace": false
}
```

| Alan | Tür | Anlamı |
|---|---|---|
| `name` | metin, zorunlu | Benzersiz ad |
| `description` | metin | Açıklama |
| `jsonl` | metin | Dosyanın içeriği (satır başına bir JSON nesnesi; boş satırlar atlanır) |
| `questions` | nesne listesi | `jsonl` yerine hazır nesneler |
| `replace` | mantıksal | Aynı adda küme varsa soruları değiştir (eski çalıştırmalar ve sonuçları kalır) |

Cevap `201`:

```json
{
  "id": "0b0c1b0e-6f7a-4c59-9a55-2f1f6a2f7d10",
  "name": "mavikuyu-60",
  "description": "10 belge, 60 soru",
  "created_at": "2026-12-26T09:10:00.123456+00:00",
  "updated_at": "2026-12-26T09:10:00.123456+00:00",
  "question_count": 60,
  "run_count": 0,
  "type_counts": {"same_words": 7, "paraphrase": 6, "code": 8, "cross_lingual": 12, "inflected": 6, "multi_part": 5, "multi_doc": 8, "unanswerable": 8}
}
```

Hatalar: `409` aynı ad var ve `replace` verilmemiş; `422` geçersiz satır (mesaj satır numarasını içerir: `satır 2: geçersiz JSON (...)`, `satır 5: \`question\` boş olamaz`), soru yok, ya da `jsonl`/`questions` ikisi birden verilmiş/hiçbiri verilmemiş. En fazla 2000 soru.

### `GET /api/evaluation/datasets`

Yeniden eskiye, yukarıdaki nesnelerin listesi (`questions` olmadan).

### `GET /api/evaluation/datasets/{id}`

Yukarıdaki alanlar ve `questions`:

```json
{
  "id": "0b0c1b0e-...",
  "name": "mavikuyu-60",
  "question_count": 60,
  "type_counts": {"multi_doc": 8},
  "questions": [
    {
      "id": 361,
      "position": 36,
      "external_id": "q36",
      "question": "XR-2040 hangi pillerle çalışır ve kutudan çıkan piller garanti kapsamında kaç gün korunur?",
      "expected_files": ["xr-2040-teknik-ozellikler.md", "warranty-terms.md"],
      "expected_page": null,
      "expected_answer": "2 adet AA lityum pille çalışır; ...",
      "question_type": "multi_doc",
      "language": "tr",
      "answerable": true,
      "key_facts": [["aa"], ["90"]],
      "evidence": ["Cihaz 2 adet AA lityum pille çalışır", "covered for 90 days only"],
      "extra": {}
    }
  ]
}
```

`404` küme yok.

### `GET /api/evaluation/datasets/{id}/export`

`application/x-ndjson`; içe aktarılabilir (ve eski betiğin de okuyabildiği) JSONL. `404` küme yok.

### `DELETE /api/evaluation/datasets/{id}`

`204`. Kümenin çalıştırmaları **silinmez** (`dataset_id` boşalır, `dataset_name` kalır; sorular sonuç satırlarında saklıdır). `409` kümede süren bir çalıştırma var; `404` küme yok.

---

## Çalıştırmalar

### `POST /api/evaluation/runs`

```json
{
  "dataset_id": "0b0c1b0e-6f7a-4c59-9a55-2f1f6a2f7d10",
  "name": "hibrit + reranker",
  "options": {"mode": "hybrid", "top_k": 6, "rerank": true},
  "with_answers": true,
  "judge": true,
  "judge_model": null,
  "limit": null,
  "question_types": null,
  "scope_to_dataset": true
}
```

| Alan | Varsayılan | Anlamı |
|---|---|---|
| `dataset_id` | zorunlu | Veri kümesi |
| `name` | seçeneklerin özeti | Listelerde görünen ad |
| `options` | `{}` | `RagOptions` alanları (sözlük). Verilmeyenler sunucu varsayılanına düşer |
| `with_answers` | `false` | `false`: yalnızca arama (hızlı, LLM yok). `true`: cevap üretilir, cevap kalitesi ölçülür |
| `judge` | `true` | `with_answers` açıkken LLM hakemi de çalışsın mı (kapalıyken yalnızca kural kontrolleri) |
| `judge_model` | `LLM_MODEL` | Hakem modeli (Ollama'da indirilmiş olmalı) |
| `limit` | yok | Yalnızca ilk N soru |
| `question_types` | yok | Yalnızca bu türler |
| `scope_to_dataset` | `false` | Aramayı, kümenin beklenen belgeleriyle sınırlar (`options.document_ids` doldurulur). Veritabanında başka belgeler varken ölçümü karşılaştırılabilir tutar |

Cevap `202`: çalıştırma nesnesi (aşağıda), `status: "queued"`.

Hatalar: `404` küme yok; `422` `options` içinde `RagOptions`'ta olmayan alan (`RagOptions içinde olmayan seçenek: x (geçerli alanlar: ...)`) ya da geçersiz değer, seçime uyan soru yok, `scope_to_dataset` açık ama beklenen belgelerin hiçbiri yüklü değil.

### Çalıştırma nesnesi

```json
{
  "id": "7d0e3f4a-2a55-4a31-8d0b-3d7a4a0f6c11",
  "name": "hibrit + reranker",
  "status": "running",
  "created_at": "2026-12-26T09:12:00+00:00",
  "started_at": "2026-12-26T09:12:01+00:00",
  "finished_at": null,
  "duration_ms": null,
  "dataset_id": "0b0c1b0e-...",
  "dataset_name": "mavikuyu-60",
  "experiment_id": null,
  "experiment_position": null,
  "options": {"mode": "hybrid", "top_k": 6, "candidates": 30, "temperature": 0.2, "model": "gemma3:4b", "rerank": true, "document_ids": ["..."]},
  "requested_options": {"mode": "hybrid", "top_k": 6, "rerank": true},
  "config": {"with_answers": true, "judge": true, "judge_model": null, "limit": null, "question_types": null, "scope_to_dataset": true},
  "models": {"llm": "gemma3:4b", "embed": "bge-m3", "judge": "gemma3:4b"},
  "with_answers": true,
  "progress": {"done": 23, "total": 60, "percent": 38.3},
  "summary": null,
  "metrics": null,
  "fingerprint": null,
  "error": null,
  "cancel_requested": false,
  "worker": "0ccfd54cb516:api",
  "heartbeat_at": "2026-12-26T09:12:40+00:00"
}
```

| Alan | Anlamı |
|---|---|
| `status` | `queued` → `running` → `completed` \| `failed` \| `cancelled`; deney matrisinde atlanan yapılandırma `skipped` |
| `options` | Çözülmüş `RagOptions` (tüm alanlar, varsayılanlar doldurulmuş) |
| `requested_options` | İstekte verilen hali |
| `models` | Kullanılan modeller; yalnızca arama çalıştırmasında `llm` ve `judge` `null` |
| `progress` | İşlenen / toplam soru. Her sorudan sonra güncellenir; yoklama (polling) ile izlenir |
| `summary` | Listeler için birkaç ana sayı (aşağıda); sonuç yokken `null` |
| `metrics` | Tam özet (aşağıda). `GET /runs` listesinde `null` gelir, `GET /runs/{id}` içinde doludur |
| `fingerprint` | Getirilen parça kimliklerinin özeti. İki çalıştırmada aynıysa arama sonuçları birebir aynıdır |
| `error` | `failed` durumunda hata, `skipped` durumunda atlama nedeni |
| `duration_ms` | Başlangıçtan bitişe duvar saati süresi |

`summary`:

```json
{
  "questions": 60, "k": 6,
  "hit_at_1": {"rate": 0.8846, "count": 46, "total": 52},
  "hit_at_k": {"rate": 1.0, "count": 52, "total": 52},
  "mrr": 0.9359, "ndcg": 0.9412,
  "accuracy": {"rate": 0.8, "count": 48, "total": 60},
  "faithfulness": {"rate": 0.9, "count": 54, "total": 60},
  "citation_accuracy": {"rate": 0.75, "count": 39, "total": 52},
  "abstention": {"rate": 0.875, "count": 7, "total": 8},
  "retrieval_ok_answer_wrong": 5,
  "failed": 0
}
```

### `metrics` (tam özet)

```json
{
  "count": 60,
  "failed": 0,
  "retrieval": {
    "count": 52, "k": 6,
    "hit_at_1": {"rate": 0.88, "count": 46, "total": 52},
    "hit_at_3": {"rate": 0.98, "count": 51, "total": 52},
    "hit_at_k": {"rate": 1.0, "count": 52, "total": 52},
    "mrr": 0.9359, "ndcg": 0.9412, "recall": 0.9712,
    "all_found": {"rate": 0.94, "count": 49, "total": 52},
    "evidence_hit": {"rate": 1.0, "count": 52, "total": 52},
    "evidence_recall": 0.97,
    "context_has_answer": {"rate": 0.94, "count": 49, "total": 52}
  },
  "answers": {
    "count": 60, "answerable": 52, "unanswerable": 8,
    "accuracy": {"rate": 0.8, "count": 48, "total": 60},
    "answerable_accuracy": {"rate": 0.79, "count": 41, "total": 52},
    "facts_accuracy": {"rate": 0.79, "count": 41, "total": 52},
    "judge_accuracy": {"rate": 0.85, "count": 44, "total": 52},
    "judge_score": 0.89,
    "faithfulness": {"rate": 0.9, "count": 54, "total": 60},
    "faithfulness_score": 0.93,
    "grounded_numbers": {"rate": 0.95, "count": 57, "total": 60},
    "citation_rate": {"rate": 0.98, "count": 51, "total": 52},
    "citation_accuracy": {"rate": 0.75, "count": 39, "total": 52},
    "citation_precision": 0.81,
    "invalid_citations": {"rate": 0.0, "count": 0, "total": 60},
    "abstention": {"rate": 0.875, "count": 7, "total": 8},
    "false_abstention": {"rate": 0.02, "count": 1, "total": 52},
    "language_match": {"rate": 0.97, "count": 56, "total": 58},
    "retrieval_ok": 49,
    "retrieval_ok_answer_wrong": 5
  },
  "latency": {
    "embed_ms": {"p50": 18.2, "p95": 41.0, "mean": 21.3, "n": 60},
    "search_ms": {"p50": 5.1, "p95": 12.4, "mean": 6.0, "n": 60},
    "llm_ms": {"p50": 820.0, "p95": 1900.0, "mean": 930.5, "n": 60},
    "total_ms": {"p50": 880.0, "p95": 1990.0, "mean": 1001.2, "n": 60},
    "judge_correctness_ms": {"p50": 400.0, "p95": 900.0, "mean": 450.0, "n": 60}
  },
  "errors": {"wrong_citation": 9, "wrong_fact": 5, "retrieval_miss": 3, "unfaithful": 3},
  "pipeline_notes": {"rerank.error: Reranker servisine ulaşılamıyor": 60},
  "by_type": {
    "multi_doc": {"count": 8, "retrieval": {"...": "yukarıdaki retrieval ile aynı alanlar"}, "answers": {"...": "yukarıdaki answers ile aynı alanlar"}}
  }
}
```

(Sayılar örnek amaçlıdır; ölçülmüş değerler için bkz. [docs/evaluation-baseline.md](../evaluation-baseline.md).)

| Alan | Anlamı |
|---|---|
| `retrieval` | Beklenen belgesi olan sorular üzerinden. Hiçbiri yoksa `null`. `hit_at_k` içindeki K, `k` alanıdır |
| `retrieval.recall` | Beklenen belgelerden ilk K içinde bulunanların ortalama oranı (çok belgeli sorular için) |
| `retrieval.context_has_answer` | Parça düzeyi: sorunun tüm `evidence` alıntıları ilk K parçada (alıntı yoksa tüm beklenen belgeler) |
| `answers` | Yalnızca `with_answers` çalıştırmalarında; yoksa `null` |
| `answers.accuracy` | Nihai doğruluk: anahtar bilgi varsa kural, yoksa hakem; cevapsız soruda çekimser kalmak |
| `answers.facts_accuracy` | Kural: referanstaki sayı/kod/ifadelerin hepsi cevapta var |
| `answers.judge_accuracy`, `judge_score` | Hakemin `correct` dediği oran; puan ortalaması (`correct`=1, `partial`=0,5) |
| `answers.faithfulness` | Hakem: cevap getirilen bağlama sadık |
| `answers.grounded_numbers` | Kural: cevaptaki tüm sayılar getirilen parçalarda geçiyor |
| `answers.citation_rate` / `citation_accuracy` / `citation_precision` | Kaynak gösterilen cevaplar / atıf o bilgiyi içeren parçayı gösteriyor / atıf yapılan parçalardan cevabı içerenlerin ortalama oranı |
| `answers.abstention` | Cevapsız sorularda "belgelerde yok" denen oran |
| `answers.false_abstention` | Cevaplanabilir soruda yanlış yere "belgelerde yok" denen oran |
| `answers.language_match` | Cevap dili = soru dili (dili saptanamayan kısa cevaplar ölçülmez) |
| `answers.retrieval_ok_answer_wrong` / `retrieval_ok` | Bağlam cevabı içerdiği halde cevabın yanlış olduğu soru sayısı / bağlamın cevabı içerdiği soru sayısı |
| `latency` | Hattın yazdığı her süre anahtarı için p50, p95, ortalama ve ölçüm sayısı. Yeni aşamalar (`rerank_ms`, `expand_ms`...) kendiliğinden görünür |
| `errors` | Hata etiketi → soru sayısı (etiketler `GET /options` içinde) |
| `pipeline_notes` | Hattın ize bıraktığı hata/atlama notları → soru sayısı. Bir seçenek istendiği halde uygulanmadıysa (ör. reranker servisi kapalı) burada görünür |
| `by_type` | Soru türü → `{count, retrieval, answers}` (aynı alanlar) |

### `GET /api/evaluation/runs`

Sorgu: `limit` (1–200, varsayılan 20), `offset`, `dataset_id`, `experiment_id`, `status`.

```json
{"items": [{"...": "çalıştırma nesnesi; metrics null, summary dolu"}], "total": 14, "limit": 20, "offset": 0}
```

### `GET /api/evaluation/runs/{id}`

Çalıştırma nesnesi, `metrics` dolu. İlerlemeyi izlemek için bu uç nokta yoklanır (ör. saniyede bir); `status` `queued`/`running` dışına çıkınca biter. `404` çalıştırma yok.

### `GET /api/evaluation/runs/{id}/results`

Sorgu: `only_failed=true` (yalnızca hata etiketi olan sorular), `question_type=multi_doc`, `include_content=false` (parça metinlerini çıkarır; liste görünümü için).

```json
{
  "run_id": "7d0e3f4a-...",
  "count": 60,
  "items": [
    {
      "position": 4,
      "created_at": "2026-12-26T09:12:07+00:00",
      "question": "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?",
      "question_type": "paraphrase",
      "question_data": {
        "external_id": "q04",
        "expected_files": ["izin-yonetmeligi.md"],
        "expected_page": null,
        "expected_answer": "16 iş günü (1 yıldan 5 yıla kadar hizmet süresi için).",
        "language": "tr",
        "answerable": true,
        "key_facts": [["16"]],
        "evidence": ["1 yıldan 5 yıla kadar (5 yıl dahil): 16 iş günü"]
      },
      "query": "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?",
      "hits": [
        {"n": 1, "chunk_id": 12, "document_id": "...", "filename": "izin-yonetmeligi.md", "page": null,
         "content": "# Mavikuyu Teknoloji Çalışan İzin Yönetmeliği ...",
         "vector_rank": 1, "keyword_rank": 2, "vector_score": 0.71, "keyword_score": 0.4, "score": 0.0325}
      ],
      "answer": "İki yıldır çalışan birinin yıllık izin hakkı 22 iş günüdür [1].",
      "timings": {"embed_ms": 45.4, "search_ms": 15.3, "first_token_ms": 709.7, "llm_ms": 907.0, "total_ms": 967.8,
                  "judge_correctness_ms": 423.6, "judge_faithfulness_ms": 1002.3},
      "extra": {"vector_store": {"requested": "pgvector", "used": "pgvector"}},
      "retrieval": {
        "rank": 1, "rr": 1.0, "hit_at_1": true, "hit_at_3": true, "hit_at_k": true,
        "ndcg": 1.0, "recall": 1.0, "all_found": true,
        "evidence_total": 1, "evidence_found": 1, "evidence_rank": 1, "evidence_recall": 1.0,
        "context_has_answer": true
      },
      "answer_metrics": {
        "answerable": true,
        "correct": false,
        "abstained": false,
        "facts": {"total": 1, "matched": 0, "missing": ["16"], "ok": false},
        "citations": {"cited": [1], "invalid": [], "has_citation": true, "precision": 1.0,
                      "fact_support": {"total": 0, "supported": 0, "uncited": 0}, "ok": true},
        "ungrounded_numbers": [],
        "answer_language": "tr",
        "language_match": true,
        "judge": {
          "correctness": {"verdict": "incorrect", "reason": "The system answer provides an incorrect number of days."},
          "faithfulness": {"verdict": "faithful", "reason": "..."}
        },
        "context_has_answer": true
      },
      "error_tags": ["wrong_fact"],
      "error": null
    }
  ]
}
```

| Alan | Anlamı |
|---|---|
| `position` | Sorunun veri kümesindeki sırası (1 tabanlı) |
| `question_data` | Sorunun çalıştırma anındaki hali (küme sonradan değişse/silinse de kalır) |
| `hits` | Modele verilen sırayla parçalar; `n`, cevaptaki `[n]` atıf numarasıdır. Arama hattının eklediği tüm sayısal alanlar (ör. `rerank_score`) korunur |
| `answer` | Üretilen cevap; yalnızca arama çalıştırmasında `null` |
| `extra` | Hattın o sorudaki iz verisi (`Trace.extra`): reranker durumu, genişletilmiş sorgular, vektör deposu... |
| `retrieval` | Sorunun arama ölçümleri; beklenen belgesi olmayan (cevapsız) soruda `null`. `rank: null` = bulunamadı |
| `answer_metrics` | Cevap ölçümleri; cevap üretilmediyse `null` |
| `answer_metrics.correct` | Nihai karar (`true` / `false` / `null` = ölçülemedi) |
| `answer_metrics.facts` | Kural kontrolü; anahtar bilgisi olmayan ya da cevapsız soruda `null`. `missing`: cevapta bulunamayanlar |
| `answer_metrics.citations` | `cited`: atıf numaraları; `invalid`: aralık dışı numaralar; `precision`: atıf yapılan parçalardan cevabı içerenlerin oranı; `fact_support`: cevapta geçen anahtar bilgilerden kaçı doğru parçaya bağlanmış; `ok`: atıflar doğru mu (`null` = ölçülemez) |
| `answer_metrics.ungrounded_numbers` | Cevapta olup getirilen parçaların hiçbirinde geçmeyen sayılar |
| `answer_metrics.judge` | Hakem kararları ve tek cümlelik gerekçeleri. `correctness.verdict`: `correct` \| `partial` \| `incorrect` \| `abstained`; `faithfulness.verdict`: `faithful` \| `partial` \| `unfaithful`. Hakem çalışmadıysa `null`; `by_rule: true` ise karar hakeme sorulmadan kuralla verilmiştir |
| `error_tags` | Hata etiketleri; boş liste = sorun yok. İlk etiket asıl nedendir |
| `error` | Soru çalıştırılamadıysa hata metni |

### `POST /api/evaluation/runs/{id}/cancel`

Kuyruktaki çalıştırma hemen `cancelled` olur. Çalışan çalıştırma, süren LLM çağrısı kesilerek durdurulur; o ana kadar yazılmış sonuçlar ve bunların özeti (`metrics`) kalır. Cevap: çalıştırma nesnesi (durum kısa bir süre daha `running` görünebilir; `cancel_requested: true`). `409` çalıştırma zaten bitmiş; `404` yok.

### `DELETE /api/evaluation/runs/{id}`

`204`; sonuçlarıyla birlikte siler. `409` çalıştırma sürüyor (önce iptal edin); `404` yok.

### `GET /api/evaluation/runs/{id}/export?format=json|markdown`

- `json` (varsayılan): `{"run": <çalıştırma nesnesi>, "results": [<sonuç>...]}`, dosya olarak (`Content-Disposition: attachment`).
- `markdown`: okunabilir rapor (`text/markdown`): üst bilgi, arama metrikleri, cevap kalitesi, soru türü kırılımı, aşama gecikmeleri, hata türleri ve örnekleri, soru bazında tablo.

---

## Karşılaştırma

### `GET /api/evaluation/compare?base={id}&candidate={id}`

`base`'e göre `candidate`. Sorular metinlerine göre eşleştirilir (farklı veri kümelerinden iki çalıştırma da karşılaştırılabilir; yalnızca ortak sorular sayılır).

```json
{
  "base": {"id": "...", "name": "hibrit", "status": "completed", "dataset_name": "mavikuyu-60", "options": {}, "models": {}, "config": {}, "created_at": "...", "duration_ms": 1830.2},
  "candidate": {"id": "...", "name": "vektör", "...": "..."},
  "option_changes": {"mode": {"base": "hybrid", "candidate": "vector"}},
  "same_retrieval": false,
  "metrics": [
    {"metric": "retrieval.hit_at_1", "base": 0.9038, "candidate": 0.8846, "delta": -0.0192, "better": false},
    {"metric": "retrieval.mrr", "base": 0.9471, "candidate": 0.9359, "delta": -0.0112, "better": false},
    {"metric": "latency.search_ms.p50", "base": 6.1, "candidate": 2.4, "delta": -3.7, "better": true}
  ],
  "questions": {
    "matched": 60,
    "only_in_base": [],
    "only_in_candidate": [],
    "retrieval": {"improved": 3, "regressed": 5, "same": 44},
    "answer": {"improved": 0, "regressed": 0, "same": 0},
    "improved": [
      {"position": 19, "question": "MK-SEC-2026-014 hangi sürümde giderildi?", "question_type": "code",
       "retrieval": "improved", "answer": null,
       "base": {"rank": 2, "correct": null, "error_tags": []},
       "candidate": {"rank": 1, "correct": null, "error_tags": []}}
    ],
    "regressed": []
  }
}
```

| Alan | Anlamı |
|---|---|
| `option_changes` | İki çalıştırmanın çözülmüş seçeneklerinde farklı olan alanlar |
| `same_retrieval` | Getirilen parçalar birebir aynı mı (parmak izi eşit) |
| `metrics[]` | Her ortak metrik: oranlar 0–1, gecikmeler ms. `delta` = aday − taban. `better`: `true` iyileşme, `false` gerileme, `null` değişmedi/ölçülmedi (gecikme ve hata sayılarında küçük olan iyidir) |
| `questions.retrieval` / `answer` | Kaç soruda arama sırası / cevap doğruluğu iyileşti, geriledi, aynı kaldı |
| `questions.improved` | En az bir yönde iyileşen ve hiçbir yönde gerilemeyen sorular |
| `questions.regressed` | Arama ya da cevapta gerileyen sorular |
| soru başına `retrieval` / `answer` | `improved` \| `regressed` \| `same` \| `null` (ölçülmedi). Arama: beklenen belgenin sırası küçüldüyse iyileşme (`null` sıra = bulunamadı) |

Hatalar: `404` çalıştırma yok; `409` çalıştırmalardan birinin henüz sonucu yok; `422` aynı çalıştırma iki kez verilmiş.

### `GET /api/evaluation/compare/export?base=&candidate=&format=markdown|json`

Aynı karşılaştırma; `markdown` (varsayılan) okunabilir rapor, `json` yukarıdaki nesne.

---

## Deney matrisi

### `POST /api/evaluation/experiments`

```json
{
  "dataset_id": "0b0c1b0e-...",
  "name": "mod x top_k x rerank",
  "grid": {"mode": ["hybrid", "vector", "keyword"], "top_k": [3, 6, 12]},
  "configs": [{"label": "hibrit + reranker", "mode": "hybrid", "rerank": true}],
  "with_answers": false,
  "judge": true,
  "scope_to_dataset": true
}
```

| Alan | Anlamı |
|---|---|
| `name` | zorunlu |
| `grid` | Çarpım ızgarası: her anahtar bir `RagOptions` alanı, değeri denenecek değerler listesi. Yukarıdaki örnek 9 yapılandırma üretir |
| `configs` | Açık yapılandırma listesi; her biri `RagOptions` sözlüğü. İsteğe bağlı `label` anahtarı tablo adıdır, seçenek değildir |
| diğerleri | `POST /runs` ile aynı (`with_answers`, `judge`, `judge_model`, `limit`, `question_types`, `scope_to_dataset`); her yapılandırmaya uygulanır |

`configs` ve `grid` birlikte verilebilir; önce `configs`, sonra ızgara çalışır. En fazla 64 yapılandırma. Yapılandırmalar verilen sırayla, birer birer çalışır.

Bir yapılandırma `RagOptions`'ta olmayan bir alan ya da geçersiz bir değer içeriyorsa, ya da listede daha önce geçen bir yapılandırmanın aynısıysa **çalıştırılmaz**: `status: "skipped"` olan bir satır olarak kaydedilir ve nedeni `skipped[].reason` ile `rows[].note` içine yazılır; diğerleri etkilenmez.

Cevap `202`: deney nesnesi (aşağıda). Hatalar: `404` küme yok; `422` hiç yapılandırma yok, 64'ten fazla, boş ızgara ekseni, seçime uyan soru yok.

### `GET /api/evaluation/experiments/{id}`

```json
{
  "id": "2a4b134e-...",
  "created_at": "2026-12-26T09:30:00+00:00",
  "name": "mod x top_k x rerank",
  "dataset_id": "0b0c1b0e-...",
  "dataset_name": "mavikuyu-60",
  "config": {"with_answers": false, "judge": true, "grid": {"mode": ["hybrid", "vector", "keyword"], "top_k": [3, 6, 12]}, "configs": null},
  "status": "running",
  "progress": {"runs_finished": 4, "runs_total": 10, "questions_done": 250, "questions_total": 540},
  "skipped": [
    {"label": "olmayan=1", "requested_options": {"olmayan": 1}, "reason": "RagOptions içinde olmayan seçenek: olmayan (geçerli alanlar: ...)"}
  ],
  "rows": [
    {
      "run_id": "8a44e9ab-...",
      "position": 1,
      "label": "mode=\"hybrid\", top_k=3",
      "status": "completed",
      "requested_options": {"mode": "hybrid", "top_k": 3},
      "options": {"mode": "hybrid", "top_k": 3, "...": "..."},
      "progress_done": 60, "progress_total": 60,
      "k": 3,
      "hit_at_1": {"rate": 0.9, "count": 47, "total": 52},
      "hit_at_3": {"rate": 0.98, "count": 51, "total": 52},
      "hit_at_k": {"rate": 0.98, "count": 51, "total": 52},
      "mrr": 0.94, "ndcg": 0.93, "recall": 0.93,
      "context_has_answer": {"rate": 0.9, "count": 47, "total": 52},
      "accuracy": null, "faithfulness": null, "citation_accuracy": null, "abstention": null,
      "retrieval_ok_answer_wrong": null,
      "search_p50_ms": 5.2, "total_p50_ms": 24.0, "total_p95_ms": 41.0,
      "duration_ms": 1830.2,
      "note": null
    }
  ]
}
```

| Alan | Anlamı |
|---|---|
| `status` | `running` (bekleyen/süren çalıştırma var), `completed` (en az biri tamamlandı), `failed`, `cancelled`, `skipped` (hepsi atlandı) |
| `rows[]` | Her yapılandırma bir satır, istek sırasıyla. Ayrıntı için `run_id` ile `GET /runs/{id}` |
| `rows[].note` | Atlama nedeni, hata, hattın notları (ör. `rerank.error: ... (60 soru)`) ve arama sonuçları önceki bir satırla birebir aynıysa uyarı (seçenek etkisiz kalmış olabilir) |
| cevap metrikleri | Yalnızca `with_answers` deneylerinde dolu |

İlerleme bu uç nokta yoklanarak izlenir. `404` deney yok.

### `GET /api/evaluation/experiments`

Sorgu: `limit`, `offset`.

```json
{"items": [{"id": "...", "created_at": "...", "name": "mod x top_k", "dataset_id": "...", "dataset_name": "mavikuyu-60", "run_count": 10, "completed": 9, "active": 0, "skipped": 1, "failed": 0}], "total": 1, "limit": 20, "offset": 0}
```

### `POST /api/evaluation/experiments/{id}/cancel`

Deneyin kuyruktaki ve süren tüm çalıştırmalarını iptal eder; tamamlananlar kalır. Cevap: deney nesnesi. `404` deney yok.

### `DELETE /api/evaluation/experiments/{id}`

`204`; çalıştırmaları ve sonuçlarıyla birlikte siler. `409` deney sürüyor; `404` yok.

### `GET /api/evaluation/experiments/{id}/export?format=json|markdown`

`json`: yukarıdaki deney nesnesi. `markdown`: tek tablo (yapılandırma, durum, İsabet@1/@3/@K, MRR, nDCG, recall, bağlam tam, doğruluk, sadakat, atıf, p50 süre, not).

---

## Davranış notları

- **Kuyruk:** çalıştırmalar API sürecinde tek işçiyle, oluşturulma sırasıyla işlenir. Süreç yeniden başlarsa yarım kalan çalıştırma, yazılmış soruları atlayarak kaldığı yerden sürer. Süreci tamamen ölen (30 dakikadır yaşam işareti vermeyen) çalıştırmalar `failed` yapılır.
- **Komut satırı:** `scripts/eval.py --save` ile yapılan çalıştırmalar ve deneyler aynı tablolara yazılır ve bu uç noktalardan görülür (`worker` alanı `...:cli`). Bunlar API kuyruğuna girmez; iptal isteği yalnızca bayrağı işaretler.
- **Tekrarlanabilirlik:** cevap üretimi `temperature` ile yapılır; aynı yapılandırmanın iki çalıştırmasında birkaç sorunun cevabı değişebilir. Arama deterministiktir (aynı belgelerle `fingerprint` aynı çıkar).
- **Süre:** yalnızca arama çalıştırması 60 soruda birkaç saniyedir; cevap + hakem soru başına birkaç saniye sürer ve GPU paylaşıldığında uzar.
