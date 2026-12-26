# Arama deneyleri (dalga 1)

Bu belge arama hattına eklenen her özelliğin ölçülmüş önce/sonra sonucunu ve varsayılanların neden seçildiğini anlatır. Ölçümler `scripts/bench_retrieval.py` ile, sohbetle aynı arama aşamaları (`app.rag.pipeline.search`) üzerinden alındı; cevap üretilmedi.

## Ölçüm düzeni

- **Küme:** `eval/docs` (10 belge, 30 parça; 5 Türkçe, 5 İngilizce). İki soru kümesi kullanıldı:
  - **A (30 soru):** dalga 0'ın özgün soruları (`git show HEAD:eval/questions.jsonl`). Ayarlar bu kümede seçildi.
  - **B (22 soru):** değerlendirme çalışanının dalga 1'de eklediği, `expected_file` taşıyan sorular (`eval/questions.jsonl` içinde 31. satırdan sonrası; çok parçalı ve karşılaştırmalı sorular ağırlıkta). Ayar seçiminde **kullanılmadı**; seçilen ayarın başka sorulara taşınıp taşınmadığını görmek için ayrı tutuldu. "52 soru" yazan tablolar A + B'dir.
- **Sayım notu (26 Aralık 2026):** Bölüm 1–5'teki tablolar betiğin eski sayımıyla alındı: çok belgeli sorularda yalnızca `expected_file` sayılıyordu, bu yüzden isabetler `scripts/eval.py` taban çizgisinden 6 soru kadar düşük görünür (hibrit 44/52, yeni sayımla 50/52). Betik düzeltildi; yalnızca bölüm 6'daki depo tablosu yeni sayımla yeniden ölçüldü. Bölüm 1–5'teki yapılandırmalar arası **farklar** geçerlidir, mutlak sayılar taban çizgisiyle karşılaştırılmamalıdır.
- **Ölçütler:** İsabet@K (doğru belge ilk K parçada), MRR (K=6). Ölçüm belge düzeyindedir. B kümesindeki bazı sorular iki belgeye birden dayanır ama tek `expected_file` taşır; bu sorularda "2. sıra" çoğu zaman öteki doğru belgenin 1. sırada olması demektir.
- **Donanım:** RTX 4070 Ti 12 GB, `bge-m3` (embedding), `gemma3:4b` (sorgu genişletme), `BAAI/bge-reranker-v2-m3` (reranker, GPU, float16).
- **Gürültü:** Bir soru A'da 3,3, 52 soruda 1,9 puandır. Ölçümler sırasında aynı GPU ve veritabanını üç çalışan daha kullanıyordu; gecikmeler ±%30 oynayabilir. 1 soruluk farklar sonuç değil, yön göstergesidir.

Yeniden üretmek için:

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.bench_retrieval --preset modes --preset rerank --preset expansion --preset stores
```

`--first 30` yalnızca A kümesini, `--skip 30` yalnızca B kümesini ölçer; `--config "ad:anahtar=değer,..."` tek bir yapılandırma ekler. Seçenekler betiğin başında yazılıdır.

## Özet

| Yapılandırma (52 soru) | İsabet@1 | İsabet@3 | İsabet@6 | MRR | Arama gecikmesi (p50) |
|---|---|---|---|---|---|
| Dalga 0 hibrit (RRF k=60, 1:1) | 37/52 | 46/52 | 49/52 | 0,802 | ~15 ms |
| Yalnızca vektör | 43/52 | 52/52 | 52/52 | 0,913 | ~19 ms |
| **Yeni varsayılan hibrit** (k=2, anahtar kelime 0,3) | 44/52 | 52/52 | 52/52 | 0,920 | ~17 ms |
| Yeni hibrit + reranker (20 aday) | 46/52 | 52/52 | 52/52 | 0,939 | ~91 ms |

Gecikme: embedding + arama (+ reranker), cevap üretimi hariç. Dalga 0 satırı A (23/30; 0,829) ve B (14/22; 0,765) ölçümlerinin toplamıdır.

Not: A ve B ayrı ayrı ölçüldüğünde yalnızca vektör 27 + 17 = 44, yeni hibrit 28 + 17 = 45 soru veriyor; ikisinin birlikte ölçüldüğü sonraki çalıştırmalarda (bu tablo, reranker ve sorgu genişletme tabloları) 43 ve 44. Arada veritabanına başka çalışanların belgeleri eklendi; betik bu durumda aramayı değerlendirme belgeleriyle sınırlıyor, yine de 1 soruluk fark kaldı ve nedeni ayrıştırılamadı. Tabloları kendi içinde karşılaştırın.

Yalnızca A kümesinde (kabul ölçütü): dalga 0 hibrit 23/30, MRR 0,829 → yeni varsayılan **28/30, MRR 0,967**; yalnızca vektör 27/30, MRR 0,950.

Seçilen varsayılanlar: `mode=hybrid`, `rrf_k=2`, `vector_weight=1.0`, `keyword_weight=0.3`, `keyword_ranker=ts_rank_cd`, `candidates=30`, `rerank=false` (tek ayarla açılır), `query_expansion=none`, `vector_store=pgvector`. Gerekçeler aşağıda.

## 1. Hibrit neden vektörden kötüydü

Taban çizgisi (A kümesi, K=6), yeni kodla birebir yeniden üretildi:

| Mod | İsabet@1 | İsabet@3 | İsabet@6 | MRR |
|---|---|---|---|---|
| `vector` | 27/30 | 30/30 | 30/30 | 0,950 |
| `keyword` (`ts_rank_cd`) | 19/30 | 24/30 | 24/30 | 0,700 |
| `hybrid`, RRF k=60, ağırlık 1:1 (dalga 0) | 23/30 | 26/30 | 29/30 | 0,829 |

Soru bazında bakınca (her sorunun vektör, anahtar kelime ve hibrit sırası) hibritin kaybettiği 7 sorunun hepsinde aynı şey oluyor:

| Soru | vektör | anahtar kelime | hibrit (dalga 0) |
|---|---|---|---|
| Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm? | 2 | 11 | 4 |
| How many days per week can office staff work from home? | 1 | yok | 11 |
| Ağ geçidini fabrika ayarlarına döndürmek için düğmeye kaç saniye basmalıyım? | 1 | yok | 5 |
| XR-2040 sensörüm bozulursa kaç ay boyunca ücretsiz onarım hakkım var? | 1 | 3 | 2 |
| My work laptop was stolen. How quickly do I have to tell the security team? | 1 | yok | 3 |
| Yedeklerin ne kadar süreyle saklandığını öğrenebilir miyim? | 1 | 9 | 3 |
| Kendi arabamla iş seyahatine çıkarsam kilometre başına ne kadar ödenir? | 1 | 10 | 4 |

İki neden var:

1. **Anahtar kelime listesi bu sorularda yanlış.** Soru belgeyle aynı kelimeleri kullanmıyor ya da başka dilde. Eşleşen kelimeler "kaç", "kadar", "iş", "ay", "work" gibi her yerde geçen kelimeler; `ts_rank_cd` terimin nadir olup olmadığına bakmadığı için bunları `MK-DIN35` gibi ayırt edici bir kodla aynı değerde sayıyor ve ilgisiz parçaları üste koyuyor.
2. **Eşit ağırlıklı RRF, k=60 ile bu yanlış listeye vektörle aynı sözü veriyor.** k=60 iken sıralar arasındaki fark çok küçüktür: vektörde 1. olup anahtar kelimede hiç çıkmayan parça `1/61 = 0,0164` alır; vektörde 3., anahtar kelimede 1. olan parça `1/63 + 1/61 = 0,0323`. Yani **iki listede de geçen her parça, tek listede birinci olan parçayı geçer**; vektörün doğru bulduğu cevap, sırf zayıf bir kelime eşleşmesi olan parçaların altına düşer.

Hibritin kazandığı yerler kodlar: `MK-SEC-2026-014 hangi sürümde giderildi?` ve "Ekip planının aylık ücreti nedir?" vektörde 2., anahtar kelimede 1. sırada.

## 2. Ağırlıklı RRF

Parçanın puanı artık `Σ ağırlık / (rrf_k + sıra)`. Üç ayar denendi: `rrf_k`, `keyword_weight` (vektör ağırlığı 1 sabit) ve anahtar kelime sıralama formülü. İsabet@1 / MRR:

**A kümesi (30 soru), `ts_rank_cd`:**

| `rrf_k` \ `keyword_weight` | 0,1 | 0,2 | 0,3 | 0,5 | 0,7 | 1,0 |
|---|---|---|---|---|---|---|
| 2 | 27 / 0,950 | 27 / 0,950 | **28 / 0,967** | 28 / 0,967 | 26 / 0,925 | 24 / 0,879 |
| 5 | 27 / 0,950 | 27 / 0,950 | 28 / 0,967 | 28 / 0,958 | 26 / 0,919 | 23 / 0,847 |
| 10 | 27 / 0,950 | 27 / 0,950 | 28 / 0,961 | 27 / 0,933 | 23 / 0,859 | 23 / 0,832 |
| 20 | 27 / 0,950 | 28 / 0,961 | 27 / 0,944 | 25 / 0,889 | 23 / 0,837 | 23 / 0,832 |
| 60 | 26 / 0,933 | 26 / 0,906 | 26 / 0,896 | 24 / 0,857 | 23 / 0,837 | 23 / 0,829 |

**B kümesi (22 soru, ayar seçiminde kullanılmadı), `ts_rank_cd`:** yalnızca vektör 17/22, MRR 0,886.

| `rrf_k` \ `keyword_weight` | 0,1 | 0,2 | 0,3 | 0,5 | 0,7 | 1,0 |
|---|---|---|---|---|---|---|
| 2 | 17 / 0,886 | 17 / 0,879 | **17 / 0,879** | 17 / 0,879 | 15 / 0,820 | 14 / 0,788 |
| 5 | 17 / 0,886 | 17 / 0,879 | 16 / 0,856 | 16 / 0,841 | 14 / 0,784 | 14 / 0,773 |
| 10 | 17 / 0,879 | 16 / 0,852 | 16 / 0,841 | 15 / 0,804 | 14 / 0,773 | 14 / 0,765 |
| 20 | 16 / 0,852 | 16 / 0,841 | 15 / 0,803 | 15 / 0,795 | 14 / 0,773 | 14 / 0,765 |
| 60 | 16 / 0,827 | 15 / 0,795 | 15 / 0,795 | 15 / 0,795 | 14 / 0,773 | 14 / 0,765 |

Bulgular:

- İki kümede de yön aynı: **anahtar kelime ağırlığı düştükçe ve k küçüldükçe sonuç iyileşiyor.** Sağ alt köşe (dalga 0 ayarı) en kötü, sol üst bölge en iyi.
- En iyi bölge bir nokta değil, bir plato: `rrf_k` 2–5, `keyword_weight` 0,3–0,5. A'da vektörü 1 soru geçiyor (28'e 27), B'de İsabet@1 aynı (17), MRR 0,007 düşük (bir soruda doğru belge 2. sıradan 3. sıraya iniyor). 52 soruda yeni hibrit 44, vektör 43.
- **Dürüst sonuç:** bu kümede hibritin vektöre üstünlüğü 1 soru, yani gürültü düzeyinde. Asıl kazanç, hibritin artık vektörden **kötü olmaması**: dalga 0'a göre A'da +5 soru (23 → 28), 52 soruda +7 (37 → 44).

**Seçilen: `rrf_k=2`, `keyword_weight=0.3`.** Bu değerlerin sade bir anlamı da var: vektörde 1. olan parça `1/3 = 0,333` alır. Anahtar kelimede 1. olan parça vektörde 2. ise `1/4 + 0,3/3 = 0,350` ile öne geçer; vektörde 3. ise `1/5 + 0,1 = 0,300` ile geçemez. Yani anahtar kelime araması yalnızca **vektörün ilk iki adayı arasında hakemlik yapar**; tam da kodlu sorularda gereken budur, zayıf eşleşmeler ise vektörün birincisini yerinden edemez. `tests/unit/test_retrieval_fusion.py` bu davranışı sınar.

Arayüz ve API için: `vector_weight`, `keyword_weight`, `rrf_k` istek başına ayarlanabilir; `rrf_k=60, keyword_weight=1` dalga 0 davranışını birebir verir.

## 3. Anahtar kelime sıralaması: `ts_rank_cd` ve BM25

`keyword_ranker=bm25`, aynı kökler üzerinde BM25 hesaplar (SQL içinde; k1=1,2, b=0,75): nadir kök yüksek, her parçada geçen kök düşük ağırlık alır.

| Yalnızca anahtar kelime | A: İsabet@1 | A: İsabet@3 | A: İsabet@6 | A: MRR | B: İsabet@1 | B: İsabet@6 | B: MRR | Arama p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `ts_rank_cd` | 19/30 | 24/30 | 24/30 | 0,700 | 12/22 | 19/22 | 0,663 | 1,9 / 3,4 ms |
| `bm25` | 17/30 | 21/30 | 26/30 | 0,662 | 14/22 | 18/22 | 0,716 | 6,0 / 11,8 ms |

- Beklenti BM25'in açık farkla kazanmasıydı; **olmadı.** A'da İsabet@6'yı artırıyor (24 → 26: `ts_rank_cd`'nin hiç bulamadığı sorularda doğru belgeyi listeye sokuyor) ama İsabet@1'i düşürüyor (19 → 17); B'de tersine İsabet@1'i artırıyor. Net bir kazanan yok.
- Olası neden: 30 parçalık kümede IDF'nin ayırt ediciliği sınırlı (en nadir kökle 15 parçada geçen kök arasındaki ağırlık farkı yaklaşık 4 kat), buna karşılık `ts_rank_cd` eşleşen kelimelerin birbirine yakınlığını ödüllendiriyor ve kısa, kodlu sorularda bu daha çok işe yarıyor. Daha büyük ve dağınık bir kümede sonuç değişebilir; ölçülmedi.
- Hibrit içinde (ağırlık 0,3 iken) iki formül aynı sonucu veriyor: A'da ikisi de 27–28/30.
- BM25 sorgusu yaklaşık 3 kat yavaş (eşleşen her parçanın köklerini açıyor).

**Seçilen: `ts_rank_cd`** (daha hızlı, kazanç kanıtlanmadı). BM25 seçenek olarak duruyor ve Qdrant'ın seyrek vektörleri aynı formülü kullanıyor.

## 4. Reranker

`BAAI/bge-reranker-v2-m3` (çok dilli cross-encoder), ayrı serviste (`reranker`: Hugging Face text-embeddings-inference). Arama ilk `rerank_candidates` parçayı getirir, reranker soru–parça çiftlerini puanlar, ilk `top_k` kalır.

| Yapılandırma (52 soru) | İsabet@1 | İsabet@3 | İsabet@6 | MRR | rerank p50 / p95 | toplam p50 / p95 |
|---|---|---|---|---|---|---|
| `vector` | 43/52 | 52/52 | 52/52 | 0,913 | - | 18,7 / 33,4 ms |
| `vector` + rerank (20 aday) | 46/52 | 52/52 | 52/52 | 0,939 | 71,0 / 83,8 ms | 87,7 / 103,8 ms |
| `hybrid` (yeni varsayılan) | 44/52 | 52/52 | 52/52 | 0,920 | - | 16,5 / 27,3 ms |
| `hybrid` + rerank (10 aday) | 46/52 | 52/52 | 52/52 | 0,939 | 49,7 / 57,7 ms | 67,3 / 84,4 ms |
| `hybrid` + rerank (20 aday) | 46/52 | 52/52 | 52/52 | 0,939 | 73,8 / 91,9 ms | 91,4 / 115,3 ms |
| `hybrid` + rerank (30 aday) | 46/52 | 52/52 | 52/52 | 0,939 | 92,2 / 98,5 ms | 107,3 / 118,4 ms |
| `keyword` + rerank (20 aday) | 41/52 | 46/52 | 46/52 | 0,833 | 51,0 / 74,6 ms | 54,0 / 78,9 ms |

"Toplam": embedding + arama + reranker (cevap üretimi hariç). Her soru 2 kez çalıştırıldı.

- Reranker İsabet@1'i +2/+3 soru artırıyor (44 → 46; vektöre göre 43 → 46) ve bunu hangi aramanın üstüne konursa konsun yapıyor: vektör ve hibrit aynı noktaya (46/52) geliyor. Reranker'sız hibritte 1. sırada olmayan 8 sorunun 6'sı B kümesinin iki konuya ya da iki belgeye dayanan sorularıdır; reranker sonrası kalan 6 sorunun hangileri olduğuna bakılamadı.
- **Aday sayısı bu kümede fark etmiyor** (10, 20, 30 aynı sonuç): doğru belge zaten ilk 3'te. Gecikme adayla doğrusal artıyor (10 aday ~50 ms, 30 aday ~92 ms). Varsayılan 20: daha büyük kümelerde pay bırakır, 100 ms'nin altında kalır.
- Reranker aday kümesinde olmayanı geri getiremez: `keyword` + rerank İsabet@6'da 46/52'de kalıyor (anahtar kelime aramasının bulamadığı 6 soru). İsabet@1 ise 31 → 41'e çıkıyor.
- Cevap üretimi 2–10 saniye sürdüğü için ~75 ms'lik ek gecikme sohbette hissedilmez.

### GPU mu, CPU mu

| | GPU (`89-1.8` imajı, float16) | CPU (`cpu-1.8` imajı) |
|---|---|---|
| 10 / 20 / 30 aday, p50 | 55 / 74 / 97 ms | ölçülemedi (aşağıya bakın) |
| 10 / 20 / 30 aday, p95 | 73 / 95 / 118 ms | - |
| VRAM | yaklaşık 1,6 GB | 0 |
| Açılış (model indirildikten sonra) | ~10 sn | varsayılan ayarla 10 dakikadan uzun süre hazır olmadı |

GPU ölçümü servise doğrudan (`POST /rerank`, 5 soru × 6 tekrar) yapıldı. VRAM: `nvidia-smi` toplamı reranker başlamadan 1565 MiB, reranker ve `bge-m3` (664 MiB) yüklüyken 3864 MiB; fark yaklaşık 1,6 GB.

CPU denemesi başarısız oldu ve sayı üretmedi: `cpu-1.8` imajı bu modeli Candle arka ucuyla CPU'da çalıştırıyor (servis günlüğü: "Starting Bert model on Cpu"); varsayılan ayarla ısınma 10 dakikadan uzun sürdü ve bitmedi, `--max-batch-tokens 1024` ile açıldıktan sonra 10 adaylık tek istek 5 dakikada dönmedi. Bu deneme sırasında Docker Desktop'ın sanal makinesi bellek sınırına dayanıp yanıt vermez hale geldi (aynı anda başka çalışanların işleri de sürüyordu; payı ayrıştırılamadı). **Sonuç: bu makinede CPU reranker kullanılabilir değil; karar GPU.**

### Neden varsayılan kapalı

Reranker ölçülen en iyi sonucu veriyor ama `RERANK=false` bırakıldı:

- Ölçülen: sorgu genişletme deneyi sürerken (LLM, embedding ve reranker aynı anda kullanılırken) `nvidia-smi` toplamı 7886 MiB idi; bunun yaklaşık 1,5 GB'ı masaüstü. Yani üç model birlikte yaklaşık 6,3 GB tutuyor (reranker 1,6 + `bge-m3` 0,7 + kalan yaklaşık 4 GB `gemma3:4b`). O anda Ollama'da hangi modellerin yüklü olduğu ayrıca doğrulanamadı (GPU'yu başka çalışanlar da kullanıyordu), bu yüzden dağılım yaklaşıktır.
- Görev tanımına göre masaüstü uygulamaları 1–6 GB VRAM kullanıyor. Masaüstü 1,5 GB iken toplam ~7,9 GB ile rahat sığıyor; masaüstü 6 GB iken 6 + 6,3 = 12,3 GB ile 12 GB'ı aşıyor (reranker'sız 10,7 GB sığıyor). Aşınca Ollama modeli kısmen CPU'ya taşır ve cevaplar belirgin yavaşlar. "12 GB'a sığmayan yapılandırmayı varsayılan yapma" ölçütü en kötü durumda sağlanmadığı için açık bırakılmadı.
- Açmak tek ayar: `.env` içinde `RERANK=true` (ya da istek başına `options.rerank=true`). Boş VRAM 2 GB'tan fazlaysa açılması önerilir.

Servis kapalıyken: backend açılır, `rerank=true` istekleri reranker'sız tamamlanır, ize `extra.rerank = {"applied": false, "error": "..."}` yazılır. Bağlantı reddedilince 10 saniye boyunca yeniden denenmez (her istekte bekleme olmasın diye).

## 5. Sorgu genişletme

| Yapılandırma (52 soru) | İsabet@1 | İsabet@3 | İsabet@6 | MRR | genişletme p50 |
|---|---|---|---|---|---|
| `vector` / `none` | 43/52 | 52/52 | 52/52 | 0,913 | - |
| `vector` / `multi_query` (3 ek sorgu) | 38/52 | 52/52 | 52/52 | 0,859 | ~600 ms |
| `vector` / `hyde` | 43/52 | 52/52 | 52/52 | 0,913 | ~1200 ms |
| `hybrid` / `none` | 44/52 | 52/52 | 52/52 | 0,920 | - |
| `hybrid` / `multi_query` | 42/52 | 52/52 | 52/52 | 0,904 | ~600 ms |
| `hybrid` / `hyde` | 44/52 | 51/52 | 52/52 | 0,918 | ~1200 ms |

LLM `gemma3:4b`, sıcaklık 0. HyDE satırları özgün sorunun vektörünü de arıyor (`HYDE_KEEP_ORIGINAL=True`). HyDE'nin p95 gecikmesi 13 saniyeye çıktı (GPU'yu paylaşan başka işler ve model yüklemesi).

- **`multi_query` bu kümede zarar veriyor** (vektörde −5, hibritte −2 soru). Vektörde 1. sıradan düşen sorular: "Ağ geçidini fabrika ayarlarına döndürmek...", "XR-3100 endüstriyel monitörün garanti süresi...", "My work laptop was stolen...", "XR-2040 hangi pillerle çalışır...", "Ziyaretçilere hangi renkte yaka kartı takılıyor?"; hiçbir soru 1. sıraya çıkmadı. Olası neden (üretilen sorgular tek tek incelenmedi): sorular zaten net ve belgenin kelimelerine yakın; yeniden yazılmış biçimler özgün soruyla eşit oy kullandığı için, biraz daha genel üç sorgu bir keskin sorguyu bastırabiliyor.
- **HyDE nötr:** toplam aynı, ama kazandığı ve kaybettiği sorular farklı. Vektörde dört soruyu 1. sıraya çıkarıyor ("Aldığım cihazdan vazgeçtim...", "MK-SEC-2026-014 hangi sürümde giderildi?", "Ekip planının aylık ücreti nedir?", "Bir çalışan şirket kredi kartını kaybederse..."), dört soruyu 2. sıraya indiriyor ("XR-2040'ın pilleri yaklaşık kaç ay dayanır?", "My work laptop was stolen...", "Telefonuma uyarı mesajları düşmüyor...", "What is the MK-CAL-KIT used for?"). Olası neden: varsayımsal cevap doğru konuyu tutturduğunda cevap parçasına sorudan daha çok benziyor, yanlış ayrıntı uydurduğunda komşu belgeye kayıyor.
- İkisi de soru başına bir LLM çağrısı (0,6–1,2 sn) ekliyor.
- Eşitlik ağırlığını düşürmek (`expansion.VARIANT_WEIGHT`) ve yalnızca varsayımsal cevapla aramak (`HYDE_KEEP_ORIGINAL=False`) için ilk denemeler yapıldı ama ölçüm sırasında veritabanında başka çalışanların belgeleri vardı ve Ollama bir kez çöktü; o sayılar güvenilir olmadığı için buraya alınmadı. Yön: düşük ağırlık `multi_query`'yi biraz toparlıyor, yalnız HyDE belirgin kötüleştiriyor (bu yüzden özgün soru korunuyor).

**Seçilen: `query_expansion=none`.** Bu kümede kazanç yok, maliyet var. Genişletmenin işe yaraması beklenen durum bu kümede az: kısa, belirsiz ya da belgenin dilinden uzak sorular. Özellik istek başına açılabiliyor ve üretilen sorgular ize yazılıyor; kendi belgelerinizde denemek için `--preset expansion`.

## 6. İkinci vektör deposu: Qdrant

Mimari: PostgreSQL `chunks` tablosu doğruluk kaynağı. Qdrant'ta her parça bir nokta (kimlik = `chunks.id`), `dense` vektör (kosinüs) ve BM25 ağırlıklı `sparse` vektör taşır; metin Qdrant'a yazılmaz. Eşitleme belge işleme kodundan bağımsız: `chunks` üzerindeki tetikleyici `NOTIFY` gönderir, backend dinler ve kimlik karşılaştırarak eksikleri yazar, fazlaları siler (embedding yeniden hesaplanmaz, PostgreSQL'deki vektör kopyalanır).

Doğrulananlar (8011'deki geliştirme örneği):

- 30 parça açılışta eşitlendi; `POST /api/vector-stores/qdrant/rebuild` 30 noktayı 571 ms'de yeniden kurdu.
- Aynı soruda pgvector ve Qdrant aynı parçaları aynı benzerlik puanıyla döndürdü (ör. "XR-2040 pil omru": ilk parça 0,593).
- Qdrant'ın seyrek araması ile PostgreSQL'deki BM25 sorgusu aynı puanı verdi (aynı soruda ilk iki parça 7,818 ve 7,094): iki tarafta formül ve kökler aynı.
- Qdrant'ın kendi hibriti (`native_hybrid`: yoğun + seyrek, sunucuda RRF) çalışıyor.

### Ölçüm: iki depo, 52 soru (26 Aralık 2026, lead)

Komut: `bench_retrieval --preset stores --preset ef --repeat 3`. İlk ölçümün ham çıktısı (eski sayım, Qdrant düzeltmesinden önce): [evaluation-runs/bench-stores-hnsw.txt](evaluation-runs/bench-stores-hnsw.txt).

Aşağıdaki tablo iki düzeltmeden sonraki ölçümdür: betik artık çok belgeli sorularda beklenen belgelerin hepsini sayıyor (`scripts/eval.py` ile aynı sayım) ve Qdrant istemcisi sıkıştırma istemiyor. İsabetler tek çalıştırmadan, süreler `--repeat 3` ölçümünden.

| Yapılandırma | İsabet@1 | İsabet@3 | MRR | Arama p50 / p95 (ms) |
|---|---|---|---|---|
| pgvector / vector | 49/52 | 52/52 | 0,971 | 2,5 / 3,5 |
| qdrant / vector | 49/52 | 52/52 | 0,971 | 3,7 / 5,3 |
| pgvector / hybrid | 50/52 | 52/52 | 0,981 | 3,0 / 5,2 |
| qdrant / hybrid (uygulama tarafında RRF) | 50/52 | 52/52 | 0,981 | 4,3 / 6,1 |
| qdrant / hybrid (Qdrant'ın kendi hibriti) | 43/52 | 51/52 | 0,901 | 5,7 / 8,0 |

- **İsabet aynı:** iki depo aynı embedding ve aynı uzaklık ölçüsüyle aynı sıralamayı veriyor (beklenti doğrulandı). Sayılar `scripts/eval.py` taban çizgisiyle de aynı (hibrit 50/52, vektör 49/52).
- **Qdrant'ın kendi hibriti daha kötü** (43/52'ye karşı 50/52): sunucudaki RRF ağırlıksız; uygulama tarafındaki ağırlıklı RRF'in (anahtar kelime 0,3) kazancı orada yok.
- **Qdrant ilk ölçümde yaklaşık 45 ms daha yavaştı; nedeni bulundu ve giderildi.** Qdrant sıkıştırılmış (gzip) cevabı iki parçada yazıyor; istemci ikinci parçayı beklerken TCP gecikmeli onay (delayed ACK) devreye giriyor ve her istek yaklaşık 40 ms bekliyordu. Sunucunun kendi süresi 0,6 ms idi; 5 sonuçluk (tek parçaya sığan) istek 2 ms, 30 sonuçluk istek 44 ms sürüyordu. İstemci artık sıkıştırma istemiyor (`accept-encoding: identity`); arama p50 45,5 ms'den 3,7 ms'ye indi.
- `ef_search` 10 / 40 / 200 hiçbir sonucu değiştirmedi: 30 parçada iki depo da fiilen tam tarama yapıyor.

### Ölçüm: HNSW parametreleri, 10.000 sentetik vektör

Komut: `bench_hnsw` (1024 boyut, 100 küme, 100 sorgu, recall@10). Seçilmiş satırlar; tamamı ham çıktıda.

| Depo | m / ef_construction | ef_search | Kurulum (sn) | recall@10 | p50 (ms) |
|---|---|---|---|---|---|
| pgvector | tam tarama | – | – | 1,000 | 24,1 |
| pgvector | 8 / 32 | 10 | 1,4 | 0,797 | 0,67 |
| pgvector | 8 / 32 | 40 | 1,4 | 0,969 | 0,97 |
| pgvector | 16 / 64 | 10 | 3,2 | 0,978 | 0,72 |
| pgvector | 16 / 64 | 40 | 3,2 | 1,000 | 0,93 |
| pgvector | 32 / 128 | 40 | 11,4 | 1,000 | 1,13 |
| qdrant | tam tarama | – | – | 1,000 | 5,3 |
| qdrant | 8 / 32 | 10 | 8,4 | 0,784 | 2,00 |
| qdrant | 16 / 64 | 40 | 8,3 | 0,999 | 2,15 |
| qdrant | 16 / 64 | 100 | 8,3 | 1,000 | 1,95 |

- HNSW, 10.000 vektörde pgvector tam taramasını 24 ms'den 1 ms'nin altına indiriyor; karşılığı düşük `m` ve `ef_search` ile kaçan komşular (m=8, ef=10: recall 0,80).
- Varsayılanlar (m=16, ef_construction=64, ef_search=40) iki depoda da recall ≥ 0,999 veriyor; m=32 kurulumu 3–4 kat uzatıyor ve bu boyutta kazanç getirmiyor.
- Veri sentetiktir (kümelenmiş rastgele vektörler); gerçek belge embedding'lerinde sayılar farklı olabilir.

### pgvector araması: tek SQL yerine üç sorgu

Birden çok sorguyu ve ikinci depoyu taşıyabilmek için birleştirme SQL'den Python'a alındı; hibrit arama artık üç sorgu (vektör adayları, anahtar kelime adayları, parça metinleri; ilk ikisi eşzamanlı). Arama aşaması gecikmesi (p50 / p95): dalga 0 tek SQL 2,4 / 3,2 ms (A kümesi) → şimdi 3,1 / 5,8 ms (52 soru). Embedding (12–19 ms) ve cevap üretimi yanında önemsiz.

## Varsayılanlar ve gerekçeleri

| Ayar | Değer | Neden |
|---|---|---|
| `mode` | `hybrid` | Yeni ağırlıklarla vektörden kötü değil (A: 28'e 27; 52 soruda 44'e 43) ve kod/ürün adı içeren sorularda anahtar kelime hakemliği korunuyor. |
| `rrf_k`, `keyword_weight` | 2, 0,3 | İki kümede de en iyi bölgenin içinde; anlamı açıklanabilir (bölüm 2). |
| `keyword_ranker` | `ts_rank_cd` | BM25 kazancı kanıtlanmadı, 3 kat yavaş. |
| `candidates` | 30 | Değiştirilmedi; küme 30 parça olduğu için bu kümede etkisi ölçülemez. |
| `rerank` | kapalı (`RERANK=false`) | En iyi sonucu veriyor (+2–3 soru, ~75 ms) ama en kötü durumda VRAM'e sığmıyor; tek ayarla açılır. |
| `rerank_candidates` | 20 | 10–30 arası aynı sonuç; 20 daha büyük kümeler için pay bırakır, <100 ms. |
| `query_expansion` | `none` | `multi_query` zarar veriyor, `hyde` nötr; ikisi de 0,6–1,2 sn ekliyor. |
| `vector_store` | `pgvector` | Doğruluk kaynağı, ek servis gerektirmez; Qdrant karşılaştırması tamamlanmadı. |

## Bu ölçümlerin sınırları

- 52 soru ve 30 parça. Ayarlar A kümesinde seçildi, B'de doğrulandı; yine de aynı 10 belge. Başka belgelerde en iyi ağırlıklar farklı çıkabilir.
- Belge düzeyinde isabet: doğru belgeden yanlış parça da isabet sayılır. Reranker'ın asıl faydası (doğru parçayı öne almak) bu ölçütle görülmez.
- Cevap kalitesi ölçülmedi (değerlendirme çalışanının LLM hakemi bunun için).
- Gecikmeler paylaşılan GPU ve veritabanında, az tekrarla alındı.
