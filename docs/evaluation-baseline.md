# Değerlendirme taban çizgisi

Ölçüm tarihi: 26 Aralık 2026. Tanımlar için bkz. [eval/README.md](../eval/README.md). Ham raporlar: [evaluation-runs/baseline-60.md](evaluation-runs/baseline-60.md) (soru soru sonuçlar ve cevaplar) ve [evaluation-runs/grid-mode-topk.md](evaluation-runs/grid-mode-topk.md).

Ortam: 10 belge, 30 parça (`CHUNK_SIZE=1200`), embedding `bge-m3`, cevap ve hakem modeli `gemma3:4b`, RTX 4070 Ti. Arama `--scope` ile 10 değerlendirme belgesiyle sınırlıdır. Her satır **tek çalıştırmadır**; tekrar edilip dağılımı ölçülmedi, bu yüzden 1–2 soruluk farklar gürültü sayılmalıdır.

## Özet

- **Hakemin doğruluk kararı insan etiketiyle %96 uyumlu, sadakat kararı güvenilmez** (kappa 0,40); ayrıntı aşağıda.
- **Daha büyük cevap modeliyle doğruluk %75'ten %93–95'e çıkıyor** (`bonsai-2:9b`, `qwen3:8b`; aynı arama, tek çalıştırma). Ayrıntı: "Cevap modeli karşılaştırması".
- **Arama güçlü, darboğaz cevap modeli.** Doğru belge 52 sorunun 52'sinde ilk 3 parçada; cevap ise cevaplanabilir 52 sorunun 39'unda doğru (%75).
- Bağlam cevabı içerdiği halde cevabın yanlış olduğu soru: **10 / 49**.
- Atıflar zayıf: cevapların %88'i kaynak gösteriyor ama atıf yalnızca %58'inde doğru parçayı işaret ediyor.
- Hibrit arama artık vektörden kötü değil (dalga 0'da kötüydü), ama farkı da 1 soru.

## Arama (60 soruluk küme; beklenen belgesi olan 52 soru)

Varsayılan yapılandırma: `mode=hybrid`, `top_k=6`, `rrf_k=2`, ağırlık 1,0 / 0,3, `rerank=false`.

| Metrik | Değer |
|---|---|
| İsabet@1 | 50/52 (%96) |
| İsabet@3 | 52/52 (%100) |
| İsabet@6 | 52/52 (%100) |
| MRR | 0,981 |
| nDCG@6 (belge) | 0,986 |
| Recall@6 (beklenen belgeler) | 1,000 |
| Cevabı içeren **parça** ilk 6'da | 49/52 (%94) |

### Mod × top_k

| Mod | top_k | İsabet@1 | İsabet@K | MRR | Cevabı içeren parça bağlamda |
|---|---|---|---|---|---|
| hybrid | 3 | 50/52 | 52/52 | 0,981 | 47/52 (%90) |
| hybrid | 6 | 50/52 | 52/52 | 0,981 | 49/52 (%94) |
| hybrid | 12 | 50/52 | 52/52 | 0,981 | 52/52 (%100) |
| vector | 3 | 49/52 | 52/52 | 0,971 | 47/52 (%90) |
| vector | 6 | 49/52 | 52/52 | 0,971 | 49/52 (%94) |
| vector | 12 | 49/52 | 52/52 | 0,971 | 52/52 (%100) |
| keyword | 3 | 35/52 | 43/52 | 0,734 | 35/52 (%67) |
| keyword | 6 | 35/52 | 44/52 | 0,739 | 40/52 (%77) |
| keyword | 12 | 35/52 | 47/52 | 0,745 | 43/52 (%83) |

Okuma:

- Belge düzeyinde isabet `top_k=3`'te bile tam; `top_k`'yı büyütmenin kazancı **parça** düzeyinde: cevabı içeren parça 3'te %90, 12'de %100 bağlama giriyor. Bunun cevap doğruluğuna etkisi ölçülmedi (daha uzun bağlam küçük modeli zorlayabilir).
- Yalnızca anahtar kelime araması 52 sorunun 5–9'unda belgeyi hiç bulamıyor; diller arası ve farklı kelimelerle sorulan sorular bu modda bulunamaz.

### Özgün 30 soru (dalga 0 ile karşılaştırma)

| Durum | Mod | İsabet@6 | MRR |
|---|---|---|---|
| Dalga 0 | hybrid (k=60, ağırlık 1:1) | 29/30 | 0,829 |
| Dalga 0 | vector | 30/30 | 0,950 |
| Dalga 0 | keyword | 24/30 | 0,700 |
| Dalga 1 sonu | hybrid (yeni varsayılan) | 30/30 | 0,967 |
| Dalga 1 sonu | vector | 30/30 | 0,950 |

Yeni hibrit ağırlıkları bu 30 soruya bakılarak seçildi; aynı sorularda iyi çıkması beklenir. Ayrı tutulan sorularla bağımsız doğrulama için bkz. [retrieval-experiments.md](retrieval-experiments.md).

## Cevap kalitesi (60 soru, varsayılan yapılandırma)

| Metrik | Değer |
|---|---|
| Doğruluk (nihai; cevapsız sorular dahil) | 45/60 (%75) |
| Doğruluk (cevaplanabilir sorular) | 39/52 (%75) |
| Hakem: doğru | 38/52 (%73) |
| Hakem: bağlama sadık | 54/60 (%90) |
| Kural: cevaptaki tüm sayılar bağlamda var | 60/60 (%100) |
| Kaynak gösterilen cevaplar | 46/52 (%88) |
| Atıf doğru parçayı gösteriyor | 30/52 (%58) |
| Cevapsız sorularda çekimser kalma | 6/8 (%75) |
| Cevaplanabilir soruda yersiz "bilgi yok" | 6/52 (%12) |
| Cevap dili = soru dili | 58/58 (%100) |

### Soru türüne göre

| Tür | Soru | İsabet@1 | Doğruluk | Atıf doğru |
|---|---|---|---|---|
| aynı kelimelerle | 7 | 7/7 | 7/7 (%100) | 5/7 |
| farklı kelimelerle | 6 | 5/6 | 5/6 (%83) | 4/6 |
| çekim ekli | 6 | 6/6 | 5/6 (%83) | 3/6 |
| çok parçalı | 5 | 5/5 | 3/5 (%60) | 3/5 |
| çok belgeli | 8 | 8/8 | 5/8 (%62) | 3/8 |
| kod / numara | 8 | 7/8 | 4/8 (%50) | 3/8 |
| cevapsız | 8 | – | 6/8 (%75) | – |

Diller arası 12 sorunun satırı ham raporda yer alır. Türlerin soru sayısı küçük (5–12); oranlar kabaca yön gösterir.

### Hata türleri

| Hata türü | Soru |
|---|---|
| atıf yanlış parçayı gösteriyor ya da geçersiz | 16 |
| bilgi bağlamda olduğu halde "belgelerde yok" dendi | 6 |
| hakem: cevap bağlamla desteklenmiyor | 6 |
| bağlam doğru, aktarılan bilgi yanlış ya da yok | 3 |
| arama cevabı içeren parçayı getirmedi | 3 |
| cevapsız soruya cevap uyduruldu | 2 |
| cevap eksik | 1 |

Bir soru birden çok etiket alabilir. Örnekler:

- **Yanlış bilgi:** "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?" → model "22 iş günü" dedi (doğrusu 16; doğru parça 1. sıradaydı, model tablonun yanlış satırını okudu).
- **Uydurma:** "How much does the Enterprise (Kurumsal) cloud plan cost per month?" → "249 TL" (belgede yalnızca Takım planının fiyatı var).
- **Yersiz çekimserlik:** "MK-SEC-2026-014 hangi sürümde giderildi?" → "Bu bilgi yüklenen belgelerde bulunmuyor." (cevap bağlamdaydı: 4.1.3).
- **Parça kaçtı:** "XR-2040'ın boyutları ve ağırlığı nedir?" → doğru belge geldi ama boyutları içeren parça ilk 6'ya girmedi; model XR-3100'ün boyutlarını verdi.
- **Konu dışı cevap:** "Babalık izni ve taşınma izni kaçar gündür?" → model iade koşullarını anlattı. Nedeni incelenmedi.

### Gecikme (60 soru; GPU'da hakem çağrılarıyla aynı anda, yani iyimser değil)

| Aşama | p50 | p95 |
|---|---|---|
| Soru embedding'i | 61 ms | 1034 ms |
| Veritabanı araması | 5 ms | 21 ms |
| İlk token | 3,9 sn | 7,2 sn |
| LLM (cevabın tamamı) | 7,9 sn | 26,0 sn |
| Hattın tamamı | 8,2 sn | 26,1 sn |

Bu sayılar etkileşimli kullanımdaki sürelerden belirgin biçimde yüksek: çalıştırma sırasında cevap ve hakem aynı modeli sırayla kullandı ve ekran kartı başka uygulamalarla paylaşımlıydı. Etkileşimli kullanımda sıcak modelde ilk token 0,3–0,5 sn ölçülmüştü (dalga 0 smoke testi).

## Cevap modeli karşılaştırması

Aynı 60 soru, aynı arama (hibrit varsayılan, `top_k=6`, kümenin belgeleriyle sınırlı), yalnızca cevap modeli değişti. Hakem üç çalıştırmada da `gemma3:4b`. Her model tek çalıştırma (26 Aralık 2026); kayıtlı çalıştırmalar: "taban: hibrit varsayilan", "model: bonsai-2:9b", "model: qwen3:8b".

| Ölçüt | `gemma3:4b` (varsayılan) | `bonsai-2:9b` | `qwen3:8b` |
|---|---|---|---|
| Doğruluk, tüm sorular (kural + çekimserlik) | 45/60 (%75) | 57/60 (%95) | 56/60 (%93) |
| Cevaplanabilir sorularda doğru | 39/52 | 49/52 | 48/52 |
| Hakem: doğru | 38/52 | 48/52 | 45/52 |
| Cevapsız soruda çekimser | 6/8 | 8/8 | 8/8 |
| Yanlış çekimserlik | 6/52 | 3/52 | 3/52 |
| Atıf doğru parçayı gösteriyor | 30/52 | 45/52 | 47/52 |
| Bağlam doğru, cevap yanlış | 10/49 | 0/49 | 1/49 |
| Modelin Ollama'daki boyutu | 3,4 GB | 3,2 GB | 5,2 GB |

Okuma:

- **Darboğaz cevap modeliydi; daha büyük model bunu kapatıyor.** Arama üç çalıştırmada aynı (İsabet@1 50/52). Küçük modelin bağlam doğruyken yanıldığı 10 sorunun tamamı `bonsai-2:9b` ile doğru: yanlış tablo satırı (2 yıllık izin 22 yerine 16 gün), konu dışı cevap (babalık ve taşınma izni), uydurulan fiyat (Kurumsal plan) düzeldi.
- **Kalan hataların kaynağı arama.** İki büyük modelde de yanlış çekimser kalınan 3 soru, cevabı içeren parçanın ilk 6'ya girmediği 3 sorudur (mor ışık, XR-2040 boyutları, IP sınıfları). Model burada "belgelerde yok" diyerek doğru davranıyor; düzeltilecek yer `top_k` ya da parçalama.
- İki büyük model arasındaki fark (57'ye 56) bu küme boyutunda anlamlı değildir.

Sınırlar:

- Tek çalıştırma; `temperature=0.2` ile tekrarlar arasında birkaç soru oynayabilir.
- Hakem sayıları için bkz. aşağıdaki güvenilirlik bölümü; sadakat satırı bu yüzden tabloya alınmadı.
- **Gecikme karşılaştırılmadı.** Taban çalıştırması ekran kartı başka bir projeyle paylaşılırken, diğer ikisi kart boşken alındı; kayıtlı süreler birbirine göre okunmamalıdır. `qwen3:8b` cevaptan önce "düşünme" adımı yapar.
- `bonsai-2:9b` ve `qwen3:8b` bu makinede başka bir proje için indirilmişti; `docker compose up` bunları kendiliğinden indirmez. Varsayılan model `gemma3:4b` olarak bırakıldı. Denemek için modeli indirin ve Ayarlar sayfasından ya da `LLM_MODEL` ile seçin.

## Hakem güvenilirliği

`eval/judge-calibration.jsonl`: 71 örnek. 59'u yukarıdaki taban çalıştırmasının gerçek cevapları, 12'si doğru bir cevaptaki sayının bilerek değiştirildiği bozulmuş cevaplar. Ham çıktı: [evaluation-runs/judge-check.txt](evaluation-runs/judge-check.txt). Hakem modeli `gemma3:4b`, tek çalıştırma.

| Karar | Uyum | Cohen kappa | Örnek |
|---|---|---|---|
| Doğruluk (doğru / doğru değil) | %96 | 0,92 | 71 |
| Doğruluk (4 sınıf) | %94 | 0,91 | 71 |
| Bağlama sadakat (sadık / sadık değil) | %71 | 0,40 | 41 |

Okuma:

- **Doğruluk kararı kullanılabilir.** 71 örnekte 3 uyuşmazlık: hakem doğru bir cevabı "kaynak işareti içeriyor" diye yanlış saydı, doğru cevaba eklenen fazladan (ve doğru) bir ayrıntıyı hata saydı, yalnızca sorudaki kodu tekrar eden bir cevabı doğru saydı.
- **Sadakat kararı güvenilir değil** (kappa 0,40). İki ayrı hata türü var:
  - Sayısı değiştirilmiş ya da yanlış ürüne atfedilmiş cevaplara "bağlamla destekleniyor" dedi (16 örneğin 5'i; ör. garanti 36 ay yerine 24 ay yazan cevap). Sayı hatalarını yakalamak için hakem yerine kurala dayalı sayı denetimi kullanılmalı.
  - Yalnızca "belgelerde bulunmuyor" diyen cevapların 7'sine, cevapta olmayan iddialar uydurarak "sadık değil" dedi. Değerlendirme çalıştırmasında salt çekimser cevaplar hakeme sorulmadan sadık sayılıyor; bu sınama o kuralı atladığı için hata burada görünüyor.
- Sonuç: taban çizgisindeki "Hakem: bağlama sadık %90" satırı **güvenilmez**; "Kural: cevaptaki tüm sayılar bağlamda var" satırı hakemden bağımsızdır.

Etiketlerin sınırı:

- Etiketleri bir insan değil, projeyi yürüten model (lead) verdi; her cevap referans cevapla karşılaştırılarak okundu.
- Doğruluk etiketleri verilirken hakemin o cevaba verdiği karar da görünüyordu; bu, uyumu olduğundan yüksek gösterebilir.
- "Sadık" etiketlerinde bağlamın tamamı okunmadı: cevabın referansla aynı bilgiyi verdiği ve cevaptaki sayıların bağlamda geçtiği (betikle) denetlendi.
- Dosya `scripts/make_judge_calibration.js` ile üretildi (etiketler betiğin içindedir).

## Ölçülmeyenler

| Başlık | Durum |
|---|---|
| Reranker, sorgu genişletme ve `top_k` değişikliğinin **cevap** doğruluğuna etkisi | ölçülmedi (yalnızca arama metrikleri var) |
| Aynı yapılandırmanın tekrarlı çalıştırmalardaki dağılımı | ölçülmedi |

## Yeniden üretme

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --scope --answers --save --dataset mavikuyu-60 --name "taban"
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --scope --grid mode=hybrid,vector,keyword --grid top_k=3,6,12 --save --dataset mavikuyu-60 --name "mod x top_k"
```

İlk komut bu makinede yaklaşık 30 dakika sürdü (1827 sn).
