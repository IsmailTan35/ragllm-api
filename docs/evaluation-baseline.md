# Değerlendirme taban çizgisi

> **Durum: eksik.** Ölçümler sürerken Docker motoru çöktü (26 Aralık 2026). Bu dosyada yalnızca gerçekten ölçülmüş sayılar vardır; geri kalan her şey "ölçülmedi" olarak işaretlidir ve Docker geri geldiğinde doldurulacaktır. Tanımlar için bkz. [eval/README.md](../eval/README.md).

Ortam: 10 belge, 30 parça (`CHUNK_SIZE=1200`), embedding `bge-m3`, cevap ve hakem modeli `gemma3:4b`, K=6.

## Ölçülenler

### Özgün 30 soru, yalnızca arama (eski komut biçimi, 8013 konteyneri)

| Ne zaman / nasıl | Mod | İsabet@6 | MRR |
|---|---|---|---|
| Dalga 1 başında, veritabanında yalnızca 10 değerlendirme belgesi, özgün betik | `vector` | 30/30 | 0,950 |
| aynı | `hybrid` | 29/30 | 0,829 |
| aynı | `keyword` | 24/30 | 0,700 |
| Arama çalışanının değişikliklerinden sonra, veritabanında başka çalışanların 11 test belgesi varken, yeni betik | `vector` | 30/30 | 0,917 |
| aynı an, `--scope` ile (arama 10 değerlendirme belgesiyle sınırlı) | `vector` | 30/30 | 0,950 |
| aynı an, `--scope` ile | `hybrid` | 30/30 | 0,967 |

Yorum:

- İlk üç satır dalga 0 taban çizgisiyle birebir aynıdır (hibrit 29/30, MRR 0,829).
- `vector` modunun `--scope` olmadan 0,917'ye düşmesi kod değişikliğinden değil, ortak veritabanına yüklenen test belgelerinden kaynaklanıyor (ör. `izin-politikasi.md` test dosyası izin sorularında 1. sıraya giriyor). `--scope` ile aynı an 0,950 ölçüldü. Karşılaştırılabilir ölçüm için `--scope` (API'de `scope_to_dataset`) kullanılmalı.
- Hibritin 0,829 → 0,967 (ve 29/30 → 30/30) yükselişi arama çalışanının hibrit varsayılanlarındaki değişikliğin sonucudur; tek ölçümdür ve 60 soruluk kümede doğrulanmadı.
- `--scope` olmadan aynı ölçümde (vector, test belgeleri varken): İsabet@1 25/30, İsabet@3 30/30, nDCG 0,939.

### Gözlem (ölçüm değil)

Dört soruluk bir denemede kurala dayalı kontrol, brief'te anlatılan hatayı yakaladı: "İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?" sorusunda doğru parça 1. sıradaydı, model "22 iş günü" dedi (doğrusu 16); kural `wrong_fact` etiketi verdi, hakem doğruluk için `incorrect`, sadakat için `faithful` dedi. Aynı denemede hakem, yalnızca "belgelerde bulunmuyor" diyen bir cevaba uydurma bir gerekçeyle `unfaithful` dedi; bunun üzerine salt çekimser cevaplar kuralla sadık sayılır hale getirildi ve sadakat kontrolü iki adımlı yapıldı (önce yalnızca atıf yapılan parçalar). Bu değişikliklerin etkisi **ölçülmedi**.

## Ölçülmeyenler

| Başlık | Durum |
|---|---|
| 60 soruda varsayılan yapılandırmayla tam çalıştırma (arama + cevap kalitesi) | ölçülmedi (çalıştırma başlatıldı, Docker çökünce sonuç alınamadı) |
| Soru türüne göre kırılım (60 soru) | ölçülmedi |
| Üç arama modu × `top_k` 3/6/12 karşılaştırması | ölçülmedi |
| Arama doğru olduğu halde cevabın yanlış olduğu soru sayısı | ölçülmedi |
| En sık hata türleri ve örnekleri | ölçülmedi |
| Aşama gecikmeleri (p50/p95) | ölçülmedi (30 soruluk tek arama ölçümü var: embedding p50 22 ms, arama p50 2,2 ms; GPU paylaşımlıydı, tek ölçüm) |
| Hakem güvenilirliği (elle etiketli örneklerle uyum oranı) | ölçülmedi; `eval/judge-calibration.jsonl` henüz oluşturulmadı (etiketlenecek gerçek cevaplar tam çalıştırmadan gelecekti) |

## Docker geri geldiğinde

1. `Get-Content eval\questions.jsonl -Encoding utf8 | docker exec -i ragllm-dev-eval python -m scripts.eval --scope --answers --save --dataset mavikuyu-60 --name "taban: varsayılan"`
2. `... python -m scripts.eval --scope --grid mode=hybrid,vector,keyword --grid top_k=3,6,12 --save --dataset mavikuyu-60 --name "mod x top_k"`
3. Tam çalıştırmanın cevaplarından 20–30 tanesini elle etiketleyip bozulmuş örneklerle birlikte `eval/judge-calibration.jsonl` dosyasını yazmak, `--judge-check` ile uyumu ölçmek.
4. Bu dosyayı ölçülen sayılarla doldurmak.
