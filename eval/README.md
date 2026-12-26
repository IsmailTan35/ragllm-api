# Değerlendirme kümesi

Bu klasör, hattın iki şeyini ölçmek için küçük bir sınama kümesi içerir: **arama doğru parçayı buluyor mu** ve **model o parçadan doğru, kaynaklı cevap üretiyor mu**.

- `docs/`: hayali "Mavikuyu Teknoloji" şirketine ait 10 belge (5 Türkçe, 5 İngilizce).
- `questions.jsonl`: 60 soru. İlk 30 satır dalga 0'ın sorularıdır (metinleri, beklenen belgeleri ve sıraları aynıdır; taban çizgisiyle karşılaştırma için).
- `judge-calibration.jsonl`: LLM hakemini sınamak için elle etiketlenmiş cevaplar. 71 örnek; ölçülen uyum için bkz. taban çizgisi belgesi.

Ölçüm mantığı `app/evaluation/` altındadır; komut satırı `scripts/eval.py`, API `app/routers/evaluation.py` ([docs/api/evaluation.md](../docs/api/evaluation.md)). Ölçülmüş taban çizgisi: [docs/evaluation-baseline.md](../docs/evaluation-baseline.md).

## Soru biçimi

Her satır bir JSON nesnesidir. Yalnızca `question` zorunludur; eski biçim (`question` + `expected_file`) aynen geçerlidir.

| Alan | Anlamı |
|---|---|
| `question` | Soru metni |
| `expected_file` | Cevabı içeren belgenin dosya adı. Cevapsız sorularda `null`. Çok belgeli sorularda ilk belge (eski betik yalnızca bunu okur) |
| `expected_files` | Cevabı birden çok belgede olan sorularda tüm belgeler |
| `expected_page` | İsteğe bağlı sayfa numarası (bu belgelerde sayfa yok, kullanılmadı) |
| `expected_answer` | Belge okunarak doğrulanmış kısa referans cevap |
| `type` | Soru türü (aşağıdaki tablo) |
| `lang` | Sorunun dili (`tr` / `en`); verilmezse metinden tahmin edilir |
| `answerable` | `false`: cevap belgelerde yok, beklenen davranış modelin bunu söylemesi |
| `key_facts` | Cevapta geçmesi gereken sayı, kod ya da ifadeler. Her öğe bir seçenek listesidir: `[["36", "3 yıl"], ["12"]]` = (36 ya da "3 yıl") ve 12. Verilmezse referans cevaptaki sayı ve kodlar kendiliğinden çıkarılır; `[]` verilirse kural uygulanmaz, karar hakeme kalır |
| `evidence` | Cevabı içeren parçayı tanıtan, belgeden birebir alıntılar. Parça düzeyinde ölçüm ve atıf kontrolü için |
| `id` | Sorunun kısa adı (`q01`...) |

### Soru türleri

| `type` | Anlamı | Soru |
|---|---|---|
| `same_words` | Belgedeki kelimelerle sorulmuş | 7 |
| `paraphrase` | Farklı kelimelerle sorulmuş ("şifre" ↔ "parola") | 6 |
| `code` | Ürün kodu, hata kodu, sürüm numarası | 8 |
| `cross_lingual` | Türkçe soru–İngilizce belge ya da tersi | 12 |
| `inflected` | Çekim ekli / türemiş kelimelerle ("kullanmadığım izinlerimin") | 6 |
| `multi_part` | Aynı belgeden iki ayrı bilgi | 5 |
| `multi_doc` | Cevabın yarısı bir belgede, yarısı başka belgede | 8 |
| `unanswerable` | Cevap belgelerde yok (bazıları tuzak: "annelik izni" sorulur, belgede yalnızca babalık izni vardır) | 8 |

Bir soru birden çok türe girebilir (ör. Türkçe sorulmuş bir kod sorusu); etiket, sorunun asıl zorluğunu gösterir.

## Çalıştırma

Komutlar PowerShell içindir ve `ragllm-api` klasöründen çalıştırılır. Servisler ayakta ve `eval\docs` içindeki 10 belge yüklü olmalıdır:

```powershell
Get-ChildItem eval\docs -File | ForEach-Object { curl.exe -s -F "files=@$($_.FullName)" http://localhost:8000/api/documents }
```

Önce PowerShell'in Docker'a UTF-8 göndermesini sağlayın. Windows PowerShell 5.1 varsayılan olarak ASCII gönderir; bu ayar olmadan `ş`, `ğ`, `ı` gibi harfler `?` olur ve ölçüm yanlış çıkar.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

### Yalnızca arama (hızlı, LLM çağrılmaz)

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 3
```

Dalga 0 taban çizgisiyle karşılaştırmak için yalnızca özgün 30 soruyu verin:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 -TotalCount 30 | docker compose exec -T backend python -m scripts.eval --mode vector
```

### Arama + cevap kalitesi (LLM ve hakem; 60 soru için birkaç dakika)

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --answers
```

### Bayraklar

| Bayrak | Anlamı |
|---|---|
| `--mode {hybrid,vector,keyword}` | Arama modu (varsayılan `hybrid`) |
| `--top-k N` | Bakılan / modele verilen parça sayısı (varsayılan `TOP_K`) |
| `--option ANAHTAR=DEĞER` | Herhangi bir `RagOptions` alanı; tekrarlanabilir. `--option rerank=true --option query_expansion=hyde` |
| `--answers` | Cevap da üret ve cevap kalitesini ölç |
| `--no-judge` | LLM hakemini çalıştırma; yalnızca kurala dayalı kontroller |
| `--judge-model MODEL` | Hakem modeli (varsayılan `LLM_MODEL`) |
| `--limit N`, `--types a,b` | Yalnızca ilk N soru / yalnızca bu türler |
| `--scope` | Aramayı girdideki beklenen belgelerle sınırla (veritabanında başka belgeler varsa ölçüm bozulmasın) |
| `--grid ANAHTAR=D1,D2` | Deney matrisi ekseni; tekrarlanabilir. Eksenlerin çarpımı sırayla çalışır, tek tabloda özetlenir |
| `--save`, `--name AD`, `--dataset AD` | Sonuçları veritabanına kaydet (arayüzden ve API'den görülür, karşılaştırılır) |
| `--format {text,json,markdown}` | Çıktı biçimi |
| `--judge-check` | stdin'deki elle etiketli örneklerle hakemin uyumunu ölç |

Örnek: üç modu ve üç `top_k` değerini tek komutla karşılaştırmak ve kaydetmek:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --grid mode=hybrid,vector,keyword --grid top_k=3,6,12 --save --dataset mavikuyu-60 --name "mod x top_k"
```

`RagOptions` içinde olmayan bir seçenek ya da geçersiz bir değer istenirse o yapılandırma **atlanır**, nedeni tabloya yazılır ve diğerleri çalışmaya devam eder.

## Çıktı nasıl okunur

Her soru için doğru belgeden gelen ilk parçanın sırası (`sıra 2`), `BULUNAMADI` ya da (beklenen belgesi olmayan sorularda) `cevapsız` yazılır. `--answers` ile ikinci sütun cevabın doğru olup olmadığını, satır sonundaki `<...>` hata etiketlerini gösterir. Metin çıktısının **son dört satırı** eski betikle aynıdır: `Mod`, `Soru sayısı`, `İsabet@K`, `MRR`.

### Arama metrikleri

Beklenen belgesi olan sorular üzerinden hesaplanır (cevapsız sorular arama metriklerine girmez).

| Metrik | Anlamı |
|---|---|
| İsabet@1 / @3 / @K | Beklenen belgelerden biri ilk 1 / 3 / K parça içinde mi. K, `--top-k` değeridir; K < 3 ise İsabet@3, İsabet@K ile aynıdır |
| MRR | `1 / sıra` ortalaması (1. sıra = 1, 2. sıra = 0,5, bulunamadı = 0) |
| nDCG@K | Belge düzeyinde. Sonuç listesi belgelere indirgenir (her belge ilk göründüğü yerde bir kez), beklenen belgelerin kazancı 1'dir. Çok belgeli sorularda iki belgenin de üstte olmasını ödüllendirir |
| Recall@K | Beklenen belgelerden kaçının ilk K içinde olduğu. Tek belgeli sorularda İsabet@K ile aynıdır; `multi_doc` sorularında 0, 0,5 ya da 1 olur |
| Cevabı içeren parça / bağlam tam | **Parça** düzeyinde: `evidence` alıntısını içeren parça ilk K içinde mi (en az biri / hepsi). Doğru belgeden yanlış parça gelirse belge isabeti sayılır ama bu sayılmaz |
| Aşama süreleri | Hattın yazdığı her `*_ms` süresinin p50 ve p95 değeri (`embed_ms`, `search_ms`, `rerank_ms`, `llm_ms`...). GPU paylaşıldığında gürültülüdür |

### Cevap kalitesi

| Ölçüm | Nasıl |
|---|---|
| Doğruluk | **Kural:** `key_facts` içindeki her sayı/kod/ifade cevapta geçiyor mu (`14`, `140` içinde aranmaz; `1.500` = `1,500` = `1500`; "üç" = 3). **Hakem:** LLM, cevabı referans cevapla karşılaştırır (`correct` / `partial` / `incorrect` / `abstained`). Nihai karar: anahtar bilgi varsa kural, yoksa hakem; cevapsız soruda çekimser kalmak |
| Bağlama sadakat | **Hakem:** cevaptaki her iddia getirilen parçalarda var mı. **Kural:** cevapta, getirilen parçaların hiçbirinde geçmeyen sayı var mı (modelin sayıyı yanlış aktarmasını yakalar) |
| Kaynak gösterme | Kural: `[n]` numaraları geçerli mi; cevaptaki her anahtar bilginin yanındaki atıf, o bilgiyi gerçekten içeren parçayı mı gösteriyor; atıf yapılan parçaların kaçı cevabı içeriyor (kesinlik) |
| Çekimserlik | Kural: cevapsız sorularda "belgelerde yok" kalıbı var mı. Cevaplanabilir soruda aynı kalıp ve yanlış cevap = yersiz çekimserlik |
| Dil | Kural: cevabın dili (durak kelime sayımı) sorunun diliyle aynı mı |
| Bağlam doğru, cevap yanlış | Cevabı içeren parçalar modele verildiği halde nihai kararın "yanlış" olduğu soru sayısı |

Hata etiketleri (`<...>`): `retrieval_miss` (arama cevabı içeren parçayı getirmedi), `wrong_fact` (bağlam doğru, bilgi yanlış ya da yok), `incomplete` (çok parçalı cevabın bir kısmı eksik), `false_abstention`, `hallucination` (cevapsız soruya cevap uyduruldu), `ungrounded_number`, `unfaithful`, `no_citation`, `wrong_citation`, `wrong_language`, `generation_error`.

## Hakemin güvenilirliği

Hakem de küçük bir yerel modeldir; kararlarına ne kadar güvenileceği `judge-calibration.jsonl` ile ölçülür. Dosyadaki her satır bir soru, referans cevap, getirilen bağlam, bir cevap ve **elle verilmiş** etiketlerdir (`human_correct`, `human_faithful`). Gerçek model cevaplarının yanında, sayısı ya da iddiası bilerek bozulmuş cevaplar da vardır (yoksa cevapların çoğu doğru olduğu için "hep doğru" diyen bir hakem de yüksek uyum alırdı).

```powershell
Get-Content eval\judge-calibration.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --judge-check
```

Çıktı: uyum oranı, Cohen kappa, karışıklık tablosu ve uyuşmayan örnekler. Ölçülen sonuç ve yorumu: [docs/evaluation-baseline.md](../docs/evaluation-baseline.md).

## Sınırlar

- Küme küçüktür: 60 soruda bir soru yaklaşık 1,7 puan, bir türde (5–12 soru) tek soru 8–20 puandır. Küçük farklardan sonuç çıkarmayın; soru bazındaki karşılaştırmaya bakın.
- `expected_file` dosya adıyla birebir karşılaştırılır; dosyaları yeniden adlandırmayın. Aynı dosyayı iki kez yüklemek sonuçları bozar.
- Veritabanında başka belgeler varsa onlar da aramaya girer ve ölçümler değişir. Karşılaştırılabilir ölçüm için `--scope` (API'de `scope_to_dataset`) kullanın.
- Kural kontrolleri yalnızca yazılanı görür: cevap doğru sayıyı yanlış bağlamda verirse ("16, 22 ya da 28 gün") kural doğru sayar. Birimi değiştirilmiş cevaplar ("36 ay" yerine "3 yıl") ancak `key_facts` içine seçenek olarak yazıldıysa tanınır.
- Çekimserlik kalıp eşleştirmeyle bulunur; "kutuda USB kablosu yer almıyor" gibi olumsuz ama gerçek bir cevap da kalıba uyabilir. Bu yalnızca cevapsız sorulardaki orana ve `false_abstention` etiketine yansır.
- Cevap üretimi `temperature=0.2` ile yapılır; aynı çalıştırma tekrarlandığında birkaç sorunun sonucu değişebilir.
- Sorgu yeniden yazma devreye girmez (her soru geçmişsiz, tek başına sorulur).

## Soru ekleme

- Cevabı belgeyi okuyarak doğrulayın ve `expected_answer` olarak kısa yazın.
- Cevaptaki sayı ve kodları `key_facts` içine koyun; sayı içermeyen cevaplarda ayırt edici bir ifade seçin ya da `[]` verip kararı hakeme bırakın.
- `evidence` alıntısı belgede birebir geçmeli ve yalnızca cevabı içeren parçada bulunmalıdır.
- Tek belgeli soruların cevabı başka dosyada tekrarlanmamalı, yoksa doğru bir sonuç "yanlış belge" sayılır.
- Yeni soruları dosyanın sonuna ekleyin; ilk 30 satırın sırası taban çizgisidir.
