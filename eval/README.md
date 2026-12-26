# Arama değerlendirmesi

Bu klasör, hibrit aramanın doğru belgeyi bulup bulmadığını ölçmek için küçük bir sınama kümesi içerir.

- `docs/`: hayali "Mavikuyu Teknoloji" şirketine ait 10 belge (5 Türkçe, 5 İngilizce).
- `questions.jsonl`: 30 soru. Her satır bir JSON nesnesidir: `{"question": "...", "expected_file": "..."}`.

Betik (`scripts/eval.py`) isteğe bağlı bir `expected_page` alanı da kabul eder. Bu belgelerde sayfa olmadığı için kullanılmadı.

## Çalıştırma

Aşağıdaki komutlar PowerShell içindir ve projenin kök klasöründen çalıştırılır.

### 1. Servisleri başlatın

```powershell
docker compose up -d --build
```

İlk açılışta modeller indirilene kadar bekleyin (bkz. kök `README.md`).

### 2. Belgeleri yükleyin

`eval\docs` içindeki 10 dosyayı arayüzden (http://localhost:3000) yükleyin. İsterseniz aynı işi API ile de yapabilirsiniz:

```powershell
Get-ChildItem eval\docs -File | ForEach-Object { curl.exe -s -F "files=@$($_.FullName)" http://localhost:8000/api/documents }
```

Tüm belgelerin durumu `ready` olana kadar bekleyin. Durumu arayüzden ya da şu komutla görebilirsiniz:

```powershell
curl.exe -s http://localhost:8000/api/documents
```

Aynı dosyayı ikinci kez yüklemek ikinci bir kopya oluşturur ve sonuçları bozar. Yeniden yüklemeden önce eskisini silin.

`expected_file` dosya adıyla birebir karşılaştırılır; dosyaları yeniden adlandırmayın. Veritabanında başka belgeler varsa onlar da aramaya girer, ölçümler karşılaştırılabilir olmaz.

### 3. Değerlendirmeyi çalıştırın

Önce PowerShell'in Docker'a UTF-8 göndermesini sağlayın. Windows PowerShell 5.1 varsayılan olarak ASCII gönderir; bu ayar olmadan `ş`, `ğ`, `ı` gibi harfler `?` olur ve ölçüm yanlış çıkar.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
```

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval
```

Farklı bir K ya da arama modu (`hybrid`, `vector`, `keyword`) ile ölçmek için servisi yeniden başlatmaya gerek yoktur:

```powershell
Get-Content eval\questions.jsonl -Encoding utf8 | docker compose exec -T backend python -m scripts.eval --mode vector --top-k 1
```

`--top-k` verilmezse `TOP_K` ayarı, `--mode` verilmezse `hybrid` kullanılır. Üç modun ölçülmüş sonuçları kök `README.md` içinde, "Denenecekler" bölümünün 3. maddesindedir.

## Çıktı nasıl okunur

Her soru için doğru belgeden gelen ilk parçanın sırası (`sıra 2` gibi) veya `BULUNAMADI` yazılır. Sonda iki özet değer vardır.

**İsabet@K:** Doğru belgenin ilk K parça arasında en az bir kez göründüğü soruların oranı. K, `--top-k` değeridir (verilmezse `TOP_K`, varsayılan 6). "Modele verilen bağlamda doğru belge var mı?" sorusuna yanıt verir.

**MRR (Mean Reciprocal Rank):** Her soru için `1 / sıra` hesaplanır (1. sıra = 1, 2. sıra = 0,5, 4. sıra = 0,25, bulunamadı = 0) ve ortalaması alınır. Doğru belgenin ne kadar yukarıda geldiğini gösterir; 1'e yakın olması iyidir. İsabet@K aynı kalırken MRR yükseliyorsa sıralama iyileşmiştir.

## Sınırlar

- Ölçüm **belge** düzeyindedir. Doğru belgeden yanlış parça gelse de isabet sayılır.
- LLM'in cevabı ölçülmez, yalnızca arama ölçülür.
- Sorgu yeniden yazma devreye girmez; betik soruyu sohbetle aynı arama aşamalarına (`app.rag.pipeline.search`) verir, LLM çağrılmaz.
- Küme küçüktür: 10 belge ve K=6 ile İsabet@6'nın tavana yakın çıkması beklenir. Ayarları karşılaştırırken `--top-k 1` veya `--top-k 3` ve MRR daha ayırt edicidir.
- 30 soruda tek bir soru yaklaşık 3,3 puan eder. Küçük farklardan sonuç çıkarmayın.

## Soru ekleme

Her sorunun cevabı tek bir belgede açıkça bulunmalıdır. Yeni belge eklerken mevcut cevapları başka dosyada tekrarlamayın, yoksa doğru bir sonuç "yanlış belge" sayılabilir.
