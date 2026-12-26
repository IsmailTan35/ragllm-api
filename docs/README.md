# Belgeler

Bu klasör RagLLM backend'inin belgelerini içerir. Kurulum ve genel bakış için önce [../README.md](../README.md) dosyasını okuyun.

## Nereden başlamalı

- Projenin nasıl kurulduğunu ve neden böyle kurulduğunu öğrenmek için: [architecture.md](architecture.md)
- Sistemin ne kadar iyi çalıştığını görmek için: [evaluation-baseline.md](evaluation-baseline.md)
- Arama varsayılanlarının nasıl seçildiğini görmek için: [retrieval-experiments.md](retrieval-experiments.md)
- Bir uç noktayı çağırmak için: [api/](api/) altındaki ilgili dosya

## Mimari ve ölçümler

| Belge | İçerik | Ne zaman okunur |
|---|---|---|
| [architecture.md](architecture.md) | Bileşen şeması, belge yükleme ve soru-cevap sıraları, veri modeli, hattın aşamaları, tasarım kararları ve ödünleşimler, bilinen sınırlar | Koda girmeden önce; bir kararın gerekçesini ararken |
| [evaluation-baseline.md](evaluation-baseline.md) | 60 soruluk kümede varsayılan yapılandırmanın arama ve cevap kalitesi, mod × `top_k` karşılaştırması, soru türüne göre kırılım, hata türleri, gecikmeler, ölçülmeyenler | Bir değişikliği "önce" sayılarıyla karşılaştırırken |
| [retrieval-experiments.md](retrieval-experiments.md) | Arama özelliklerinin önce/sonra ölçümleri: ağırlıklı RRF ızgarası, `ts_rank_cd` ve BM25, reranker (GPU/CPU, VRAM), sorgu genişletme, Qdrant; her varsayılanın gerekçesi | Bir arama ayarının neden o değerde olduğunu sorarken |
| [evaluation-runs/baseline-60.md](evaluation-runs/baseline-60.md) | Taban çizgisi çalıştırmasının ham raporu: soru soru sonuçlar ve üretilen cevaplar | Tek bir sorunun neden yanlış çıktığına bakarken |
| [evaluation-runs/grid-mode-topk.md](evaluation-runs/grid-mode-topk.md) | Mod × `top_k` deney matrisinin ham tablosu | Taban çizgisindeki tablonun kaynağını doğrularken |

İki ölçüm belgesi farklı betiklerle alındı ve isabeti farklı sayar. `evaluation-baseline.md` (`scripts/eval.py`) çok belgeli sorularda beklenen belgelerin hepsini kabul eder; `retrieval-experiments.md` (`scripts/bench_retrieval.py`) her soruda tek beklenen belgeye bakar. Varsayılan hibrit birinde 50/52, ötekinde 44/52 görünür; bu sayım farkı nedenlerden biridir (iki ölçüm ayrı zamanlarda alındı, farkın tamamı ayrıştırılmadı). Her belgenin tablolarını kendi içinde karşılaştırın.

## API

Taban adres `http://localhost:8000`. Kimlik doğrulama yoktur. Çalışan serviste etkileşimli şema `/docs` adresindedir.

| Belge | Uç noktalar |
|---|---|
| [api/ingestion.md](api/ingestion.md) | `/api/documents` (yükleme, URL, metin, listeleme, yeniden indeksleme, yeniden deneme, metin, istatistik), `/api/documents/{id}/chunks`, `/api/chunks/{id}`, `/api/collections` |
| [api/retrieval.md](api/retrieval.md) | `/api/search`, `/api/search/detail`, `/api/search/config`, `/api/vector-stores` (durum, Qdrant eşitleme ve yeniden kurma); arama seçeneklerinin tam listesi |
| [api/chat.md](api/chat.md) | `/api/chat` ve NDJSON olayları, `/api/conversations`, `/api/settings`, `/api/models`, `/api/messages/{id}/feedback`, `/api/feedback`, `/api/stats`, `/api/traces` |
| [api/evaluation.md](api/evaluation.md) | `/api/evaluation`: veri kümeleri, çalıştırmalar, karşılaştırma, deney matrisi, dışa aktarma |

`GET /api/health` ayrı bir belgede anlatılmaz: modellerin hazır olup olmadığını (`embed_ready`, `llm_ready`) ve yüklenemeyen router modüllerini (`router_errors`) döndürür.

## Bu klasörün dışındaki belgeler

| Belge | İçerik |
|---|---|
| [../README.md](../README.md) | Kurulum, mimari özeti, özellikler, ölçüm özeti, testler, sorun giderme, denenecek deneyler, yeni özellik ekleme kuralları |
| [../eval/README.md](../eval/README.md) | Değerlendirme kümesi: soru biçimi, soru türleri, `scripts/eval.py` bayrakları, metriklerin tanımı, sınırlar, soru ekleme |
| `scripts/*.py` dosyalarının başındaki açıklamalar | `eval.py`, `bench_retrieval.py` ve `bench_hnsw.py` betiklerinin seçenekleri ve örnek komutları |

## Belgeleri güncel tutma

- Ölçüm belgelerine yalnızca gerçekten çalıştırılmış ölçümlerin sayıları yazılır. Çalıştırılmamış bir karşılaştırma "ölçülmedi" olarak işaretlenir.
- Yeni bir uç nokta ya da alan eklendiğinde ilgili `api/*.md` dosyası güncellenir.
- Bir varsayılan değiştiğinde gerekçesi `retrieval-experiments.md` ya da `evaluation-baseline.md` içine, kararın kendisi `architecture.md` içine yazılır.
