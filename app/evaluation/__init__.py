"""Değerlendirme: veri kümeleri, arama ve cevap kalitesi metrikleri, kayıtlı çalıştırmalar.

Modüller:
- `dataset`  : JSONL satırlarını doğrular ve ortak soru biçimine çevirir (saf).
- `metrics`  : İsabet@K, MRR, nDCG, recall, yüzdelikler ve toplu özet (saf).
- `checks`   : kurala dayalı cevap kontrolleri: sayı/kod, atıf, çekimserlik, dil (saf).
- `judge`    : LLM hakemi (doğruluk ve bağlama sadakat).
- `compare`  : iki çalıştırmanın karşılaştırması (saf).
- `matrix`   : deney matrisi yapılandırmalarını açar ve doğrular (saf).
- `report`   : Markdown rapor üretimi (saf).
- `store`    : veritabanı erişimi.
- `runner`   : bir soruyu/çalıştırmayı yürütür; arka plan kuyruğu.

"Saf" modüller veritabanı ve ağ gerektirmez; birim testleri (`tests/unit/test_evaluation_*.py`) bunları sınar.
"""
