"""Generates the sample documents for the smoke test (runs inside the backend image).

    docker compose run --rm --no-deps -v ./tests:/tests backend python /tests/make_fixtures.py
"""

from pathlib import Path

import pymupdf
from docx import Document

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ 1) Markdown (Turkish)
MD = """# Yıllık İzin Politikası

Bu belge, Çınar Yazılım A.Ş. çalışanlarının yıllık ücretli izin haklarını ve izin kullanım
kurallarını açıklar. Politika, şirketin İstanbul ve İzmir ofislerinde görev yapan tüm tam
zamanlı çalışanlar için geçerlidir.

## İzin Süreleri

Şirkette bir yılını dolduran her çalışan 14 iş günü yıllık ücretli izne hak kazanır. Kıdemi
beş yılı geçen çalışanların izin süresi 20 iş gününe, on beş yılı geçenlerin izin süresi ise
26 iş gününe yükselir. Elli yaşını aşmış çalışanlara kıdemlerine bakılmaksızın en az 20 iş
günü izin verilir. Resmî tatiller ve hafta sonları izin süresinden düşülmez.

## İzin Talebi

İzin talepleri, planlanan izin başlangıcından en az 10 iş günü önce İK portalı üzerinden
yapılmalıdır. Talep önce doğrudan yöneticiye, ardından insan kaynakları birimine iletilir.
Yönetici talebi en geç 3 iş günü içinde onaylar ya da gerekçesini yazarak reddeder. Beş iş
gününden kısa izinler için yalnızca yönetici onayı yeterlidir.

## Devreden İzinler

Kullanılmayan izin günlerinin en fazla 7 günü bir sonraki yıla devredilebilir. Devreden
günler, izleyen yılın mart ayı sonuna kadar kullanılmazsa yanar. İş sözleşmesi sona eren
çalışanın kullanmadığı izinlerin ücreti son maaşıyla birlikte ödenir.

## Mazeret İzinleri

Evlilik hâlinde 3 gün, birinci derece yakının vefatında 3 gün, çocuğun doğumunda babaya 5 gün
ücretli mazeret izni verilir. Mazeret izinleri yıllık izinden düşülmez. Taşınma için yılda bir
kez 1 gün idari izin kullanılabilir.

## Hastalık İzni

Hastalık nedeniyle işe gelemeyen çalışan, aynı gün saat 10.00'a kadar yöneticisine haber
vermelidir. İki günü aşan rahatsızlıklarda sağlık raporu zorunludur. Raporlu günlerde ilk iki
günün ücreti şirket tarafından karşılanır.
"""
(OUT / "izin-politikasi.md").write_text(MD, encoding="utf-8")

# ------------------------------------------------------------------ 2) DOCX (Turkish, with a table)
doc = Document()
doc.add_heading("Ürün İade Prosedürü", level=1)
for paragraph in [
    "Bu prosedür, Çınar Mağazacılık internet sitesinden satın alınan ürünlerin iade "
    "sürecini tanımlar.",
    "Müşteri, ürünü teslim aldığı tarihten itibaren 30 gün içinde iade talebi oluşturabilir. "
    "İade talebi, müşteri panelindeki Siparişlerim sayfasından RMA-4471 numaralı iade formu "
    "doldurularak yapılır. Form gönderildikten sonra müşteriye bir iade kodu e-postayla iletilir.",
    "Ürün, iade koduyla birlikte anlaşmalı kargo firmasına ücretsiz teslim edilir. Depoya ulaşan "
    "ürün kalite kontrol ekibi tarafından incelenir. İade süreci, ürünün depoya ulaşmasından "
    "itibaren en geç 14 gün içinde sonuçlandırılır ve ücret, ödemenin yapıldığı karta geri "
    "yatırılır.",
    "Ambalajı açılmış kişisel bakım ürünleri, iç giyim ürünleri ve kişiye özel üretilen ürünler "
    "iade edilemez. Hasarlı gelen ürünlerde müşteri, teslimat sırasında tutanak tutturmalıdır.",
]:
    doc.add_paragraph(paragraph)
table = doc.add_table(rows=1, cols=2)
table.rows[0].cells[0].text = "Ürün grubu"
table.rows[0].cells[1].text = "İade süresi"
for group, days in [("Elektronik", "15 gün"), ("Giyim", "30 gün"), ("Mobilya", "7 gün")]:
    cells = table.add_row().cells
    cells[0].text = group
    cells[1].text = days
doc.save(OUT / "iade-proseduru.docx")

# ------------------------------------------------------------------ PDF helpers
CSS = "body { font-family: sans-serif; font-size: 12pt; line-height: 1.4; } h1 { font-size: 18pt; }"
A4 = pymupdf.paper_rect("a4")
BOX = A4 + (56, 56, -56, -56)


def html_pdf(pages: list[str]) -> pymupdf.Document:
    pdf = pymupdf.open()
    for html in pages:
        page = pdf.new_page(width=A4.width, height=A4.height)
        spare, _ = page.insert_htmlbox(BOX, html, css=CSS)
        if spare < 0:
            raise RuntimeError("Metin sayfaya sığmadı")
    return pdf


# ------------------------------------------------------------------ 3) Text-based PDF (English, 2 pages)
PDF_PAGES = [
    """<h1>Server Maintenance Handbook</h1>
<p>This handbook describes the routine maintenance of the Northwind production cluster.
It is intended for on-call engineers.</p>
<h2>Backups</h2>
<p>A full backup of every PostgreSQL database is taken each night at 02:30 UTC. Incremental
write-ahead log archives are shipped to object storage every 15 minutes. Backups are retained
for 35 days and a restore drill is performed on the first Monday of each month.</p>
<h2>Patching</h2>
<p>Operating system security patches are applied during the maintenance window on Tuesdays
between 22:00 and 23:30 UTC. Kernel updates require a rolling reboot, one node at a time.</p>""",
    """<h1>Troubleshooting</h1>
<h2>Error ERR-7Q42</h2>
<p>Error code ERR-7Q42 means that the replication slot on the standby node has fallen more than
8 GB behind the primary. To resolve it, run the script <b>resync_standby.sh</b> on the affected
node and wait until the lag drops below 100 MB. Do not drop the slot manually.</p>
<h2>Error ERR-3B10</h2>
<p>Error code ERR-3B10 is raised when the TLS certificate of the load balancer expires within
seven days. Renew the certificate with the internal ACME client.</p>
<h2>Escalation</h2>
<p>If an incident is not mitigated within 45 minutes, page the platform lead and open a
severity-one ticket.</p>""",
]
text_pdf = html_pdf(PDF_PAGES)
text_pdf.save(OUT / "server-maintenance.pdf")

# ------------------------------------------------------------------ 4) Scanned PDF (image only, Turkish)
SCAN_PAGES = [
    """<h1>Kargo ve Teslimat Koşulları</h1>
<p>Siparişler, ödeme onayından sonra en geç iki iş günü içinde kargoya verilir. İstanbul içi
gönderiler ertesi gün, diğer illere yapılan gönderiler üç ile beş iş günü içinde teslim edilir.</p>
<p>Toplam tutarı 750 lira ve üzerindeki siparişlerde kargo ücretsizdir. Bu tutarın altındaki
siparişlerde 59 lira kargo bedeli alınır.</p>
<p>Müşteri, kargo takip numarasını siparişin gönderildiği gün kısa mesajla öğrenir. Adreste
bulunamayan alıcının paketi şubede yedi gün bekletilir, ardından göndericiye geri döner.</p>""",
]
scan_src = html_pdf(SCAN_PAGES)
scan = pymupdf.open()
for src_page in scan_src:
    pix = src_page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY, alpha=False)
    page = scan.new_page(width=A4.width, height=A4.height)
    page.insert_image(A4, stream=pix.tobytes("png"))
scan.save(OUT / "kargo-taranmis.pdf")

# ------------------------------------------------------------------ 5) Unsupported extension
(OUT / "desteklenmeyen.xyz").write_text("bu dosya yüklenememeli", encoding="utf-8")

# ------------------------------------------------------------------ summary
for name in ["server-maintenance.pdf", "kargo-taranmis.pdf"]:
    with pymupdf.open(OUT / name) as pdf:
        chars = [len(p.get_text("text").strip()) for p in pdf]
        images = [len(p.get_images()) for p in pdf]
    print(f"{name}: sayfa başına metin karakteri={chars}, görsel={images}")
with pymupdf.open(OUT / "server-maintenance.pdf") as pdf:
    assert "ERR-7Q42" in pdf[1].get_text("text")
for f in sorted(OUT.iterdir()):
    print(f"{f.name:28} {f.stat().st_size:>8} bayt")
