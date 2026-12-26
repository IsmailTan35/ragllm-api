"""Generates the sample files for the ingestion tests (runs inside the backend image).

    docker compose run --rm --no-deps -v ./tests:/tests backend python /tests/make_fixtures_ingestion.py

Each file carries a piece of information that search finds only in it (see tests/smoke_ingestion.py).
"""

import csv
import zipfile
from email.message import EmailMessage
from pathlib import Path

import pymupdf
from openpyxl import Workbook
from pptx import Presentation

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ 1) HTML (with navigation and footer noise)
HTML = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <title>Vega K-900 Kahve Makinesi | Poyraz Ev Aletleri</title>
  <style>body { font-family: sans-serif; }</style>
  <script>window.dataLayer = []; console.log("izleme kodu");</script>
</head>
<body>
  <header class="site-header">
    <nav><a href="/">Ana Sayfa</a> <a href="/kampanyalar">Kampanyalar</a> <a href="/sepet">Sepetim</a></nav>
  </header>
  <div id="cookie-banner">Bu site çerez kullanır. Kabul ediyorum.</div>
  <main>
    <article>
      <h1>Vega K-900 Kahve Makinesi</h1>
      <p>Vega K-900, ev ve küçük ofisler için tasarlanmış tam otomatik bir espresso makinesidir.
         Gövdesi fırçalanmış çelikten üretilir ve Manisa fabrikasında monte edilir.</p>
      <h2>Teknik Özellikler</h2>
      <ul>
        <li>Güç: 1450 watt</li>
        <li>Pompa basıncı: 19 bar</li>
        <li>Su haznesi: 1,8 litre</li>
      </ul>
      <h2>Bakım</h2>
      <p>Kireç çözme işlemi her 250 fincanda bir yapılmalıdır. Makine, kireç çözme zamanı geldiğinde
         ekranda turuncu damla simgesi gösterir.</p>
      <h3>Garanti</h3>
      <p>Ürün 3 yıl garantilidir; öğütücü bıçakları için garanti süresi 5 yıldır.</p>
      <table>
        <tr><th>Model</th><th>Renk</th><th>Liste fiyatı</th></tr>
        <tr><td>K-900 S</td><td>Gümüş</td><td>18.450 TL</td></tr>
        <tr><td>K-900 B</td><td>Mat siyah</td><td>18.950 TL</td></tr>
      </table>
    </article>
    <aside class="sidebar">Benzer ürünler: Vega K-700, Vega Mini</aside>
  </main>
  <footer>Telif hakkı Poyraz Ev Aletleri. Gizlilik Sözleşmesi ve Mesafeli Satış Koşulları.</footer>
</body>
</html>
"""
(OUT / "urun-sayfasi.html").write_text(HTML, encoding="utf-8")

# ------------------------------------------------------------------ 2) PPTX (3 slides, a table and speaker notes)
presentation = Presentation()
title_layout, content_layout = presentation.slide_layouts[0], presentation.slide_layouts[1]

slide = presentation.slides.add_slide(title_layout)
slide.shapes.title.text = "Yangın Güvenliği Eğitimi"
slide.placeholders[1].text = "Karaca Lojistik, Gebze Deposu"

slide = presentation.slides.add_slide(content_layout)
slide.shapes.title.text = "Tahliye Planı"
body = slide.placeholders[1].text_frame
body.text = "Alarm çaldığında en yakın acil çıkışı kullanın."
body.add_paragraph().text = "Toplanma alanı B otoparkındaki sarı çizgili bölgedir."
body.add_paragraph().text = "Asansörler tahliye sırasında kullanılmaz."
slide.notes_slide.notes_text_frame.text = "Tatbikat her yıl nisan ve ekim aylarında yapılır."

slide = presentation.slides.add_slide(content_layout)
slide.shapes.title.text = "Söndürücü Türleri"
slide.placeholders[1].text_frame.text = "Elektrik panolarında yalnızca karbondioksitli söndürücü kullanılır."
rows = [("Tür", "Kullanım"), ("Kuru kimyevi toz", "Katı ve sıvı yangınlar"), ("Karbondioksit", "Elektrik yangınları")]
table = slide.shapes.add_table(len(rows), 2, 914400, 3657600, 7315200, 1371600).table
for r, row in enumerate(rows):
    for c, value in enumerate(row):
        table.cell(r, c).text = value
presentation.save(OUT / "yangin-egitimi.pptx")

# ------------------------------------------------------------------ 3) XLSX (2 worksheets)
workbook = Workbook()
stock = workbook.active
stock.title = "Depo Stok"
stock.append(["Ürün kodu", "Ürün adı", "Adet", "Raf", "Birim fiyat"])
for row in [
    ("ZR-4410", "Titanyum matkap ucu seti", 320, "C-14", 245.5),
    ("ZR-4411", "Darbeli vidalama makinesi", 48, "A-03", 3890),
    ("ZR-5520", "Lazer mesafe ölçer", 112, "B-22", 1275),
    ("ZR-6001", "Endüstriyel elektrik süpürgesi", 17, "D-01", 9640),
]:
    stock.append(row)
suppliers = workbook.create_sheet("Tedarikçiler")
suppliers.append(["Tedarikçi", "Şehir", "Teslim süresi (gün)"])
suppliers.append(["Akın Hırdavat", "Bursa", 4])
suppliers.append(["Demirtaş Endüstri", "Kayseri", 9])
workbook.save(OUT / "stok-listesi.xlsx")

# ------------------------------------------------------------------ 4) CSV (semicolon, Turkish)
with (OUT / "vardiya-plani.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle, delimiter=";")
    writer.writerow(["Personel", "Görev", "Vardiya", "Başlangıç", "Hat"])
    writer.writerow(["Gülşen Arıkan", "Vardiya amiri", "Gece", "23:00", "Dolum hattı 3"])
    writer.writerow(["Tolga Ünver", "Bakım teknisyeni", "Sabah", "07:00", "Paketleme hattı 1"])
    writer.writerow(["İpek Çağlar", "Kalite kontrol", "Akşam", "15:00", "Dolum hattı 2"])

# ------------------------------------------------------------------ 5) EPUB (2 chapters + navigation document)
CONTAINER = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""
OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="id">ragllm-fixture-epub</dc:identifier>
    <dc:title>Arıcılık El Kitabı</dc:title>
    <dc:language>tr</dc:language>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="b1" href="bolum1.xhtml" media-type="application/xhtml+xml"/>
    <item id="b2" href="bolum2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="nav"/><itemref idref="b1"/><itemref idref="b2"/></spine>
</package>"""
XHTML = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>{title}</title></head><body>{body}</body></html>"""
with zipfile.ZipFile(OUT / "aricilik-el-kitabi.epub", "w") as archive:
    archive.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
    archive.writestr("META-INF/container.xml", CONTAINER)
    archive.writestr("OEBPS/content.opf", OPF)
    archive.writestr(
        "OEBPS/nav.xhtml",
        XHTML.format(title="İçindekiler", body="<nav><ol><li>Kovan Seçimi</li><li>Kış Bakımı</li></ol></nav>"),
    )
    archive.writestr(
        "OEBPS/bolum1.xhtml",
        XHTML.format(
            title="Kovan Seçimi",
            body="<h1>Kovan Seçimi</h1><p>Yeni başlayanlar için Langstroth tipi kovan önerilir. Bir kovanda "
            "on çerçeve bulunur ve kovanlar yerden en az 40 santimetre yükseğe yerleştirilir.</p>",
        ),
    )
    archive.writestr(
        "OEBPS/bolum2.xhtml",
        XHTML.format(
            title="Kış Bakımı",
            body="<h1>Kış Bakımı</h1><p>Kış salkımı oluşmadan önce kovanda en az 18 kilogram bal bırakılmalıdır. "
            "Varroa mücadelesi için oksalik asit uygulaması kasım ayında yapılır.</p>",
        ),
    )

# ------------------------------------------------------------------ 6) Email (.eml: plain text + HTML + attachment)
message = EmailMessage()
message["Subject"] = "Tedarikçi denetimi takvimi"
message["From"] = "Nermin Aksoy <nermin.aksoy@ornek-sirket.example>"
message["To"] = "kalite-ekibi@ornek-sirket.example"
message["Date"] = "Mon, 09 Mar 2026 09:15:00 +0300"
message.set_content(
    "Merhaba,\n\nDemirtaş Endüstri tedarikçi denetimi 24 Mart Salı günü Kayseri tesisinde yapılacaktır. "
    "Denetim ekibi sabah 08:40 uçağıyla gidecek; denetim formu QF-218 kullanılacaktır.\n\n"
    "Lütfen eksik sertifikaları 20 Mart'a kadar bana iletin.\n\nİyi çalışmalar,\nNermin"
)
message.add_alternative(
    "<html><body><p>Merhaba,</p><p>Demirtaş Endüstri tedarikçi denetimi 24 Mart Salı günü yapılacaktır.</p>"
    "</body></html>",
    subtype="html",
)
message.add_attachment(b"%PDF-1.4 sahte ek", maintype="application", subtype="pdf", filename="denetim-formu.pdf")
(OUT / "denetim-takvimi.eml").write_bytes(message.as_bytes())

# ------------------------------------------------------------------ 7) Scanned PDF (3 pages, image only)
# To observe OCR progressing page by page and the concurrency limit: each page needs its own OCR.
SCAN_PAGES = [
    "<h1>Depo Sayım Tutanağı</h1><p>Sayım 14 Şubat tarihinde Gebze deposunda yapılmıştır. Sayım ekibi dört "
    "kişiden oluşur ve sayım sabah yedide başlamıştır.</p>",
    "<h1>Eksik Ürünler</h1><p>Sayımda 37 adet palet etiketi eksik bulunmuştur. Eksik etiketler mavi "
    "tutanak defterine işlenmiştir.</p>",
    "<h1>Sonuç</h1><p>Tutanak depo müdürü tarafından imzalanmış ve muhasebe birimine iletilmiştir. Bir "
    "sonraki sayım ağustos ayında yapılacaktır.</p>",
]
CSS = "body { font-family: sans-serif; font-size: 13pt; line-height: 1.5; } h1 { font-size: 18pt; }"
A4 = pymupdf.paper_rect("a4")
scan = pymupdf.open()
for html in SCAN_PAGES:
    source = pymupdf.open()
    source_page = source.new_page(width=A4.width, height=A4.height)
    source_page.insert_htmlbox(A4 + (56, 56, -56, -56), html, css=CSS)
    pix = source_page.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY, alpha=False)
    scan.new_page(width=A4.width, height=A4.height).insert_image(A4, stream=pix.tobytes("png"))
scan.save(OUT / "sayim-tutanagi-taranmis.pdf", deflate=True, garbage=3)

# ------------------------------------------------------------------ summary
for name in [
    "urun-sayfasi.html",
    "yangin-egitimi.pptx",
    "stok-listesi.xlsx",
    "vardiya-plani.csv",
    "aricilik-el-kitabi.epub",
    "denetim-takvimi.eml",
    "sayim-tutanagi-taranmis.pdf",
]:
    print(f"{name:28} {(OUT / name).stat().st_size:>8} bayt")
