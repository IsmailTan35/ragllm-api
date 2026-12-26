"""Dalga 1 ayrıştırıcıları: HTML, PPTX, XLSX, CSV, EPUB, e-posta; DOCX başlıkları ve PDF ilerleme bildirimi.

Örnek dosyalar `tests/make_fixtures_ingestion.py` ile üretilir; küçük kenar durumları test içinde kurulur.
"""

import zipfile
from email.message import EmailMessage
from pathlib import Path

import pytest

from app.ingest import formats, parsing
from app.ingest.html_text import html_to_text
from app.ingest.parsing import SUPPORTED_EXTENSIONS, extract_pages

FIXTURES = Path(__file__).parent.parent / "fixtures"


def test_new_extensions_are_supported():
    assert {".html", ".htm", ".pptx", ".xlsx", ".csv", ".tsv", ".epub", ".eml"} <= SUPPORTED_EXTENSIONS


# ---------------------------------------------------------------------------- HTML


def test_html_fixture_keeps_main_content_and_drops_noise():
    pages, used_ocr = extract_pages(FIXTURES / "urun-sayfasi.html")
    assert used_ocr is False
    assert [page for page, _ in pages] == [None]
    text = pages[0][1]
    assert text.startswith("# Vega K-900 Kahve Makinesi")
    assert "## Teknik Özellikler" in text and "### Garanti" in text
    assert "- Güç: 1450 watt\n- Pompa basıncı: 19 bar" in text
    assert "K-900 S | Gümüş | 18.450 TL" in text
    for noise in ("Ana Sayfa", "Kampanyalar", "çerez", "Telif hakkı", "Benzer ürünler", "izleme kodu", "font-family"):
        assert noise not in text


def test_html_without_main_uses_body_and_removes_nav_footer_and_hinted_blocks():
    html = """<html><head><title>Sayfa Başlığı</title></head><body>
      <div class="navbar">Menü bağlantıları</div>
      <div class="content-area"><p>Asıl paragraf burada.</p><p>İkinci paragraf.</p></div>
      <div id="footer-links">Alt bağlantılar</div>
      <!-- yorum metni -->
    </body></html>"""
    title, text = html_to_text(html)
    assert title == "Sayfa Başlığı"
    # Metinde başlık yoksa sayfa başlığı en üste eklenir.
    assert text == "# Sayfa Başlığı\n\nAsıl paragraf burada.\n\nİkinci paragraf."


def test_html_noise_hint_does_not_remove_container_holding_most_of_the_text():
    # "sidebar" kelimesi geçiyor ama öğe sayfa metninin neredeyse tamamını taşıyor: silinmez.
    html = "<body><div class='layout no-sidebar'><p>" + "Uzun asıl içerik. " * 30 + "</p></div><p>kısa</p></body>"
    _title, text = html_to_text(html)
    assert "Uzun asıl içerik." in text


def test_html_page_wrapped_in_form_is_kept_but_small_forms_are_dropped():
    html = "<body><form id='aspnet'><p>" + "Sayfanın tamamı formun içinde. " * 20 + "</p></form></body>"
    assert "Sayfanın tamamı" in html_to_text(html)[1]
    html = "<body><p>" + "Asıl metin. " * 30 + "</p><form><input name='q'><label>Sitede ara</label></form></body>"
    assert "Sitede ara" not in html_to_text(html)[1]


def test_html_encoding_from_meta_and_utf8(tmp_path):
    turkish = "<html><head><meta charset='windows-1254'></head><body><p>Çığ öğle şüphe İstanbul</p></body></html>"
    path = tmp_path / "eski.html"
    path.write_bytes(turkish.encode("cp1254"))
    assert "Çığ öğle şüphe İstanbul" in extract_pages(path)[0][0][1]
    # <meta> yanlış olsa bile geçerli UTF-8 doğrudan okunur.
    path.write_bytes(turkish.encode("utf-8"))
    assert "Çığ öğle şüphe İstanbul" in extract_pages(path)[0][0][1]


def test_html_title_prefers_og_title():
    html = "<head><meta property='og:title' content='OG Başlık'><title>Başka</title></head><body><p>x</p></body>"
    assert html_to_text(html)[0] == "OG Başlık"


# ---------------------------------------------------------------------------- PPTX


def test_pptx_slide_is_page_with_title_table_and_notes():
    pages, used_ocr = extract_pages(FIXTURES / "yangin-egitimi.pptx")
    assert used_ocr is False
    assert [page for page, _ in pages] == [1, 2, 3]
    assert pages[0][1].startswith("# Yangın Güvenliği Eğitimi")
    assert pages[1][1].startswith("# Tahliye Planı")
    assert "Toplanma alanı B otoparkındaki sarı çizgili bölgedir." in pages[1][1]
    assert "Konuşmacı notu: Tatbikat her yıl nisan ve ekim aylarında yapılır." in pages[1][1]
    assert "Karbondioksit | Elektrik yangınları" in pages[2][1]
    # Başlık yalnızca bir kez yazılır (gövde metinlerinde tekrarlanmaz).
    assert pages[1][1].count("Tahliye Planı") == 1


# ---------------------------------------------------------------------------- XLSX / CSV


def test_xlsx_sheet_is_page_and_rows_carry_headers():
    pages, _ = extract_pages(FIXTURES / "stok-listesi.xlsx")
    assert [page for page, _ in pages] == [1, 2]
    stock, suppliers = pages[0][1], pages[1][1]
    assert stock.startswith("# Depo Stok")
    assert "Ürün kodu: ZR-5520; Ürün adı: Lazer mesafe ölçer; Adet: 112; Raf: B-22; Birim fiyat: 1275" in stock
    # Ondalıklı sayı korunur, tam sayı ".0" almaz.
    assert "Birim fiyat: 245.5" in stock and "Adet: 320;" in stock
    assert suppliers.startswith("# Tedarikçiler")
    assert "Tedarikçi: Demirtaş Endüstri; Şehir: Kayseri; Teslim süresi (gün): 9" in suppliers


def test_rows_to_text_edge_cases():
    assert formats.rows_to_text([]) == ""
    assert formats.rows_to_text([["", ""], ["A", "B"]]) == "A | B"
    # Boş hücre atlanır, başlıksız sütun adlandırılır, başlıktan uzun satır kaybolmaz.
    text = formats.rows_to_text([["Ad", ""], ["Ali", "x"], ["", ""], ["Veli", "", "fazla"]], "Sayfa")
    assert text == "# Sayfa\n\nAd: Ali; Sütun 2: x\nAd: Veli; Sütun 3: fazla"


def test_csv_semicolon_fixture():
    pages, _ = extract_pages(FIXTURES / "vardiya-plani.csv")
    assert [page for page, _ in pages] == [1]
    assert "Personel: Gülşen Arıkan; Görev: Vardiya amiri; Vardiya: Gece; Başlangıç: 23:00; Hat: Dolum hattı 3" in (
        pages[0][1]
    )


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("virgul.csv", 'Şehir,Nüfus\n"İzmir, merkez",4400000\nMuğla,1000000\n'.encode()),
        ("sekme.tsv", "Şehir\tNüfus\nİzmir, merkez\t4400000\nMuğla\t1000000\n".encode()),
        ("ansi.csv", "Şehir;Nüfus\nİzmir, merkez;4400000\nMuğla;1000000\n".encode("cp1254")),
    ],
)
def test_csv_delimiters_quotes_and_encodings(tmp_path, name, raw):
    path = tmp_path / name
    path.write_bytes(raw)
    assert extract_pages(path)[0][0][1] == "Şehir: İzmir, merkez; Nüfus: 4400000\nŞehir: Muğla; Nüfus: 1000000"


# ---------------------------------------------------------------------------- EPUB


def test_epub_chapters_in_spine_order_without_nav():
    pages, _ = extract_pages(FIXTURES / "aricilik-el-kitabi.epub")
    assert [page for page, _ in pages] == [1, 2]
    assert pages[0][1].startswith("# Kovan Seçimi") and "Langstroth" in pages[0][1]
    assert pages[1][1].startswith("# Kış Bakımı") and "18 kilogram bal" in pages[1][1]
    assert all("İçindekiler" not in text for _, text in pages)


def test_broken_epub_gives_readable_error(tmp_path):
    path = tmp_path / "bozuk.epub"
    path.write_bytes(b"zip degil")
    with pytest.raises(ValueError, match="EPUB"):
        extract_pages(path)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
    with pytest.raises(ValueError, match="EPUB"):
        extract_pages(path)


# ---------------------------------------------------------------------------- e-posta


def test_eml_headers_plain_body_and_attachment_names():
    pages, _ = extract_pages(FIXTURES / "denetim-takvimi.eml")
    assert [page for page, _ in pages] == [None]
    text = pages[0][1]
    assert text.startswith("# Tedarikçi denetimi takvimi")
    assert "Kimden: Nermin Aksoy <nermin.aksoy@ornek-sirket.example>" in text
    assert "denetim formu QF-218 kullanılacaktır" in text
    assert "Ekler: denetim-formu.pdf" in text
    # Düz metin gövde varken HTML gövde ayrıca eklenmez; ek içeriği metne karışmaz.
    assert text.count("24 Mart Salı") == 1 and "sahte ek" not in text


def test_eml_html_only_body_is_converted(tmp_path):
    message = EmailMessage()
    message["Subject"] = "Yalnızca HTML"
    html = "<html><body><h2>Duyuru</h2><p>Ofis <b>cuma</b> günü kapalıdır.</p></body></html>"
    message.set_content(html, subtype="html")
    path = tmp_path / "html.eml"
    path.write_bytes(message.as_bytes())
    text = extract_pages(path)[0][0][1]
    assert text == "# Yalnızca HTML\n\n## Duyuru\n\nOfis cuma günü kapalıdır."


# ---------------------------------------------------------------------------- DOCX ve PDF


def test_docx_heading_style_becomes_markdown_heading():
    text = extract_pages(FIXTURES / "iade-proseduru.docx")[0][0][1]
    assert text.startswith("# Ürün İade Prosedürü\n\n")


def test_pdf_reports_progress_page_by_page():
    events: list[tuple[str, int, int]] = []
    extract_pages(FIXTURES / "server-maintenance.pdf", lambda stage, done, total: events.append((stage, done, total)))
    assert events == [("extracting", 1, 2), ("extracting", 2, 2)]


def test_scanned_pdf_reports_ocr_stage_before_each_page(monkeypatch):
    monkeypatch.setattr(parsing, "_ocr", lambda _image: "OCR ile okunan sayfa metni")
    events: list[tuple[str, int, int]] = []
    extract_pages(FIXTURES / "kargo-taranmis.pdf", lambda stage, done, total: events.append((stage, done, total)))
    assert events == [("ocr", 0, 1), ("extracting", 1, 1)]
