"""Text extraction: with the sample documents in `tests/fixtures`. OCR tests are skipped if Tesseract is missing."""

import shutil
from pathlib import Path

import pytest

from app.ingest import parsing
from app.ingest.parsing import SUPPORTED_EXTENSIONS, extract_pages

FIXTURES = Path(__file__).parent.parent / "fixtures"
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract kurulu değil")


def test_markdown_is_single_page_without_ocr():
    pages, used_ocr = extract_pages(FIXTURES / "izin-politikasi.md")
    assert used_ocr is False
    assert len(pages) == 1
    page, text = pages[0]
    assert page is None
    assert "14 iş günü" in text
    assert "Yıllık İzin Politikası" in text


def test_docx_paragraphs_and_tables():
    pages, used_ocr = extract_pages(FIXTURES / "iade-proseduru.docx")
    assert used_ocr is False
    assert [page for page, _ in pages] == [None]
    text = pages[0][1]
    assert "RMA-4471" in text
    assert "Siparişlerim" in text
    # Table rows are joined with " | ".
    assert " | " in text


def test_text_pdf_keeps_page_numbers():
    pages, used_ocr = extract_pages(FIXTURES / "server-maintenance.pdf")
    assert used_ocr is False
    assert [page for page, _ in pages] == [1, 2]
    assert "ERR-7Q42" in pages[1][1]
    assert "ERR-7Q42" not in pages[0][1]


def test_text_pdf_does_not_call_ocr(monkeypatch):
    def fail(_image):
        raise AssertionError("metin katmanı olan sayfada OCR çağrılmamalı")

    monkeypatch.setattr(parsing, "_ocr", fail)
    extract_pages(FIXTURES / "server-maintenance.pdf")


def test_scanned_pdf_falls_back_to_ocr(monkeypatch):
    # Decision logic without involving Tesseract: with no text layer the page goes to OCR and its result is used.
    monkeypatch.setattr(parsing, "_ocr", lambda image: f"OCR metni {image.size[0] > 0}")
    pages, used_ocr = extract_pages(FIXTURES / "kargo-taranmis.pdf")
    assert used_ocr is True
    assert pages == [(1, "OCR metni True")]


def test_scanned_pdf_with_empty_ocr_result_is_not_marked_as_ocr(monkeypatch):
    monkeypatch.setattr(parsing, "_ocr", lambda _image: "   ")
    pages, used_ocr = extract_pages(FIXTURES / "kargo-taranmis.pdf")
    assert used_ocr is False
    assert len(pages) == 1


@needs_tesseract
def test_scanned_pdf_real_ocr_reads_turkish():
    pages, used_ocr = extract_pages(FIXTURES / "kargo-taranmis.pdf")
    assert used_ocr is True
    assert "ücretsizdir" in pages[0][1]
    assert "İstanbul" in pages[0][1]


def test_unsupported_extension_raises():
    assert ".xyz" not in SUPPORTED_EXTENSIONS
    with pytest.raises(ValueError, match="Desteklenmeyen"):
        extract_pages(FIXTURES / "desteklenmeyen.xyz")


def test_extension_is_case_insensitive(tmp_path):
    path = tmp_path / "NOT.TXT"
    path.write_text("Merhaba dünya", encoding="utf-8")
    assert extract_pages(path) == ([(None, "Merhaba dünya")], False)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("çğıöşü ÇĞİÖŞÜ".encode(), "çğıöşü ÇĞİÖŞÜ"),
        (b"\xef\xbb\xbf" + "BOM'lu şey".encode(), "BOM'lu şey"),
        # Old files saved with Windows-1254 (Turkish ANSI).
        ("çğıöşü ÇĞİÖŞÜ".encode("cp1254"), "çğıöşü ÇĞİÖŞÜ"),
    ],
)
def test_text_encodings(tmp_path, raw, expected):
    path = tmp_path / "metin.txt"
    path.write_bytes(raw)
    assert extract_pages(path) == ([(None, expected)], False)


def test_supported_extensions():
    assert {".pdf", ".docx", ".md", ".txt", ".png", ".jpg"} <= SUPPORTED_EXTENSIONS
