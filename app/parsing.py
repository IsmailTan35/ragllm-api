"""Yüklenen dosyalardan metin çıkarır. Her sonuç (sayfa_no | None, metin) çiftidir."""

from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from docx import Document
from PIL import Image

from .config import settings

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx"} | IMAGE_EXTENSIONS | TEXT_EXTENSIONS

# Bir PDF sayfasında bundan az karakter varsa sayfa taranmış kabul edilir ve OCR yapılır.
MIN_TEXT_CHARS = 50
OCR_DPI = 200

Pages = list[tuple[int | None, str]]


def _ocr(image: Image.Image) -> str:
    return pytesseract.image_to_string(image, lang=settings.ocr_languages)


def _pdf(path: Path) -> tuple[Pages, bool]:
    pages: Pages = []
    used_ocr = False
    with fitz.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if len(text.strip()) < MIN_TEXT_CHARS:
                pix = page.get_pixmap(dpi=OCR_DPI, colorspace=fitz.csRGB, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                ocr_text = _ocr(image)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
                    used_ocr = True
            pages.append((number, text))
    return pages, used_ocr


def _docx(path: Path) -> Pages:
    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return [(None, "\n\n".join(parts))]


def _text(path: Path) -> Pages:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1254"):
        try:
            return [(None, raw.decode(encoding))]
        except UnicodeDecodeError:
            continue
    return [(None, raw.decode("utf-8", "replace"))]


def extract_pages(path: Path) -> tuple[Pages, bool]:
    """(sayfalar, OCR kullanıldı mı) döndürür."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf(path)
    if ext == ".docx":
        return _docx(path), False
    if ext in IMAGE_EXTENSIONS:
        with Image.open(path) as image:
            return [(None, _ocr(image.convert("RGB")))], True
    if ext in TEXT_EXTENSIONS:
        return _text(path), False
    raise ValueError(f"Desteklenmeyen dosya türü: {ext}")
