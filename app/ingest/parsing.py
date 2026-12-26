"""Yüklenen dosyalardan metin çıkarır. Her sonuç (sayfa_no | None, metin) çiftidir.

PDF, DOCX, düz metin ve görseller burada; HTML, PPTX, XLSX, CSV, EPUB ve e-posta `formats.py` içindedir.
"""

from collections.abc import Callable
from pathlib import Path

import pymupdf
import pytesseract
from docx import Document
from PIL import Image

from ..config import settings
from . import formats

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
HTML_EXTENSIONS = {".html", ".htm", ".xhtml"}
TABLE_EXTENSIONS = {".csv", ".tsv"}
SUPPORTED_EXTENSIONS = (
    {".pdf", ".docx", ".pptx", ".xlsx", ".epub", ".eml"}
    | IMAGE_EXTENSIONS
    | TEXT_EXTENSIONS
    | HTML_EXTENSIONS
    | TABLE_EXTENSIONS
)

# Bir PDF sayfasında bundan az karakter varsa sayfa taranmış kabul edilir ve OCR yapılır.
MIN_TEXT_CHARS = 50
OCR_DPI = 200

Pages = list[tuple[int | None, str]]
# İlerleme bildirimi: (aşama, biten, toplam). Aşama "extracting" ya da "ocr". Çıkarma ayrı bir thread'de
# çalıştığı için fonksiyon yalnızca basit atama yapmalıdır (bkz. app.ingest.service.Progress).
ProgressFn = Callable[[str, int, int], None]


def _ocr(image: Image.Image) -> str:
    return pytesseract.image_to_string(image, lang=settings.ocr_languages)


def _pdf(path: Path, on_progress: ProgressFn | None = None) -> tuple[Pages, bool]:
    pages: Pages = []
    used_ocr = False
    with pymupdf.open(path) as doc:
        total = doc.page_count
        for number, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if len(text.strip()) < MIN_TEXT_CHARS:
                # OCR sayfa sayfa ilerler; uzun taranmış belgede hangi sayfada olunduğu görünür.
                if on_progress:
                    on_progress("ocr", number - 1, total)
                pix = page.get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csRGB, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                ocr_text = _ocr(image)
                if len(ocr_text.strip()) > len(text.strip()):
                    text = ocr_text
                    used_ocr = True
            pages.append((number, text))
            if on_progress:
                on_progress("extracting", number, total)
    return pages, used_ocr


def _docx_heading_level(paragraph) -> int:
    name = (paragraph.style.name or "") if paragraph.style is not None else ""
    if name == "Title":
        return 1
    for prefix in ("Heading ", "Başlık "):
        if name.startswith(prefix) and name[len(prefix) :].strip().isdigit():
            return min(int(name[len(prefix) :]), 6)
    return 0


def _docx(path: Path) -> Pages:
    doc = Document(str(path))
    parts = []
    for paragraph in doc.paragraphs:
        if not paragraph.text.strip():
            continue
        # Başlık stilleri Markdown başlığına çevrilir; parçalama başlık yolunu buradan çıkarır.
        level = _docx_heading_level(paragraph)
        parts.append(f"{'#' * level} {paragraph.text.strip()}" if level else paragraph.text)
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return [(None, "\n\n".join(parts))]


def _text(path: Path) -> Pages:
    return [(None, formats.decode_text(path.read_bytes()))]


# OCR gerektirmeyen, tek adımda okunan türler.
_SIMPLE: dict[str, Callable[[Path], Pages]] = {
    ".docx": _docx,
    ".pptx": formats.pptx,
    ".xlsx": formats.xlsx,
    ".epub": formats.epub,
    ".eml": formats.eml,
    **dict.fromkeys(TEXT_EXTENSIONS, _text),
    **dict.fromkeys(HTML_EXTENSIONS, formats.html),
    **dict.fromkeys(TABLE_EXTENSIONS, formats.delimited),
}


def extract_pages(path: Path, on_progress: ProgressFn | None = None) -> tuple[Pages, bool]:
    """(sayfalar, OCR kullanıldı mı) döndürür. `on_progress` verilirse PDF sayfa sayfa ilerleme bildirir."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _pdf(path, on_progress)
    if ext in _SIMPLE:
        return _SIMPLE[ext](path), False
    if ext in IMAGE_EXTENSIONS:
        if on_progress:
            on_progress("ocr", 0, 1)
        with Image.open(path) as image:
            return [(None, _ocr(image.convert("RGB")))], True
    raise ValueError(f"Desteklenmeyen dosya türü: {ext}")
