"""Extracts text from uploaded files. Each result is a (page_no | None, text) pair.

PDF, DOCX, plain text and images are here; HTML, PPTX, XLSX, CSV, EPUB and email are in `formats.py`.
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

# If a PDF page has fewer characters than this, the page is treated as scanned and OCR is run.
MIN_TEXT_CHARS = 50
OCR_DPI = 200

Pages = list[tuple[int | None, str]]
# Progress callback: (stage, done, total). The stage is "extracting" or "ocr". Extraction runs in a separate
# thread, so the function must only do simple assignments (see app.ingest.service.Progress).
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
                # OCR advances page by page; in a long scanned document the current page is visible.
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
        # Heading styles are turned into Markdown headings; chunking derives the heading path from them.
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


# Types that need no OCR and are read in a single step.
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
    """Returns (pages, whether OCR was used). If `on_progress` is given, a PDF reports progress page by page."""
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
