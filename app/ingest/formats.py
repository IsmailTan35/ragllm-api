"""Source types added in wave 1: HTML, PPTX, XLSX, CSV, EPUB and email (.eml).

Each function returns `[(page_no | None, text), ...]`. Page: the slide in PPTX, the worksheet in XLSX/CSV,
the chapter order in EPUB. Headings are written with `#`; the chunking side derives the heading path from them.
"""

import csv
import io
import posixpath
import zipfile
from datetime import date, datetime, time
from email import policy
from email.parser import BytesParser
from pathlib import Path
from urllib.parse import unquote
from xml.etree import ElementTree

from .html_text import html_to_text

Pages = list[tuple[int | None, str]]

# Limit on the total chapter size extracted from an EPUB (against zip bombs).
EPUB_MAX_UNCOMPRESSED = 200 * 1024 * 1024


def decode_text(raw: bytes) -> str:
    """UTF-8 (with or without BOM), otherwise Windows-1254 (Turkish ANSI)."""
    for encoding in ("utf-8-sig", "cp1254"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


# ---------------------------------------------------------------------------- HTML


def html(path: Path) -> Pages:
    _title, text = html_to_text(path.read_bytes())
    return [(None, text)]


# ---------------------------------------------------------------------------- tables (XLSX, CSV)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Evet" if value else "Hayır"
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.10g}"
    if isinstance(value, datetime):
        return value.date().isoformat() if value.time() == time(0) else value.isoformat(sep=" ", timespec="minutes")
    if isinstance(value, date | time):
        return value.isoformat()
    return " ".join(str(value).split())


def rows_to_text(rows: list[list[str]], title: str | None = None) -> str:
    """Turns table rows into text so that each row is understandable on its own.

    The first non-empty row is taken as the header; each later row becomes a single line of the form
    `Header: value; Header: value`. That way every chunk carries the column names wherever the table is split.
    """
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    lines: list[str] = [f"# {title}"] if title else []
    if not rows:
        return "\n\n".join(lines)
    header, body = rows[0], rows[1:]
    if not body:
        lines.append(" | ".join(cell for cell in header if cell))
        return "\n\n".join(lines)
    names = [name.strip() or f"Sütun {i + 1}" for i, name in enumerate(header)]
    records = []
    for row in body:
        pairs = []
        for i, cell in enumerate(row):
            if cell.strip():
                name = names[i] if i < len(names) else f"Sütun {i + 1}"
                pairs.append(f"{name}: {cell.strip()}")
        records.append("; ".join(pairs))
    lines.append("\n".join(records))
    return "\n\n".join(lines)


def xlsx(path: Path) -> Pages:
    from openpyxl import load_workbook

    # data_only: reads the last value Excel saved for formulas (not the formula text).
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        pages: Pages = []
        for number, sheet in enumerate(workbook.worksheets, start=1):
            rows = [[_cell(value) for value in row] for row in sheet.iter_rows(values_only=True)]
            pages.append((number, rows_to_text(rows, sheet.title)))
        return pages
    finally:
        workbook.close()


def _sniff_delimiter(sample: str, default: str = ",") -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return default


def delimited(path: Path) -> Pages:
    """CSV / TSV: the delimiter (comma, semicolon, tab, pipe) is detected from the first lines."""
    text = decode_text(path.read_bytes())
    default = "\t" if path.suffix.lower() == ".tsv" else ","
    delimiter = _sniff_delimiter(text[:8192], default)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows = [[" ".join(cell.split()) for cell in row] for row in reader]
    return [(1, rows_to_text(rows))]


# ---------------------------------------------------------------------------- PPTX


def _shape_texts(shapes, skip=None) -> list[str]:
    texts: list[str] = []
    for shape in shapes:
        if skip is not None and shape.shape_id == skip.shape_id:
            continue
        if hasattr(shape, "shapes"):  # group
            texts.extend(_shape_texts(shape.shapes, skip))
            continue
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                cells = [" ".join(cell.text.split()) for cell in row.cells]
                if any(cells):
                    texts.append(" | ".join(cells))
            continue
        if shape.has_text_frame:
            lines = [" ".join(p.text.split()) for p in shape.text_frame.paragraphs]
            lines = [line for line in lines if line]
            if lines:
                texts.append("\n".join(lines))
    return texts


def pptx(path: Path) -> Pages:
    from pptx import Presentation

    presentation = Presentation(str(path))
    pages: Pages = []
    for number, slide in enumerate(presentation.slides, start=1):
        parts: list[str] = []
        title_shape = slide.shapes.title
        if title_shape is not None and title_shape.has_text_frame:
            title = " ".join(title_shape.text_frame.text.split())
            if title:
                parts.append(f"# {title}")
        parts.extend(_shape_texts(slide.shapes, skip=title_shape))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Konuşmacı notu: {notes}")
        pages.append((number, "\n\n".join(parts)))
    return pages


# ---------------------------------------------------------------------------- EPUB


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element, name: str):
    return [child for child in element.iter() if _local(child.tag) == name]


def epub(path: Path) -> Pages:
    """Returns the chapters in reading order (spine); the page number is the chapter order."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise ValueError("The EPUB file could not be opened (not a valid zip).") from exc
    with archive:
        try:
            container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
            rootfiles = _children(container, "rootfile")
            opf_path = rootfiles[0].attrib["full-path"]
            package = ElementTree.fromstring(archive.read(opf_path))
        except (KeyError, IndexError, ElementTree.ParseError) as exc:
            raise ValueError(
                "The EPUB structure could not be read (container.xml or the package file is missing/broken)."
            ) from exc

        manifest = {item.attrib.get("id"): item.attrib for item in _children(package, "item")}
        base = posixpath.dirname(opf_path)
        names = set(archive.namelist())
        pages: Pages = []
        total = 0
        for itemref in _children(package, "itemref"):
            item = manifest.get(itemref.attrib.get("idref"))
            if item is None or "nav" in item.get("properties", "").split():
                continue
            if item.get("media-type") not in ("application/xhtml+xml", "text/html"):
                continue
            name = posixpath.normpath(posixpath.join(base, unquote(item.get("href", "").split("#")[0])))
            if name not in names:
                continue
            total += archive.getinfo(name).file_size
            if total > EPUB_MAX_UNCOMPRESSED:
                raise ValueError("The EPUB exceeds the size limit when unpacked.")
            _title, text = html_to_text(archive.read(name), main_only=False)
            if text:
                pages.append((len(pages) + 1, text))
    if not pages:
        raise ValueError("No readable chapter found in the EPUB.")
    return pages


# ---------------------------------------------------------------------------- email


def eml(path: Path) -> Pages:
    """Subject and basic headers, then the body (plain text preferred; otherwise the HTML body is converted)."""
    with path.open("rb") as handle:
        message = BytesParser(policy=policy.default).parse(handle)
    parts: list[str] = []
    subject = " ".join(str(message.get("subject", "")).split())
    if subject:
        parts.append(f"# {subject}")
    header_lines = []
    for label, name in (("Kimden", "from"), ("Kime", "to"), ("Bilgi", "cc"), ("Tarih", "date")):
        value = " ".join(str(message.get(name, "")).split())
        if value:
            header_lines.append(f"{label}: {value}")
    if header_lines:
        parts.append("\n".join(header_lines))

    body = message.get_body(preferencelist=("plain", "html"))
    if body is not None:
        try:
            content = body.get_content()
        except (LookupError, UnicodeError):  # unknown or broken character set
            content = decode_text(body.get_payload(decode=True) or b"")
        if body.get_content_type() == "text/html":
            _title, content = html_to_text(content, main_only=False)
        if content.strip():
            parts.append(content.strip())

    attachments = [name for name in (part.get_filename() for part in message.iter_attachments()) if name]
    if attachments:
        parts.append("Ekler: " + ", ".join(attachments))
    return [(None, "\n\n".join(parts))]
