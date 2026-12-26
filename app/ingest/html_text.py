"""Extracts the main text from HTML: noise such as navigation, footer and sidebar is dropped and the rest
is converted to Markdown-like plain text (headings `#`, list items `-`, table rows ` | `).

Writing headings with `#` lets the chunking side derive the heading path (heading_path).
"""

import re

from bs4 import BeautifulSoup
from bs4.element import CData, NavigableString, PreformattedString, Tag

# Tags that are always dropped.
NOISE_TAGS = [
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "embed",
    "nav", "footer", "aside", "button", "select", "dialog", "menu", "head",
]  # fmt: skip
NOISE_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog", "alert"}
# Names that count as noise when they occur as a whole word in class / id.
NOISE_HINT = re.compile(
    r"(?:^|[-_\s])(nav|navbar|navigation|menu|footer|sidebar|breadcrumbs?|cookies?|consent|advert|ads?|"
    r"share|social|related|comments?|newsletter|popup|modal|skip|toc)(?:[-_\s]|$)",
    re.IGNORECASE,
)
# Ids tried for the main content (in order).
MAIN_IDS = ("main-content", "main", "content", "article", "post")
# An element matched by a hint is not removed if it holds more than this share of the root's text (false-match guard).
MAX_NOISE_SHARE = 0.5

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
BLOCKS = {
    "p", "div", "section", "article", "main", "header", "blockquote", "pre", "table", "thead", "tbody",
    "tfoot", "ul", "ol", "dl", "dt", "dd", "figure", "figcaption", "address", "details", "summary", "hr",
}  # fmt: skip


# Containers whose direct children are rows: the whitespace between them is not text.
CONTAINERS = {"ul", "ol", "table", "thead", "tbody", "tfoot", "tr", "dl"}


def parse(html: str | bytes, encoding: str | None = None) -> BeautifulSoup:
    """Decoded directly if it is UTF-8; otherwise BeautifulSoup detects the character set (header / <meta>)."""
    if isinstance(html, bytes):
        try:
            html = html.decode("utf-8-sig")
        except UnicodeDecodeError:
            return BeautifulSoup(html, "html.parser", from_encoding=encoding)
    return BeautifulSoup(html, "html.parser")


def _text_length(node: Tag) -> int:
    return len(node.get_text(" ", strip=True))


def page_title(soup: BeautifulSoup) -> str:
    meta = soup.find("meta", attrs={"property": "og:title"})
    candidates = [
        meta.get("content") if isinstance(meta, Tag) else None,
        soup.title.get_text(" ", strip=True) if soup.title else None,
        soup.h1.get_text(" ", strip=True) if soup.h1 else None,
    ]
    for candidate in candidates:
        if candidate and candidate.strip():
            return re.sub(r"\s+", " ", candidate).strip()
    return ""


def _main_root(soup: BeautifulSoup) -> Tag:
    body = soup.body or soup
    for candidate in (soup.find("main"), soup.find(attrs={"role": "main"})):
        if isinstance(candidate, Tag) and _text_length(candidate) > 0:
            return candidate
    articles = soup.find_all("article")
    if len(articles) == 1 and _text_length(articles[0]) > 0:
        return articles[0]
    for name in MAIN_IDS:
        candidate = soup.find(id=name)
        # The id may be misplaced: it is not used unless it holds a significant part of the page text.
        if isinstance(candidate, Tag) and _text_length(candidate) >= 0.3 * max(_text_length(body), 1):
            return candidate
    return body


def _remove_noise(root: Tag) -> None:
    # Page header: dropped if it contains navigation or no heading at all (a <header> with the article title stays).
    for header in root.find_all("header"):
        if not header.decomposed and (header.find("nav") or not header.find(list(HEADINGS))):
            header.decompose()
    for tag in root.find_all(NOISE_TAGS):
        if not tag.decomposed:
            tag.decompose()
    for tag in root.find_all(attrs={"role": True}):
        if not tag.decomposed and str(tag.get("role", "")).lower() in NOISE_ROLES:
            tag.decompose()
    for tag in root.find_all(attrs={"aria-hidden": "true"}):
        if not tag.decomposed:
            tag.decompose()

    total = max(_text_length(root), 1)
    for tag in root.find_all(True):
        if tag.decomposed or tag.name in ("body", "main", "article"):
            continue
        classes = tag.get("class") or []
        label = " ".join([*classes, str(tag.get("id") or "")]) if isinstance(classes, list) else str(classes)
        # <form>: a search box or subscription form is noise; but some sites wrap the whole page in a form.
        hinted = tag.name == "form" or (label.strip() and NOISE_HINT.search(label))
        if hinted and _text_length(tag) <= MAX_NOISE_SHARE * total:
            tag.decompose()


def _inline(node: Tag) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True))


def _render(node, out: list[str], pre: bool = False) -> None:
    if isinstance(node, NavigableString):
        if isinstance(node, PreformattedString) and not isinstance(node, CData):
            return  # comment, doctype, processing instruction
        if not pre and not node.strip() and node.parent is not None and node.parent.name in CONTAINERS:
            return  # formatting whitespace between list items and table rows
        out.append(str(node) if pre else re.sub(r"\s+", " ", str(node)))
        return
    if not isinstance(node, Tag):
        return
    name = node.name.lower()
    if name in HEADINGS:
        title = _inline(node)
        if title:
            out.append(f"\n\n{'#' * HEADINGS[name]} {title}\n\n")
        return
    if name == "br":
        out.append("\n")
        return
    if name == "tr":
        cells = [_inline(cell) for cell in node.find_all(["th", "td"], recursive=False)]
        if any(cells):
            out.append("\n" + " | ".join(cells))
        return
    if name == "li":
        out.append("\n- ")
        for child in node.children:
            _render(child, out, pre)
        return
    if name == "img":
        alt = str(node.get("alt") or "").strip()
        if alt:
            out.append(f" {alt} ")
        return
    block = name in BLOCKS
    if block:
        out.append("\n\n")
    for child in node.children:
        _render(child, out, pre or name == "pre")
    if block:
        out.append("\n\n")


def _clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    # List item containing a block (<p>, <div>): do not leave the marker on a line of its own.
    text = re.sub(r"(^|\n)-\n+(?=[^\n-])", r"\1- ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def render(root: Tag) -> str:
    out: list[str] = []
    try:
        _render(root, out)
    except RecursionError:  # extremely deeply nested tags
        return _clean(root.get_text("\n"))
    return _clean("".join(out))


def html_to_text(html: str | bytes, encoding: str | None = None, main_only: bool = True) -> tuple[str, str]:
    """Returns (title, text). With `main_only` off, noise is removed but no main content is sought (EPUB chapters)."""
    soup = parse(html, encoding)
    title = page_title(soup)
    root = _main_root(soup) if main_only else (soup.body or soup)
    _remove_noise(root)
    text = render(root)
    # If the page title is not a heading in the text it is added at the top: context for the heading path and search.
    if main_only and title and text and not re.search(r"^# ", text, re.MULTILINE):
        text = f"# {title}\n\n{text}"
    return title, text
