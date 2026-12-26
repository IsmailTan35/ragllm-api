"""HTML'den ana metni çıkarır: gezinme, altbilgi, kenar çubuğu gibi gürültü atılır, kalan içerik
Markdown benzeri düz metne çevrilir (başlıklar `#`, liste maddeleri `-`, tablo satırları ` | `).

Başlıkların `#` ile yazılması parçalama tarafında başlık yolunun (heading_path) çıkarılmasını sağlar.
"""

import re

from bs4 import BeautifulSoup
from bs4.element import CData, NavigableString, PreformattedString, Tag

# Her zaman atılan etiketler.
NOISE_TAGS = [
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "object", "embed",
    "nav", "footer", "aside", "button", "select", "dialog", "menu", "head",
]  # fmt: skip
NOISE_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog", "alert"}
# class / id içinde tam kelime olarak geçerse gürültü sayılan adlar.
NOISE_HINT = re.compile(
    r"(?:^|[-_\s])(nav|navbar|navigation|menu|footer|sidebar|breadcrumbs?|cookies?|consent|advert|ads?|"
    r"share|social|related|comments?|newsletter|popup|modal|skip|toc)(?:[-_\s]|$)",
    re.IGNORECASE,
)
# Ana içerik için denenen kimlikler (sırayla).
MAIN_IDS = ("main-content", "main", "content", "article", "post")
# İpucuna göre silinen öğe, kökteki metnin bu oranından fazlasını taşıyorsa silinmez (yanlış eşleşme koruması).
MAX_NOISE_SHARE = 0.5

HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
BLOCKS = {
    "p", "div", "section", "article", "main", "header", "blockquote", "pre", "table", "thead", "tbody",
    "tfoot", "ul", "ol", "dl", "dt", "dd", "figure", "figcaption", "address", "details", "summary", "hr",
}  # fmt: skip


# Doğrudan çocukları satır olan kaplar: aralarındaki boşluk metin değildir.
CONTAINERS = {"ul", "ol", "table", "thead", "tbody", "tfoot", "tr", "dl"}


def parse(html: str | bytes, encoding: str | None = None) -> BeautifulSoup:
    """UTF-8 ise doğrudan çözülür; değilse karakter kümesini (başlık / <meta>) BeautifulSoup bulur."""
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
        # Kimlik yanlış yere konmuş olabilir: sayfa metninin kayda değer kısmını taşımıyorsa kullanılmaz.
        if isinstance(candidate, Tag) and _text_length(candidate) >= 0.3 * max(_text_length(body), 1):
            return candidate
    return body


def _remove_noise(root: Tag) -> None:
    # Sayfa üstbilgisi: içinde gezinme varsa ya da hiç başlık yoksa atılır (makale başlığını taşıyan <header> kalır).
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
        # <form>: arama kutusu ve abonelik formu gürültüdür; ama bazı siteler tüm sayfayı bir forma sarar.
        hinted = tag.name == "form" or (label.strip() and NOISE_HINT.search(label))
        if hinted and _text_length(tag) <= MAX_NOISE_SHARE * total:
            tag.decompose()


def _inline(node: Tag) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True))


def _render(node, out: list[str], pre: bool = False) -> None:
    if isinstance(node, NavigableString):
        if isinstance(node, PreformattedString) and not isinstance(node, CData):
            return  # yorum, doctype, işlem yönergesi
        if not pre and not node.strip() and node.parent is not None and node.parent.name in CONTAINERS:
            return  # liste maddeleri ve tablo satırları arasındaki biçim boşluğu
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
    # İçinde blok (<p>, <div>) taşıyan liste maddesi: işaret kendi satırında kalmasın.
    text = re.sub(r"(^|\n)-\n+(?=[^\n-])", r"\1- ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def render(root: Tag) -> str:
    out: list[str] = []
    try:
        _render(root, out)
    except RecursionError:  # aşırı derin iç içe etiketler
        return _clean(root.get_text("\n"))
    return _clean("".join(out))


def html_to_text(html: str | bytes, encoding: str | None = None, main_only: bool = True) -> tuple[str, str]:
    """(başlık, metin) döndürür. `main_only` kapalıysa gürültü ayıklanır ama ana içerik aranmaz (EPUB bölümleri)."""
    soup = parse(html, encoding)
    title = page_title(soup)
    root = _main_root(soup) if main_only else (soup.body or soup)
    _remove_noise(root)
    text = render(root)
    # Sayfa başlığı metinde başlık olarak geçmiyorsa en üste eklenir: başlık yolu ve arama için bağlam verir.
    if main_only and title and text and not re.search(r"^# ", text, re.MULTILINE):
        text = f"# {title}\n\n{text}"
    return title, text
