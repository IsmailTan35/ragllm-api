"""Splits text into chunks. There are four strategies:

- `recursive`: fixed size; tries paragraph, then line, sentence and word boundaries (wave 0 behaviour).
- `markdown`:  splits by headings (`#`, `##`...); a section over the size is split internally with `recursive`.
- `sentence`:  splits at sentence boundaries (Turkish abbreviations and ordinals do not end a sentence).
- `semantic`:  splits where the embedding similarity of consecutive sentences drops.

Each chunk is a contiguous substring of the page text: `Chunk.start` / `Chunk.end` give the character
range within the document's full text (pages joined with `PAGE_SEPARATOR`). No strategy crosses a page
boundary. The heading path (`heading_path`) is the headings in effect where the chunk starts.
"""

import math
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal, get_args

SEPARATORS = ["\n\n", "\n", ". ", " "]
PAGE_SEPARATOR = "\n\n"

Strategy = Literal["recursive", "markdown", "sentence", "semantic"]
STRATEGIES: tuple[str, ...] = get_args(Strategy)

MIN_SIZE, MAX_SIZE = 100, 8000

# Function that embeds a list of texts (for the semantic strategy; tests pass a fake one).
Embedder = Callable[[list[str]], Awaitable[list[list[float]]]]
Span = tuple[int, int]


@dataclass(frozen=True)
class ChunkSettings:
    strategy: str = "recursive"
    size: int = 1200
    overlap: int = 200
    # The chunk text is sent for embedding prefixed with the document name and heading path (stored text unchanged).
    contextual: bool = False
    # semantic: split when the cosine similarity between two sentences is below this.
    # If None, it is chosen from the document's own similarity distribution (bottom SEMANTIC_PERCENTILE %).
    semantic_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Geçersiz parçalama stratejisi: {self.strategy!r} (geçerli: {', '.join(STRATEGIES)})")
        if not MIN_SIZE <= self.size <= MAX_SIZE:
            raise ValueError(f"Parça boyutu {MIN_SIZE} ile {MAX_SIZE} arasında olmalı (verilen: {self.size})")
        if not 0 <= self.overlap <= self.size // 2:
            raise ValueError(
                f"Örtüşme 0 ile boyutun yarısı ({self.size // 2}) arasında olmalı (verilen: {self.overlap})"
            )
        if self.semantic_threshold is not None and not 0 < self.semantic_threshold < 1:
            raise ValueError("semantic_threshold 0 ile 1 arasında olmalı")

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Chunk:
    text: str
    start: int
    end: int
    page: int | None = None
    heading_path: tuple[str, ...] = ()


# ---------------------------------------------------------------------------- recursive


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


normalize = _normalize


def _split(text: str, size: int, separators: list[str]) -> list[str]:
    """Splits the text into small pieces of at most `size` length that keep their separators."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(separators):
        if sep not in text:
            continue
        pieces: list[str] = []
        parts = text.split(sep)
        for j, part in enumerate(parts):
            piece = part + sep if j < len(parts) - 1 else part
            if not piece:
                continue
            if len(piece) > size:
                pieces.extend(_split(piece, size, separators[i + 1 :]))
            else:
                pieces.append(piece)
        return pieces
    return [text[i : i + size] for i in range(0, len(text), size)]


def _trim(text: str, start: int, end: int) -> Span:
    """Excludes the whitespace at both ends of the range."""
    piece = text[start:end]
    return start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())


def _recursive_spans(text: str, size: int, overlap: int, lo: int = 0, hi: int | None = None) -> list[Span]:
    """Chunk ranges within `text[lo:hi]`. The ranges are positions in `text`."""
    hi = len(text) if hi is None else hi
    spans: list[Span] = []
    start = pos = lo  # current chunk: text[start:pos]
    for piece in _split(text[lo:hi], size, SEPARATORS):
        if pos > start and (pos - start) + len(piece) > size:
            spans.append(_trim(text, start, pos))
            # Carry the end of the previous chunk to the start of the new one (at a word boundary) to keep context.
            tail = max(start, pos - overlap) if overlap else pos
            space = text.find(" ", tail, pos)
            start = space + 1 if space != -1 else tail
        pos += len(piece)
    if start < pos:
        spans.append(_trim(text, start, pos))
    return [(s, e) for s, e in spans if s < e]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """The `recursive` strategy, texts only (same output as wave 0)."""
    text = _normalize(text)
    return [text[s:e] for s, e in _recursive_spans(text, size, overlap)]


# ---------------------------------------------------------------------------- headings

_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^ {0,3}(```|~~~)")


@dataclass(frozen=True)
class Heading:
    offset: int
    level: int
    title: str


def find_headings(text: str) -> list[Heading]:
    """Finds Markdown (ATX) headings; `#` lines inside code blocks (```) do not count as headings."""
    headings: list[Heading] = []
    offset = 0
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            match = _HEADING_RE.match(line)
            if match and match.group(2):
                headings.append(Heading(offset, len(match.group(1)), match.group(2)))
        offset += len(line) + 1
    return headings


class HeadingTracker:
    """Carries the heading stack through the document (across pages too)."""

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def push(self, heading: Heading) -> None:
        while self._stack and self._stack[-1][0] >= heading.level:
            self._stack.pop()
        self._stack.append((heading.level, heading.title))

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(title for _, title in self._stack)


def _heading_paths(
    text: str, headings: list[Heading], spans: list[Span], tracker: HeadingTracker
) -> list[tuple[str, ...]]:
    """The heading path in effect at the start of each range.

    If the range starts with heading lines (e.g. "# Kitap" with "## Bölüm 1" right below it), they are part
    of the path too; headings that come after body text go into the next chunk's path.
    """
    paths: list[tuple[str, ...]] = []
    cursor = 0  # next unprocessed heading

    # Because of overlap, range starts can move backwards; the stack only winds forward, so the path is
    # computed from the furthest position seen (the difference is at most one overlap).
    for start, end in spans:
        body_from = start  # if only whitespace lies between here and the next heading, it also leads the chunk
        while cursor < len(headings):
            heading = headings[cursor]
            leading = heading.offset < end and not text[body_from : heading.offset].strip()
            if heading.offset > start and not leading:
                break
            tracker.push(heading)
            cursor += 1
            if heading.offset >= start:
                line_end = text.find("\n", heading.offset)
                body_from = len(text) if line_end == -1 else line_end
        paths.append(tracker.path)
    for heading in headings[cursor:]:
        tracker.push(heading)
    return paths


# ---------------------------------------------------------------------------- markdown


def _markdown_spans(text: str, size: int, overlap: int, headings: list[Heading]) -> list[Span]:
    cuts = sorted({0, len(text)} | {h.offset for h in headings})
    sections = [(a, b) for a, b in zip(cuts, cuts[1:], strict=False) if text[a:b].strip()]
    heading_offsets = {h.offset for h in headings}

    # A heading with no body (e.g. a parent heading directly followed by a subheading) must not become a
    # chunk on its own: it is merged with the next section.
    merged: list[Span] = []
    for start, end in sections:
        if merged:
            prev_start, prev_end = merged[-1]
            only_heading = prev_start in heading_offsets and "\n" not in text[prev_start:prev_end].strip()
            if only_heading:
                merged[-1] = (prev_start, end)
                continue
        merged.append((start, end))

    spans: list[Span] = []
    for start, end in merged:
        start, end = _trim(text, start, end)
        if end - start <= size:
            spans.append((start, end))
        else:
            spans.extend(_recursive_spans(text, size, overlap, start, end))
    return [(s, e) for s, e in spans if s < e]


# ---------------------------------------------------------------------------- sentences

# Abbreviations whose trailing period does not end a sentence (lowercase, without the final period).
ABBREVIATIONS = frozenset(
    """
    dr prof doç yrd yard av uzm op müh öğr gör arş sn bn sayın
    bkz bk örn ör krş yak yakl age agm agy
    no nu nr tel fax faks cad sok sk mah apt blv bul kat hz
    sf sy md mad böl çev haz ed yay c s
    alb yzb bnb tğm ütğm tuğg tümg korg org gen
    ltd şti tic san koop ort mür müd bşk gn
    min maks max ort yy
    mr mrs ms jr sr inc co corp st vol fig eq approx est dept vs
    """.split()
)
# Abbreviations that mostly occur mid-sentence but can also end one: split only if an uppercase letter follows.
SOFT_ABBREVIATIONS = frozenset({"vb", "vd", "vs", "etc"})

_TERMINATOR_RE = re.compile(r"([.!?…]+)([\"'”’»)\]]*)(\s+)")
# Markers that start a new block at the beginning of a line: heading, list item, table row.
_BLOCK_START_RE = re.compile(r"\n(?=[ \t]*(?:#{1,6}[ \t]|[-*+•][ \t]|\d{1,3}[.)][ \t]|\|))")
_PARAGRAPH_RE = re.compile(r"\n[ \t]*\n\s*")
_HEADING_LINE_RE = re.compile(r"^[ \t]*#{1,6}[ \t][^\n]*\n", re.MULTILINE)
_LEADING_PUNCT = "\"'“‘«([{-–—"


def _lower_tr(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()


def _is_sentence_end(text: str, match: re.Match) -> bool:
    """Is `match` (punctuation + whitespace) really a sentence end?"""
    following = text[match.end() : match.end() + 1]
    if not following:
        return False
    marks = match.group(1)
    if "\n\n" in match.group(3):
        return True
    # A sentence does not start with a lowercase letter: "3 gün (bkz. ek) sürer", "Ne? dedi." are not split.
    if following.islower():
        return False
    if marks != ".":
        return True

    # The word before the period.
    token_start = match.start()
    while token_start > 0 and not text[token_start - 1].isspace():
        token_start -= 1
    token = _lower_tr(text[token_start : match.start()].lstrip(_LEADING_PUNCT))
    if not token:
        return True
    if token in SOFT_ABBREVIATIONS:
        return following.isupper()
    if token in ABBREVIATIONS:
        return False
    # Name initial: "A. Yılmaz".
    if len(token) == 1 and token.isalpha():
        return False
    # Dotted abbreviation: "T.C.", "A.Ş.", "M.Ö.", "e.g.".
    parts = token.split(".")
    if len(parts) > 1 and all(part.isalpha() and len(part) <= 3 for part in parts):
        return False
    # Ordinal: "3. madde", "2. Dünya Savaşı", "15. Bölüm".
    if token.isdigit() and len(token) <= 3:
        return False
    return True


def split_sentences(text: str, lo: int = 0, hi: int | None = None) -> list[Span]:
    """Sentence ranges within `text[lo:hi]`. Ranges start and end without whitespace, in order, non-overlapping.

    A paragraph break (blank line), a heading line and a list item are always boundaries; a single line break
    is not (in PDF and hand-wrapped Markdown text, sentences are split across lines).
    """
    hi = len(text) if hi is None else hi
    cuts = {lo, hi}
    for pattern in (_PARAGRAPH_RE, _BLOCK_START_RE, _HEADING_LINE_RE):
        for match in pattern.finditer(text, lo, hi):
            cuts.add(match.end())
    for match in _TERMINATOR_RE.finditer(text, lo, hi):
        if _is_sentence_end(text, match):
            cuts.add(match.end())
    ordered = sorted(cuts)
    spans = [_trim(text, a, b) for a, b in zip(ordered, ordered[1:], strict=False)]
    return [(s, e) for s, e in spans if s < e]


def _sentence_units(text: str, size: int, lo: int = 0, hi: int | None = None) -> list[Span]:
    """Sentences; a sentence longer than `size` (e.g. unpunctuated text) is split at word boundaries."""
    units: list[Span] = []
    for start, end in split_sentences(text, lo, hi):
        if end - start <= size:
            units.append((start, end))
        else:
            units.extend(_recursive_spans(text, size, 0, start, end))
    return units


def _pack(
    units: list[Span], size: int, overlap: int, breaks: frozenset[int] = frozenset(), min_size: int = 0
) -> list[Span]:
    """Joins consecutive units (sentences) up to the `size` limit.

    `breaks`: places where a split is wanted BEFORE unit i (semantic); applied once the chunk reaches `min_size`.
    `overlap`: the new chunk starts with the trailing sentences of the previous one totalling at most `overlap` chars.
    """
    spans: list[Span] = []
    current: list[int] = []  # unit indices

    def length(indices: list[int]) -> int:
        return units[indices[-1]][1] - units[indices[0]][0] if indices else 0

    for i, (_start, end) in enumerate(units):
        if current:
            would_be = end - units[current[0]][0]
            wanted = i in breaks and length(current) >= min_size
            if would_be > size or wanted:
                spans.append((units[current[0]][0], units[current[-1]][1]))
                carried: list[int] = []
                if overlap and not wanted:
                    for j in reversed(current[1:]):
                        if units[current[-1]][1] - units[j][0] > overlap:
                            break
                        carried.insert(0, j)
                    # If the new sentence plus the carried ones exceeds the limit, give up the overlap.
                    if carried and end - units[carried[0]][0] > size:
                        carried = []
                current = carried
        current.append(i)
    if current:
        spans.append((units[current[0]][0], units[current[-1]][1]))
    return spans


# ---------------------------------------------------------------------------- semantic

# If no threshold is given: the lowest this-many percent of the similarities count as split points.
SEMANTIC_PERCENTILE = 30
# The embedding of a single sentence is noisy (heading, list item); so the groups of SEMANTIC_GROUP sentences to
# the left and right of each boundary are compared. The groups do not overlap, so the drop lands on the boundary.
SEMANTIC_GROUP = 2


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percent / 100
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def semantic_breaks(similarities: list[float], threshold: float | None) -> frozenset[int]:
    """`similarities[i]`: similarity between sentences i and i+1. Returned set: indices of sentences to split before."""
    if not similarities:
        return frozenset()
    limit = threshold if threshold is not None else _percentile(similarities, SEMANTIC_PERCENTILE)
    return frozenset(i + 1 for i, value in enumerate(similarities) if value <= limit)


async def _semantic_spans(
    text: str, size: int, threshold: float | None, embed: Embedder, lo: int = 0, hi: int | None = None
) -> list[Span]:
    units = _sentence_units(text, size, lo, hi)
    if len(units) < 3:
        return _pack(units, size, 0)
    # groups[j]: the group starting at sentence j. The last groups get shorter (the last sentence stands alone).
    count = len(units)
    groups = [text[units[j][0] : units[min(count - 1, j + SEMANTIC_GROUP - 1)][1]] for j in range(count)]
    first = text[units[0][0] : units[0][1]]
    vectors = await embed([first, *groups])
    first_vector, group_vectors = vectors[0], vectors[1:]
    similarities = []
    for i in range(count - 1):  # boundary between sentences i and i+1
        left = group_vectors[i - SEMANTIC_GROUP + 1] if i >= SEMANTIC_GROUP - 1 else first_vector
        similarities.append(cosine(left, group_vectors[i + 1]))
    # A heading line is a topic change too: windowed embedding blends short headings into their neighbours,
    # so the similarity drop does not always land right before the heading.
    headings = {
        i for i, (start, end) in enumerate(units) if i and _HEADING_RE.match(text[start:end].split("\n", 1)[0])
    }
    breaks = semantic_breaks(similarities, threshold) | headings
    # To avoid single-sentence chunks, a split point is applied only once the chunk reaches a certain size.
    return _pack(units, size, 0, frozenset(breaks), min_size=max(size // 6, 80))


# ---------------------------------------------------------------------------- document level

Pages = Sequence[tuple[int | None, str]]


def page_offsets(pages: Pages) -> list[int]:
    """Start position of each page within the full text (pages joined with `PAGE_SEPARATOR`)."""
    offsets: list[int] = []
    position = 0
    for _page, text in pages:
        offsets.append(position)
        position += len(text) + len(PAGE_SEPARATOR)
    return offsets


def full_text(pages: Pages) -> str:
    return PAGE_SEPARATOR.join(text for _page, text in pages)


async def chunk_pages(pages: Pages, settings: ChunkSettings, embed: Embedder | None = None) -> list[Chunk]:
    """Chunks the pages (normalized texts) with the selected strategy.

    The `semantic` strategy needs `embed`. Chunk ranges are relative to the full text (see `page_offsets`).
    """
    if settings.strategy == "semantic" and embed is None:
        raise ValueError("semantic stratejisi için embedding fonksiyonu gerekir")

    chunks: list[Chunk] = []
    tracker = HeadingTracker()
    for (page, text), base in zip(pages, page_offsets(pages), strict=True):
        headings = find_headings(text)
        if settings.strategy == "markdown":
            spans = _markdown_spans(text, settings.size, settings.overlap, headings)
        elif settings.strategy == "sentence":
            spans = _pack(_sentence_units(text, settings.size), settings.size, settings.overlap)
        elif settings.strategy == "semantic":
            spans = await _semantic_spans(text, settings.size, settings.semantic_threshold, embed)
        else:
            spans = _recursive_spans(text, settings.size, settings.overlap)
        paths = _heading_paths(text, headings, spans, tracker)
        for (start, end), path in zip(spans, paths, strict=True):
            chunks.append(Chunk(text[start:end], base + start, base + end, page, path))
    return chunks


def embedding_text(chunk: Chunk, filename: str, contextual: bool) -> str:
    """Text sent for embedding. In contextual mode the chunk is prefixed with the document name and heading path."""
    if not contextual:
        return chunk.text
    lines = [f"Belge: {filename}"]
    if chunk.heading_path:
        lines.append("Başlık: " + " > ".join(chunk.heading_path))
    return "\n".join(lines) + "\n\n" + chunk.text
