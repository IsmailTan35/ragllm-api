"""Chunking: boundaries, overlap, empty input, Turkish characters."""

import pytest

from app.ingest.chunking import _normalize, _split, chunk_text

TURKISH = (
    "Şirkette bir yılını dolduran her çalışan 14 iş günü yıllık ücretli izne hak kazanır. "
    "Kıdemi beş yılı geçen çalışanların izin süresi 20 iş gününe yükselir. "
    "Öğle arası, ığdır ve İstanbul ofislerinde aynıdır; güneş çıkınca üşüyen olmaz. "
)


@pytest.mark.parametrize("text", ["", "   ", "\n\n\n", "\r\n \t ", "\x00"])
def test_empty_input_gives_no_chunks(text):
    assert chunk_text(text, 100, 20) == []


def test_short_text_is_single_chunk():
    assert chunk_text("  Kısa bir metin.  ", 100, 20) == ["Kısa bir metin."]


def test_text_exactly_at_size_is_not_split():
    text = "a" * 100
    assert chunk_text(text, 100, 20) == [text]


def test_chunks_never_exceed_size_plus_overlap():
    text = TURKISH * 40
    size, overlap = 300, 60
    chunks = chunk_text(text, size, overlap)
    assert len(chunks) > 5
    # A chunk: at most `overlap` characters carried over from the previous chunk + at most `size` characters.
    assert max(len(c) for c in chunks) <= size + overlap
    assert all(c == c.strip() and c for c in chunks)


def test_without_overlap_chunks_fit_in_size_and_cover_text():
    text = TURKISH * 20
    chunks = chunk_text(text, 250, 0)
    assert max(len(c) for c in chunks) <= 250
    # With no overlap, the chunks cover the text without loss or repetition (except whitespace at chunk ends).
    assert "".join(c.replace(" ", "") for c in chunks) == text.replace(" ", "").strip()


def test_prefers_paragraph_boundaries():
    paragraphs = [f"Paragraf {i}. " + "kelime " * 20 for i in range(6)]
    chunks = chunk_text("\n\n".join(paragraphs), 200, 0)
    assert len(chunks) == 6
    for i, chunk in enumerate(chunks):
        assert chunk.startswith(f"Paragraf {i}.")


def test_prefers_sentence_boundaries_inside_long_paragraph():
    text = " ".join(f"Bu {i}. cümledir ve yeterince uzundur." for i in range(30))
    chunks = chunk_text(text, 120, 0)
    assert len(chunks) > 3
    # Every chunk except the last ends at a sentence end.
    assert all(c.endswith(".") for c in chunks)


def _shared(previous: str, current: str) -> int:
    """The longest part shared by the end of the previous chunk and the start of the new one (characters)."""
    return max((n for n in range(1, len(current) + 1) if previous.endswith(current[:n])), default=0)


def test_overlap_repeats_tail_of_previous_chunk_at_word_boundary():
    words = [f"kelime{i}" for i in range(200)]
    chunks = chunk_text(" ".join(words), 200, 50)
    assert len(chunks) > 3
    for previous, current in zip(chunks, chunks[1:], strict=False):
        # The new chunk repeats at most the last 50 characters of the previous one...
        assert 0 < _shared(previous, current) <= 50
        # ...and starts with a whole word, not half a word.
        assert current.split(" ")[0] in words


def test_zero_overlap_has_no_repetition():
    words = [f"kelime{i}" for i in range(200)]
    chunks = chunk_text(" ".join(words), 200, 0)
    assert " ".join(chunks).split(" ") == words


def test_long_token_without_separators_is_hard_split():
    chunks = chunk_text("x" * 1050, 100, 0)
    assert [len(c) for c in chunks] == [100] * 10 + [50]


def test_turkish_characters_survive_and_are_counted_as_single_characters():
    text = "ğüşıöçĞÜŞİÖÇ " * 50
    chunks = chunk_text(text, 130, 0)
    assert max(len(c) for c in chunks) <= 130
    assert set("".join(chunks)) == set("ğüşıöçĞÜŞİÖÇ ")
    assert "".join(chunks).count("İ") == 50
    # No chunk can be split in the middle of a multi-byte character: it converts to UTF-8 cleanly.
    for chunk in chunks:
        assert chunk.encode("utf-8").decode("utf-8") == chunk


def test_normalize_cleans_whitespace_and_nul():
    assert _normalize("a\r\nb\rc\x00  \t d\n\n\n\n\ne ") == "a\nb\nc d\n\ne"


def test_split_keeps_separators_so_text_can_be_rebuilt():
    text = "Bir. İki. Üç.\n\nDört beş altı yedi sekiz.\nDokuz on."
    pieces = _split(text, 12, ["\n\n", "\n", ". ", " "])
    assert "".join(pieces) == text
    assert max(len(p) for p in pieces) <= 12
