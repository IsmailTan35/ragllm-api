"""Chunking strategies: recursive, markdown, sentence, semantic; heading path, character range, settings."""

import asyncio

import pytest

from app.ingest import chunking
from app.ingest.chunking import (
    Chunk,
    ChunkSettings,
    chunk_pages,
    chunk_text,
    embedding_text,
    find_headings,
    full_text,
    normalize,
    page_offsets,
    semantic_breaks,
    split_sentences,
)

MARKDOWN = normalize(
    """# İzin Politikası

Bu belge çalışanların izin haklarını açıklar. Politika tüm ofislerde geçerlidir.

## İzin Süreleri

Bir yılını dolduran her çalışan 14 iş günü izne hak kazanır. Kıdemi beş yılı geçenlerde süre 20 iş günüdür.

### Kıdem Hesabı

Kıdem, işe giriş tarihinden başlar. Deneme süresi kıdeme dahildir.

## Hastalık İzni

İki günü aşan rahatsızlıklarda sağlık raporu zorunludur.

```
# bu bir başlık değil, kod yorumu
```
"""
)


def run(pages, **settings):
    embed = settings.pop("embed", None)
    return asyncio.run(chunk_pages(pages, ChunkSettings(**settings), embed))


def sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in split_sentences(text)]


# ---------------------------------------------------------------------------- settings


def test_settings_defaults_match_wave0():
    assert ChunkSettings().as_dict() == {
        "strategy": "recursive",
        "size": 1200,
        "overlap": 200,
        "contextual": False,
        "semantic_threshold": None,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "rastgele"},
        {"size": 50},
        {"size": 9000},
        {"size": 400, "overlap": 201},
        {"overlap": -1},
        {"semantic_threshold": 1.5},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ChunkSettings(**kwargs)


def test_semantic_requires_embedder():
    with pytest.raises(ValueError, match="embedding"):
        run([(None, MARKDOWN)], strategy="semantic")


# ---------------------------------------------------------------------------- common invariants


async def fake_embed(texts: list[str]) -> list[list[float]]:
    """Fake embedding steered by the topic word: sentences on the same topic get the same vector."""
    topics = ["izin", "kıdem", "rapor", "sunucu", "yedek"]
    return [[1.0 if topic in text.replace("İ", "i").lower() else 0.01 for topic in topics] for text in texts]


@pytest.mark.parametrize("strategy", chunking.STRATEGIES)
def test_every_chunk_is_exact_slice_of_full_text(strategy):
    pages = [(1, MARKDOWN), (2, normalize("## Ek\n\nİkinci sayfanın metni. " + "Kelime dolu bir cümle daha. " * 30))]
    chunks = run(pages, strategy=strategy, size=300, overlap=60, embed=fake_embed)
    text = full_text(pages)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.text == text[chunk.start : chunk.end]
        assert chunk.text == chunk.text.strip() and chunk.text
    # Order is preserved and no chunk crosses a page boundary.
    assert [c.start for c in chunks] == sorted(c.start for c in chunks)
    second_page_start = page_offsets(pages)[1]
    for chunk in chunks:
        assert (chunk.page == 1 and chunk.end <= second_page_start - 2) or (
            chunk.page == 2 and chunk.start >= second_page_start
        )


@pytest.mark.parametrize("strategy", chunking.STRATEGIES)
def test_empty_pages_give_no_chunks(strategy):
    assert run([(1, ""), (2, "")], strategy=strategy, embed=fake_embed) == []


def test_strategies_produce_different_chunks():
    # Headed sections + a long unheaded section that changes topic: all four strategies split differently.
    body = "İzin talebi portal üzerinden yapılır. " * 4 + "Sunucu günlükleri otuz gün saklanır. " * 4
    text = normalize(MARKDOWN + "\n\n## Karışık\n\n" + body)
    results = {}
    for strategy in chunking.STRATEGIES:
        chunks = run([(None, text)], strategy=strategy, size=260, overlap=40, semantic_threshold=0.6, embed=fake_embed)
        results[strategy] = tuple((c.start, c.end) for c in chunks)
    assert len(set(results.values())) == 4, results


def test_page_offsets_follow_page_separator():
    pages = [(1, "abc"), (2, ""), (3, "defg")]
    assert page_offsets(pages) == [0, 5, 7]
    assert full_text(pages) == "abc\n\n\n\ndefg"
    assert full_text(pages)[7:] == "defg"


# ---------------------------------------------------------------------------- recursive


def test_recursive_matches_wave0_chunk_text():
    text = MARKDOWN + "\n\n" + "Uzun bir paragraf cümlesi burada devam ediyor. " * 80
    for size, overlap in [(1200, 200), (300, 60), (150, 0)]:
        chunks = run([(None, normalize(text))], strategy="recursive", size=size, overlap=overlap)
        assert [c.text for c in chunks] == chunk_text(text, size, overlap)


def test_recursive_heading_path_is_path_at_chunk_start():
    chunks = run([(None, MARKDOWN)], strategy="recursive", size=200, overlap=0)
    assert chunks[0].heading_path == ("İzin Politikası",)
    # The path is the one in effect at the START of the chunk: a heading after the body goes into the next chunk's path.
    assert [c.heading_path for c in chunks] == [
        ("İzin Politikası",),
        ("İzin Politikası", "İzin Süreleri"),
        ("İzin Politikası", "Hastalık İzni"),
    ]
    assert chunks[2].text.startswith("## Hastalık İzni")


# ---------------------------------------------------------------------------- markdown


def test_find_headings_skips_code_fences_and_reads_levels():
    headings = find_headings(MARKDOWN)
    assert [(h.level, h.title) for h in headings] == [
        (1, "İzin Politikası"),
        (2, "İzin Süreleri"),
        (3, "Kıdem Hesabı"),
        (2, "Hastalık İzni"),
    ]
    assert all(MARKDOWN[h.offset :].startswith("#") for h in headings)


def test_markdown_splits_on_headings_with_hierarchy():
    chunks = run([(None, MARKDOWN)], strategy="markdown", size=1200, overlap=0)
    assert [c.heading_path for c in chunks] == [
        ("İzin Politikası",),
        ("İzin Politikası", "İzin Süreleri"),
        ("İzin Politikası", "İzin Süreleri", "Kıdem Hesabı"),
        ("İzin Politikası", "Hastalık İzni"),
    ]
    assert chunks[1].text.startswith("## İzin Süreleri")
    assert "Kıdem Hesabı" not in chunks[1].text
    # A "#" line in a code block does not open a new section.
    assert "bu bir başlık değil" in chunks[-1].text


def test_markdown_merges_heading_without_body_into_next_section():
    text = normalize("# Kitap\n\n## Bölüm 1\n\nGövde metni burada.\n\n## Bölüm 2\n\nİkinci gövde.")
    chunks = run([(None, text)], strategy="markdown", size=500, overlap=0)
    assert [c.text.split("\n")[0] for c in chunks] == ["# Kitap", "## Bölüm 2"]
    # The chunk starts with two consecutive headings: both are in the path.
    assert chunks[0].heading_path == ("Kitap", "Bölüm 1")
    assert chunks[1].heading_path == ("Kitap", "Bölüm 2")
    assert "Gövde metni" in chunks[0].text


def test_markdown_splits_oversized_section_and_keeps_its_heading_path():
    text = normalize("# Rapor\n\n## Uzun Bölüm\n\n" + "Bu bölüm tek başına sınırı aşan uzun bir metindir. " * 30)
    chunks = run([(None, text)], strategy="markdown", size=300, overlap=50)
    assert len(chunks) > 4
    assert max(len(c.text) for c in chunks) <= 350
    assert all(c.heading_path == ("Rapor", "Uzun Bölüm") for c in chunks)


def test_markdown_without_headings_falls_back_to_recursive():
    text = normalize("Başlıksız düz metin. " * 60)
    markdown = run([(None, text)], strategy="markdown", size=300, overlap=50)
    recursive = run([(None, text)], strategy="recursive", size=300, overlap=50)
    assert [c.text for c in markdown] == [c.text for c in recursive]
    assert all(c.heading_path == () for c in markdown)


def test_heading_path_carries_across_pages():
    pages = [(1, "# Kılavuz\n\n## Kurulum\n\nİlk sayfa."), (2, "Devam eden metin, başlık yok."), (3, "## Bakım\n\nSon")]
    chunks = run(pages, strategy="markdown", size=500, overlap=0)
    assert [(c.page, c.heading_path) for c in chunks] == [
        (1, ("Kılavuz", "Kurulum")),
        (2, ("Kılavuz", "Kurulum")),
        (3, ("Kılavuz", "Bakım")),
    ]


# ---------------------------------------------------------------------------- sentence


def test_sentences_split_on_terminators():
    assert sentences("Bugün hava güzel. Yarın yağmur var! Gelecek misin? Evet.") == [
        "Bugün hava güzel.",
        "Yarın yağmur var!",
        "Gelecek misin?",
        "Evet.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Toplantıya Dr. Ayşe Yılmaz ve Prof. Dr. Mehmet Öz katıldı.",
        "Ayrıntı için bkz. Ek 3 ve örn. Tablo 2 incelenmelidir.",
        "Çınar Yazılım A.Ş. çalışanları ve T.C. vatandaşları başvurabilir.",
        "Şirket merkezi Atatürk Cad. No. 12 adresindedir.",
        "Sözleşmenin 3. maddesi ve 12. Bölüm hükümleri uygulanır.",
        "Rapor 2. Dünya Savaşı dönemini kapsar.",
        "Yazar A. Tanpınar bu konuyu işlemiştir.",
        "Fiyat 1.250,50 TL olup sürüm 3.2.1 ile gelir.",
        "Sn. Yönetim Kurulu üyelerine Av. Kaya tarafından bildirildi.",
        "Kalem, defter vb. malzemeler depoda bulunur.",
        "Tutar yaklaşık 3.5 milyon TL (bkz. s. 14) olarak hesaplandı.",
    ],
)
def test_turkish_abbreviations_and_ordinals_do_not_split(text):
    assert sentences(text) == [text]


def test_soft_abbreviation_splits_only_before_uppercase():
    assert sentences("Kalem, defter vb. alınır. Sonra dağıtılır.") == ["Kalem, defter vb. alınır.", "Sonra dağıtılır."]
    assert sentences("Kalem, defter vb. Bunlar depodadır.") == ["Kalem, defter vb.", "Bunlar depodadır."]


def test_sentence_after_abbreviation_still_splits_at_real_end():
    text = "Başvuru Dr. Demir tarafından yapıldı. Sonuç 5 gün içinde açıklanır."
    assert sentences(text) == ["Başvuru Dr. Demir tarafından yapıldı.", "Sonuç 5 gün içinde açıklanır."]


def test_single_newline_is_not_a_boundary_but_blocks_are():
    text = "Bu cümle satır sonunda\nbölünmüş ama tek cümledir.\n\n## Başlık\nGövde cümlesi.\n- madde bir\n- madde iki"
    assert sentences(text) == [
        "Bu cümle satır sonunda\nbölünmüş ama tek cümledir.",
        "## Başlık",
        "Gövde cümlesi.",
        "- madde bir",
        "- madde iki",
    ]


def test_sentence_strategy_packs_whole_sentences_with_overlap():
    text = normalize(" ".join(f"Bu {n} numaralı cümledir ve yeterince uzundur." for n in "ABCDEFGHIJKLMNOPRS"))
    chunks = run([(None, text)], strategy="sentence", size=200, overlap=60)
    assert len(chunks) > 3
    for chunk in chunks:
        assert chunk.text.startswith("Bu ") and chunk.text.endswith(".")
        assert len(chunk.text) <= 200
    for previous, current in zip(chunks, chunks[1:], strict=False):
        # The new chunk repeats the last sentence of the previous one (the overlap is a whole sentence).
        assert previous.start < current.start < previous.end
        assert text[current.start : previous.end].startswith("Bu ")


def test_sentence_strategy_without_overlap_covers_text_once():
    text = normalize(" ".join(f"Cümle {n} burada biter." for n in range(40)))
    chunks = run([(None, text)], strategy="sentence", size=150, overlap=0)
    assert " ".join(c.text for c in chunks) == text


def test_sentence_longer_than_size_is_split_at_words():
    text = normalize("kelime " * 200)
    chunks = run([(None, text)], strategy="sentence", size=120, overlap=0)
    assert len(chunks) > 5
    assert max(len(c.text) for c in chunks) <= 120


# ---------------------------------------------------------------------------- semantic


def test_semantic_breaks_use_threshold_or_percentile():
    assert semantic_breaks([0.9, 0.2, 0.8, 0.85], 0.5) == frozenset({2})
    # If no threshold is given, the lowest similarities are chosen.
    assert 2 in semantic_breaks([0.9, 0.2, 0.8, 0.85], None)
    assert semantic_breaks([], None) == frozenset()


def test_semantic_splits_where_topic_changes():
    izin = "İzin talebi portal üzerinden yapılır. Yıllık izin on dört gündür. İzin devri mart sonuna kadardır. "
    sunucu = "Sunucu her gece yeniden başlatılır. Sunucu günlükleri otuz gün saklanır. Sunucu odası kilitlidir. "
    text = normalize(izin * 2 + sunucu * 2)
    chunks = run([(None, text)], strategy="semantic", size=600, overlap=0, semantic_threshold=0.6, embed=fake_embed)
    assert len(chunks) == 2
    assert "Sunucu" not in chunks[0].text and "İzin" not in chunks[1].text
    assert chunks[1].text.startswith("Sunucu her gece")


def test_semantic_respects_max_size_even_without_topic_change():
    text = normalize("İzin talebi portal üzerinden yapılır ve yönetici onaylar. " * 40)
    chunks = run([(None, text)], strategy="semantic", size=300, overlap=0, embed=fake_embed)
    assert len(chunks) > 5
    assert max(len(c.text) for c in chunks) <= 300


def test_semantic_embeds_one_group_per_sentence_in_a_single_pass():
    calls: list[int] = []

    async def counting(texts):
        calls.append(len(texts))
        return await fake_embed(texts)

    text = normalize("İzin bir. İzin iki. Sunucu üç. Sunucu dört. Yedek beş.")
    run([(None, text)], strategy="semantic", size=500, overlap=0, embed=counting)
    # 5 sentences: the group starting at each sentence + the first sentence itself.
    assert calls == [6]


def test_cosine():
    assert chunking.cosine([1, 0], [1, 0]) == pytest.approx(1)
    assert chunking.cosine([1, 0], [0, 1]) == pytest.approx(0)
    assert chunking.cosine([0, 0], [1, 1]) == 0


# ---------------------------------------------------------------------------- contextual chunk


def test_contextual_embedding_text_prefixes_name_and_heading_path():
    chunk = Chunk("Gövde metni.", 0, 12, None, ("Kılavuz", "Kurulum"))
    assert embedding_text(chunk, "kilavuz.md", contextual=False) == "Gövde metni."
    assert embedding_text(chunk, "kilavuz.md", contextual=True) == (
        "Belge: kilavuz.md\nBaşlık: Kılavuz > Kurulum\n\nGövde metni."
    )
    # The stored text is unchanged.
    assert chunk.text == "Gövde metni."
    assert embedding_text(Chunk("x", 0, 1), "a.txt", contextual=True) == "Belge: a.txt\n\nx"
