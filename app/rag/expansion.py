"""Sorgu genişletme aşaması: aramadan önce LLM ile ek sorgular üretir.

- `multi_query`: soru birkaç farklı biçimde yeniden yazılır (biri öteki dilde: belgeler Türkçe ve
  İngilizce karışık). Her biçim ayrı aranır, listeler RRF ile birleştirilir. Kullanıcının kelimeleri
  belgedekilerle örtüşmediğinde işe yarar.
- `hyde` (Hypothetical Document Embeddings): LLM soruya varsayımsal bir cevap yazar; vektör araması
  bu cevabın embedding'iyle yapılır. Soru ile cevap parçası farklı biçimde yazıldığı için, "cevaba
  benzeyen metin" çoğu zaman gerçek cevaba sorudan daha yakındır. Uydurma ayrıntılar anahtar kelime
  aramasını bozacağı için anahtar kelime tarafı özgün soruyla çalışır.

Üretilen sorgular ize `extra["expansion"]`, süre `expand_ms` olarak yazılır. LLM hata verirse arama
özgün soruyla devam eder.
"""

import logging
import re
from typing import TYPE_CHECKING, Literal, get_args

from ..llm import ollama
from .retrieval import SearchQuery, uses_embedding

if TYPE_CHECKING:
    from .pipeline import RagContext

log = logging.getLogger(__name__)

ExpansionMode = Literal["none", "multi_query", "hyde"]
MODES: tuple[str, ...] = get_args(ExpansionMode)

# multi_query'de üretilen ek sorgu sayısı (RagOptions.expansion_queries varsayılanı).
QUERIES = 3
# multi_query'de LLM'in ürettiği her sorgunun, özgün soruya göre ağırlığı.
VARIANT_WEIGHT = 1.0
# HyDE'de özgün sorunun embedding'i de aransın mı? Açıkken iki vektör listesi birleştirilir;
# varsayımsal cevap konudan saparsa özgün soru sonucu korur (ölçüm: docs/retrieval-experiments.md).
HYDE_KEEP_ORIGINAL = True
MAX_QUERY_CHARS = 400
MAX_HYDE_CHARS = 1200

MULTI_QUERY_PROMPT = """Bir belge arama sistemi için arama sorguları üretiyorsun. \
Belgeler Türkçe ve İngilizce karışıktır.
Aşağıdaki soruyu, aynı bilgiyi arayan {n} farklı biçimde yeniden yaz:
- Farklı kelimeler ve eş anlamlılar kullan; belgede geçmesi muhtemel resmi terimleri tercih et.
- Sorgulardan biri sorunun öteki dildeki çevirisi olsun (soru Türkçe ise İngilizce, İngilizce ise Türkçe).
- Ürün kodlarını, sayıları ve özel adları aynen koru.
- Soruyu cevaplama. Yalnızca sorguları yaz: her satıra bir tane, numara ve açıklama olmadan.

Soru: {question}"""

HYDE_PROMPT = """Aşağıdaki soruya, bir şirketin iç belgesinden (politika, kılavuz, teknik özellik ya da SSS) \
alınmış gibi görünen kısa bir paragraf yaz.
- 2-4 cümle, sorunun dilinde, bilgi veren düz bir anlatım.
- Gerçek cevabı bilmiyorsan makul görünen somut değerler kullan; "bilmiyorum" deme, soru sorma.
- Sorudaki ürün kodlarını ve özel adları aynen kullan.
- Yalnızca paragrafı yaz; başlık, giriş cümlesi ya da açıklama ekleme.

Soru: {question}"""

_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]+|\(?\d+[.)]|[Ss]orgu\s*\d*\s*:|[Qq]uery\s*\d*\s*:)\s*")
_QUOTES = "\"'“”‘’«»`"


def _key(text: str) -> str:
    """Yinelenenleri bulmak için karşılaştırma anahtarı (Türkçe İ/i farkı ve sondaki noktalama yok sayılır)."""
    return text.replace("İ", "i").casefold().replace("\u0307", "").strip(" .?!")


def parse_queries(text: str, original: str, limit: int) -> list[str]:
    """LLM çıktısından sorguları ayıklar: madde işaretleri ve tırnaklar atılır, yinelenenler ve özgün soru elenir."""
    seen = {_key(original)}
    out: list[str] = []
    for line in text.splitlines():
        # "* Sorgu 4: ..." gibi iç içe önekler için tekrar tekrar uygula.
        while (stripped := _LIST_PREFIX.sub("", line)) != line:
            line = stripped
        line = line.strip().strip(_QUOTES).strip()
        if len(line) < 3 or len(line) > MAX_QUERY_CHARS:
            continue
        # "İşte sorgular:" gibi giriş satırlarını atla.
        if line.endswith(":"):
            continue
        key = _key(line)
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
        if len(out) >= limit:
            break
    return out


def clean_hypothetical(text: str) -> str:
    """HyDE çıktısını tek paragrafa indirir ve uzunluğunu sınırlar."""
    return " ".join(text.split()).strip(_QUOTES)[:MAX_HYDE_CHARS].strip()


async def expand_query(ctx: "RagContext") -> None:
    """Aşama: `options.query_expansion` kapalı değilse `ctx.queries` listesini genişletir."""
    mode = ctx.options.query_expansion
    ctx.queries = [SearchQuery(ctx.query)]
    if mode == "none":
        return
    report: dict = {"mode": mode, "queries": []}
    ctx.trace.extra["expansion"] = report
    if mode == "hyde" and not uses_embedding(ctx.options.mode):
        report["skipped"] = "hyde yalnızca vektör araması içindir; mod keyword"
        return
    with ctx.trace.span("expand"):
        try:
            if mode == "multi_query":
                prompt = MULTI_QUERY_PROMPT.format(n=ctx.options.expansion_queries, question=ctx.query)
                raw = await ollama.chat([{"role": "user", "content": prompt}], model=ctx.options.model)
                variants = parse_queries(raw, ctx.query, ctx.options.expansion_queries)
                ctx.queries += [SearchQuery(text, kind="variant", weight=VARIANT_WEIGHT) for text in variants]
            else:
                prompt = HYDE_PROMPT.format(question=ctx.query)
                raw = await ollama.chat([{"role": "user", "content": prompt}], model=ctx.options.model)
                hypothetical = clean_hypothetical(raw)
                if hypothetical:
                    ctx.queries[0].vector = HYDE_KEEP_ORIGINAL
                    ctx.queries.append(SearchQuery(hypothetical, kind="hyde", keyword=False))
        except ollama.OllamaError as exc:
            # Genişletme isteğe bağlıdır: özgün soruyla devam et.
            log.warning("Sorgu genişletilemedi, özgün soru kullanılıyor: %s", exc)
            report["error"] = str(exc)
    report["queries"] = [{"kind": q.kind, "text": q.text} for q in ctx.queries if q.kind != "original"]
