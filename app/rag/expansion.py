"""Query expansion stage: produces extra queries with the LLM before the search.

- `multi_query`: the question is rewritten in several different ways (one in the other language: the
  documents are a mix of Turkish and English). Each variant is searched separately and the lists are
  merged with RRF. Useful when the user's words do not overlap with the ones in the document.
- `hyde` (Hypothetical Document Embeddings): the LLM writes a hypothetical answer to the question; the
  vector search runs with the embedding of that answer. Because a question and an answer chunk are
  written differently, "text that looks like the answer" is often closer to the real answer than the
  question is. Made-up details would hurt the keyword search, so the keyword side uses the original question.

The generated queries are written to the trace as `extra["expansion"]`, the duration as `expand_ms`. If
the LLM fails, the search continues with the original question.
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

# Number of extra queries produced in multi_query (default of RagOptions.expansion_queries).
QUERIES = 3
# In multi_query, the weight of each LLM-generated query relative to the original question.
VARIANT_WEIGHT = 1.0
# In HyDE, should the embedding of the original question be searched too? When on, the two vector lists are
# merged; if the hypothetical answer drifts off topic, the original question protects the result
# (measurement: docs/retrieval-experiments.md).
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
    """Comparison key for finding duplicates (the Turkish İ/i difference and trailing punctuation are ignored)."""
    return text.replace("İ", "i").casefold().replace("\u0307", "").strip(" .?!")


def parse_queries(text: str, original: str, limit: int) -> list[str]:
    """Extracts the queries from the LLM output: drops bullets and quotes, removes duplicates and the original."""
    seen = {_key(original)}
    out: list[str] = []
    for line in text.splitlines():
        # Apply repeatedly for nested prefixes such as "* Sorgu 4: ...".
        while (stripped := _LIST_PREFIX.sub("", line)) != line:
            line = stripped
        line = line.strip().strip(_QUOTES).strip()
        if len(line) < 3 or len(line) > MAX_QUERY_CHARS:
            continue
        # Skip intro lines such as "İşte sorgular:".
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
    """Collapses the HyDE output into a single paragraph and limits its length."""
    return " ".join(text.split()).strip(_QUOTES)[:MAX_HYDE_CHARS].strip()


async def expand_query(ctx: "RagContext") -> None:
    """Stage: expands the `ctx.queries` list unless `options.query_expansion` is off."""
    mode = ctx.options.query_expansion
    ctx.queries = [SearchQuery(ctx.query)]
    if mode == "none":
        return
    report: dict = {"mode": mode, "queries": []}
    ctx.trace.extra["expansion"] = report
    if mode == "hyde" and not uses_embedding(ctx.options.mode):
        report["skipped"] = "hyde is for vector search only; the mode is keyword"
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
            # Expansion is optional: continue with the original question.
            log.warning("Query expansion failed, using the original question: %s", exc)
            report["error"] = str(exc)
    report["queries"] = [{"kind": q.kind, "text": q.text} for q in ctx.queries if q.kind != "original"]
