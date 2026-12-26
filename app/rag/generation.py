"""Cevap üretimi: istem şablonu, bağlam bütçesi, "bulunamadı" kısa yolu, akış, kaynak doğrulama,
sayısal sadakat denetimi ve takip soruları.

Arama aşamaları `app.rag.pipeline.run_retrieval` içindedir ve burada değiştirilmez; bu modül arama
bittikten sonra olanları yönetir. Sohbet uç noktaları `GenerationRun` kullanır:

    run = GenerationRun(ctx, gen_options, summary=..., max_concurrent=2, timeout_s=180)
    async for event in run.events():   # sources, (queue), token..., (followups), (error)
        ...
    run.finalize()                     # kaynak doğrulama + uyarılar; ctx.trace.extra["generation"] yazılır

Dosyanın üst yarısı saf fonksiyonlardır (LLM ve veritabanı gerektirmez; bkz. tests/unit/test_chat_*.py).
"""

import asyncio
import logging
import math
import re
import time
from collections.abc import AsyncIterator
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import settings
from ..llm import ollama
from . import pipeline, prompts
from .pipeline import RagContext

log = logging.getLogger(__name__)

TemplateName = Literal["default", "concise", "detailed", "bullets", "quotes", "custom"]


class GenerationOptions(BaseModel):
    """Cevap üretimi seçenekleri. Varsayılanlar bugünkü davranışı korur; çalışma zamanı ayarlarından
    (`/api/settings`), sohbetin kalıcı seçeneklerinden ve istekteki `generation` alanından sırayla ezilir."""

    model_config = ConfigDict(extra="forbid")

    template: TemplateName = Field(
        default="default",
        description="Sistem istemi şablonu: default (kısa ve net), concise (en fazla iki cümle), detailed "
        "(ayrıntılı açıklama), bullets (madde madde), quotes (yalnızca alıntı), custom (kendi isteminiz).",
    )
    custom_system_prompt: str | None = Field(
        default=None,
        max_length=8000,
        description="template=custom iken kullanılan sistem istemi. Kaynak numarası ([1]) kuralını kendiniz "
        "yazmazsanız kaynak doğrulama boş döner.",
    )
    num_ctx: int | None = Field(
        default=None,
        ge=1024,
        le=131072,
        description="Modelin bağlam penceresi (token). Boşsa LLM_NUM_CTX. Büyütmek VRAM kullanımını artırır.",
    )
    max_tokens: int | None = Field(
        default=None, ge=16, le=8192, description="Cevabın en fazla token sayısı. Boşsa sınır yok."
    )
    top_p: float | None = Field(
        default=None, gt=0, le=1, description="Çekirdek örnekleme (top_p). Boşsa modelin varsayılanı."
    )
    seed: int | None = Field(default=None, ge=0, description="Sabit tohum; aynı istekte aynı cevabı almak için.")
    history_messages: int = Field(
        default=6, ge=0, le=40, description="Modele ve sorgu yeniden yazmaya verilen önceki mesaj sayısı."
    )
    summarize_history: bool = Field(
        default=True,
        description="Pencerenin dışında kalan eski mesajlar LLM ile özetlenir ve sistem istemine eklenir.",
    )
    language_reminder: bool = Field(
        default=True, description="Soruya 'sorunun dilinde cevap ver' hatırlatması eklenir."
    )
    fidelity_reminder: bool = Field(
        default=True, description="Soruya 'sayıları ve kodları bağlamdaki gibi aynen aktar' hatırlatması eklenir."
    )
    no_answer_mode: Literal["llm", "skip"] = Field(
        default="llm",
        description="llm: parça bulunmasa da model cevaplar (bugünkü davranış). skip: parça yoksa ya da en iyi "
        "vektör benzerliği min_vector_score altındaysa LLM çağrılmadan 'bulunamadı' cevabı verilir.",
    )
    min_vector_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="no_answer_mode=skip için eşik: en iyi parçanın kosinüs benzerliği (vector_score) bunun "
        "altındaysa 'bulunamadı'. keyword modunda vektör puanı olmadığından yalnızca 'hiç parça yok' kuralı işler.",
    )
    no_answer_text: str | None = Field(
        default=None, max_length=500, description="'Bulunamadı' cevabının metni. Boşsa sorunun diline göre hazır metin."
    )
    verify_citations: bool = Field(
        default=True, description="Cevaptaki [n] işaretleri ayıklanır; kullanılan ve geçersiz numaralar döner."
    )
    numeric_check: bool = Field(
        default=True,
        description="Cevaptaki sayılar ve kodlar getirilen parçalarda aranır; geçmeyenler uyarı olur (cevap değişmez).",
    )
    followups: bool = Field(
        default=False, description="Cevaptan sonra önerilen takip soruları üretilir (ek LLM çağrısı)."
    )
    followup_count: int = Field(default=3, ge=1, le=5, description="Önerilen takip sorusu sayısı.")


# ---------------------------------------------------------------- kaynak işaretleri

_CITATION = re.compile(r"\[\s*(\d{1,3}(?:\s*[,;\-–]\s*\d{1,3})*)\s*\]")
_RANGE = re.compile(r"(\d{1,3})\s*[\-–]\s*(\d{1,3})")


def _citation_numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        match = _RANGE.fullmatch(part.strip())
        if match:
            low, high = int(match.group(1)), int(match.group(2))
            # "[1-3]" bir aralıktır; ters ya da aşırı geniş aralık iki ayrı numara sayılır.
            numbers += list(range(low, high + 1)) if low <= high <= low + 20 else [low, high]
        elif part.strip().isdigit():
            numbers.append(int(part))
    return numbers


def extract_citations(answer: str, source_count: int) -> dict[str, list[int]]:
    """Cevaptaki `[1]`, `[1, 2]`, `[1-3]` işaretlerini ayıklar.

    `used`: 1..source_count aralığındaki numaralar; `invalid`: var olmayan kaynak numaraları (ikisi de sıralı, tekil).
    """
    found: set[int] = set()
    for match in _CITATION.finditer(answer):
        found.update(_citation_numbers(match.group(1)))
    return {
        "used": sorted(n for n in found if 1 <= n <= source_count),
        "invalid": sorted(n for n in found if not 1 <= n <= source_count),
    }


def strip_citations(answer: str) -> str:
    return _CITATION.sub(" ", answer)


# ---------------------------------------------------------------- sayısal sadakat

_ALNUM = "0-9A-Za-zÇĞİÖŞÜçğıöşü"
_TOKEN = re.compile(rf"[{_ALNUM}]+(?:[-–./,:_][{_ALNUM}]+)*")
_LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+")
_PLAIN_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_NUMBER_WORDS = {
    "sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8,
    "dokuz": 9, "on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70,
    "seksen": 80, "doksan": 90, "yüz": 100, "bin": 1000,
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "ninety": 90, "hundred": 100, "thousand": 1000,
}  # fmt: skip


def _fold(text: str) -> str:
    # Türkçe büyük İ/I küçültülürken birleşik nokta üretmesin; iki taraf da aynı işlemden geçer.
    return text.replace("İ", "i").replace("I", "ı").lower()


def _number_variants(raw: str) -> set[str]:
    """Bir sayının eşdeğer yazımları: "1.200" = "1,200" = "1200", "14,0" = "14", "0,30" = "0,3"."""
    variants = {raw, raw.replace(",", "."), raw.replace(".", ","), re.sub(r"[.,]", "", raw)}
    match = re.fullmatch(r"(\d+)[.,](\d+)", raw)
    if match:
        whole, frac = match.group(1), match.group(2).rstrip("0")
        variants |= {f"{whole}.{frac}", f"{whole},{frac}"} if frac else {whole}
    return variants


def _context_index(texts: list[str]) -> tuple[str, set[str]]:
    """(küçük harfe indirilmiş birleşik metin, metinde geçen sayıların tüm yazım biçimleri)."""
    folded = _fold("\n".join(texts))
    numbers: set[str] = set()
    for raw in _PLAIN_NUMBER.findall(folded):
        numbers |= _number_variants(raw)
    for word in re.findall(r"[a-zçğıöşü]+", folded):
        if word in _NUMBER_WORDS:
            numbers.add(str(_NUMBER_WORDS[word]))
    return folded, numbers


def check_numbers(answer: str, context_texts: list[str]) -> list[dict[str, str]]:
    """Cevaptaki sayı ve kodlardan bağlamda geçmeyenleri döndürür: `[{"kind": "number"|"code", "value": ...}]`.

    - Kaynak işaretleri (`[1]`) ve satır başındaki liste numaraları (`1.`) sayılmaz.
    - Kod: hem harf hem rakam içeren sözcük (`XR-2040`, `ERR-7Q42`, `IP30`); büyük/küçük harf ayrımı yapılmaz.
    - Sayı: ondalık ve binlik ayırıcı farkları yok sayılır (`1.200` = `1200`, `0,3` = `0.3`); bağlamda yazıyla
      geçen küçük sayılar (`on dört` değil ama `on`, `iki`) da rakam olarak kabul edilir.
    `context_texts` içine parça metinleriyle birlikte soru da verilmelidir (sorudaki sayıyı yinelemek hata değildir).
    Denetim yalnızca "bu değer bağlamda hiç geçiyor mu" sorusuna bakar; doğru sayının yanlış şeye
    atfedilmesini (14 ay yerine 4 ay) yakalayamaz.
    """
    folded, numbers = _context_index(context_texts)

    def in_context(text: str) -> bool:
        # Sözcük sınırıyla ara: "XR-204", "XR-2040" içinde geçiyor sayılmasın.
        return re.search(rf"(?<![{_ALNUM}]){re.escape(_fold(text))}(?![{_ALNUM}])", folded) is not None

    def supported(token: str) -> bool:
        if _PLAIN_NUMBER.fullmatch(token):
            return bool(_number_variants(token) & numbers)
        if in_context(token):
            return True
        # Bileşik değer ("10:30", "2026-014", "5-dakika"): rakam içeren her parçası bağlamda olmalı.
        for piece in re.split(r"[-–./,:_]", token):
            if not any(ch.isdigit() for ch in piece):
                continue
            if piece.isdigit():
                ok = bool(_number_variants(piece) & numbers)
            else:
                # "30dk", "5V" gibi bitişik birimler: sayısal kısım bağlamda varsa kabul et.
                unit = re.fullmatch(r"(\d+)[^\d]{1,4}", piece)
                ok = in_context(piece) or bool(unit and _number_variants(unit.group(1)) & numbers)
            if not ok:
                return False
        return True

    cleaned = _LIST_MARKER.sub(" ", strip_citations(answer))
    missing: list[dict[str, str]] = []
    seen: set[str] = set()
    for token in _TOKEN.findall(cleaned):
        if not any(ch.isdigit() for ch in token) or token in seen:
            continue
        seen.add(token)
        if not supported(token):
            kind = "code" if any(ch.isalpha() for ch in token) else "number"
            missing.append({"kind": kind, "value": token})
    return missing


_NO_ANSWER = re.compile(
    r"bulunmuyor|bulunmamaktad|yer almıyor|yer almamaktad|bilgi yok|bilgi bulunamad|belirtilmemiş|"
    r"not (?:available|found|mentioned|provided|specified)|does(?: not|n't) (?:contain|mention|include|provide)|"
    r"no information",
    re.IGNORECASE,
)


def looks_like_no_answer(answer: str, used_citations: list[int]) -> bool:
    """Model "bu bilgi belgelerde yok" mu dedi? Kaynak göstermeyen ve kalıp ifadelerden birini içeren kısa cevap."""
    return not used_citations and len(answer) < 400 and bool(_NO_ANSWER.search(answer))


# ---------------------------------------------------------------- bağlam bütçesi

# Türkçe metinde bir token kabaca 3 karakterdir (gemma tokenizer'ı ile ölçülen aralık 2,8–3,6);
# bütçeyi aşmamak için alt uç kullanılır.
CHARS_PER_TOKEN = 3.0
# max_tokens verilmediğinde cevap için ayrılan pay.
DEFAULT_OUTPUT_RESERVE = 1024
# Mesaj çerçeveleri, başlıklar ve hatırlatmalar için pay.
PROMPT_OVERHEAD = 160
# Geçmiş mesajlar pencerenin en fazla bu kadarını kaplayabilir.
HISTORY_SHARE = 0.3
MIN_TRUNCATED_CHARS = 200


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def fit_history(history: list[dict], max_tokens: int) -> tuple[list[dict], int]:
    """Geçmişi bütçeye sığdırır: en eskiden başlayarak atar. (kalan geçmiş, atılan mesaj sayısı) döndürür."""
    kept = list(history)
    while kept and sum(estimate_tokens(m["content"]) for m in kept) > max_tokens:
        kept.pop(0)
    return kept, len(history) - len(kept)


def fit_context(hits: list[dict], available_tokens: int) -> tuple[list[dict], dict[str, Any]]:
    """Parçaları sırayla (en iyi önce) bütçeye sığdırır.

    Sığmayan ilk parçadan itibaren hepsi atılır (numaralar kaymasın diye aradan parça seçilmez). Hiç parça
    sığmıyorsa ilk parça kırpılarak verilir. Dönen bilgi ize yazılır:
    `{available_tokens, context_tokens, hits_total, hits_used, dropped: [n], truncated: [n]}`.
    """
    kept: list[dict] = []
    used = 0
    truncated: list[int] = []
    for n, hit in enumerate(hits, start=1):
        cost = estimate_tokens(hit["content"]) + 12  # başlık satırı: "[n] (dosya, sayfa X)"
        if used + cost <= available_tokens:
            kept.append(hit)
            used += cost
            continue
        room_chars = int((available_tokens - used - 12) * CHARS_PER_TOKEN)
        if not kept and room_chars >= MIN_TRUNCATED_CHARS:
            kept.append({**hit, "content": hit["content"][: room_chars - 3].rstrip() + " …"})
            used += estimate_tokens(kept[-1]["content"]) + 12
            truncated.append(n)
        break
    info = {
        "available_tokens": max(available_tokens, 0),
        "context_tokens": used,
        "hits_total": len(hits),
        "hits_used": len(kept),
        "dropped": list(range(len(kept) + 1, len(hits) + 1)),
        "truncated": truncated,
    }
    return kept, info


def should_skip_llm(hits: list[dict], gen: GenerationOptions) -> str | None:
    """`skip` modunda LLM'in atlanma nedeni (`no_hits` | `below_threshold`) ya da None."""
    if gen.no_answer_mode != "skip":
        return None
    if not hits:
        return "no_hits"
    if gen.min_vector_score is not None:
        scores = [hit["vector_score"] for hit in hits if hit.get("vector_score") is not None]
        if scores and max(scores) < gen.min_vector_score:
            return "below_threshold"
    return None


def mark_used_sources(sources: list[dict], used: list[int]) -> list[dict]:
    """Kayıtlı mesajdaki kaynak listesi: her kaynağa cevapta gerçekten atıf yapılıp yapılmadığı eklenir."""
    used_set = set(used)
    return [{**source, "used": source["n"] in used_set} for source in sources]


def build_warnings(citations: dict[str, list[int]], unsupported: list[dict[str, str]]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = [
        {
            "type": "invalid_citation",
            "value": n,
            "message": f"Cevap [{n}] numaralı kaynağa atıf yapıyor ama böyle bir kaynak yok.",
        }
        for n in citations["invalid"]
    ]
    for item in unsupported:
        kind = "unsupported_code" if item["kind"] == "code" else "unsupported_number"
        label = "kodu" if item["kind"] == "code" else "sayısı"
        warnings.append(
            {
                "type": kind,
                "value": item["value"],
                "message": f"Cevaptaki \"{item['value']}\" {label} getirilen parçalarda geçmiyor.",
            }
        )
    return warnings


# ---------------------------------------------------------------- çalıştırma


class GenerationRun:
    """Bir sorunun arama + üretim çalıştırması. `events()` bittiğinde (ya da iptal edildiğinde)
    `finalize()` çağrılır; sonuç alanları (`citations`, `warnings`, `no_answer`...) ondan sonra doludur."""

    def __init__(
        self,
        ctx: RagContext,
        gen: GenerationOptions | None = None,
        *,
        summary: str | None = None,
        max_concurrent: int = 2,
        timeout_s: float = 180,
    ) -> None:
        self.ctx = ctx
        self.gen = gen or GenerationOptions()
        self.summary = summary
        self.max_concurrent = max_concurrent
        self.timeout_s = timeout_s
        self.sources: list[dict] = []
        self.citations: dict[str, list[int]] = {"used": [], "invalid": []}
        self.warnings: list[dict[str, Any]] = []
        self.followups: list[str] = []
        self.usage: dict[str, Any] = {}
        self.context_info: dict[str, Any] = {}
        self.no_answer = False
        self.llm_skipped: str | None = None
        # None | "client_disconnected" | "timeout" | "error"
        self.interrupted: str | None = None
        self.error_code: str | None = None

    # -- hazırlık

    def _apply_budget(self) -> None:
        ctx, gen = self.ctx, self.gen
        num_ctx = gen.num_ctx or settings.llm_num_ctx
        reserve = gen.max_tokens or DEFAULT_OUTPUT_RESERVE
        system = prompts.system_prompt(gen.template, gen.custom_system_prompt)
        history, dropped_history = fit_history(ctx.history, int(num_ctx * HISTORY_SHARE))
        fixed = (
            estimate_tokens(system)
            + estimate_tokens(self.summary or "")
            + sum(estimate_tokens(m["content"]) + 4 for m in history)
            + estimate_tokens(ctx.question)
            + PROMPT_OVERHEAD
        )
        hits, info = fit_context(ctx.hits, num_ctx - reserve - fixed)
        ctx.history, ctx.hits = history, hits
        self.context_info = {
            "num_ctx": num_ctx,
            "output_reserve": reserve,
            "fixed_tokens": fixed,
            **info,
            "history_messages": len(history),
            "history_dropped": dropped_history,
            "summary_used": bool(self.summary),
        }

    def _messages(self) -> list[dict]:
        gen = self.gen
        return prompts.build_messages(
            self.ctx.history,
            self.ctx.question,
            self.ctx.hits,
            system=prompts.system_prompt(gen.template, gen.custom_system_prompt),
            summary=self.summary,
            language_reminder=gen.language_reminder,
            fidelity_reminder=gen.fidelity_reminder,
            style_reminder=prompts.style_reminder(gen.template),
        )

    # -- üretim

    async def _generate(self) -> AsyncIterator[str]:
        ctx, gen = self.ctx, self.gen
        start = time.perf_counter()
        try:
            async for token in ollama.chat_stream(
                self._messages(),
                ctx.options.temperature,
                ctx.options.model,
                num_ctx=gen.num_ctx,
                num_predict=gen.max_tokens,
                extra_options={"top_p": gen.top_p, "seed": gen.seed},
                usage=self.usage,
            ):
                if not ctx.answer:
                    ctx.trace.mark("first_token", start)
                ctx.answer += token
                yield token
        finally:
            ctx.trace.mark("llm", start)

    async def _followups(self) -> list[str]:
        ctx, gen = self.ctx, self.gen
        with ctx.trace.span("followups"):
            try:
                raw = await ollama.chat(
                    prompts.build_followup_messages(ctx.question, ctx.answer, ctx.hits, gen.followup_count),
                    temperature=0.3,
                    model=ctx.options.model,
                    num_ctx=gen.num_ctx,
                    num_predict=200,
                    timeout=60,
                )
            except ollama.OllamaError:
                log.warning("Takip soruları üretilemedi", exc_info=True)
                return []
        return prompts.parse_followups(raw, gen.followup_count)

    async def events(self) -> AsyncIterator[dict]:
        """Akış olayları. Hata fırlatmaz (iptal dışında): hata `error{message, code}` olayıdır."""
        ctx, gen = self.ctx, self.gen
        try:
            await pipeline.run_retrieval(ctx)
            self._apply_budget()
            self.sources = pipeline.build_sources(ctx.hits)
            yield {"type": "sources", "sources": self.sources, "query": ctx.query}

            self.llm_skipped = should_skip_llm(ctx.hits, gen)
            if self.llm_skipped:
                ctx.answer = gen.no_answer_text or prompts.no_answer_text(ctx.question)
                yield {"type": "token", "text": ctx.answer}
                return

            ticket = ollama.limiter.enter(self.max_concurrent)
            try:
                if ticket.position:
                    yield {"type": "queue", "position": ticket.position, **ollama.limiter.snapshot()}
                    with ctx.trace.span("queue"):
                        await ticket.wait()
                async with asyncio.timeout(self.timeout_s):
                    async for token in self._generate():
                        yield {"type": "token", "text": token}
                if gen.followups and ctx.answer.strip():
                    self.followups = await self._followups()
                    if self.followups:
                        yield {"type": "followups", "questions": self.followups}
            finally:
                ticket.release()
        except TimeoutError:
            self.interrupted, self.error_code = "timeout", "timeout"
            message = (
                f"Cevap üretimi {self.timeout_s:g} saniyelik zaman aşımına uğradı; o ana kadarki metin kaydedildi."
            )
            ctx.trace.fail(message)
            yield {"type": "error", "message": message, "code": "timeout"}
        except Exception as exc:  # noqa: BLE001 - hata akışın içinde kullanıcıya iletilir
            log.exception("Cevap üretilemedi")
            self.error_code = ollama.error_code(exc)
            if ctx.answer:
                self.interrupted = "error"
            ctx.trace.fail(exc)
            yield {"type": "error", "message": str(exc), "code": self.error_code}
        finally:
            ctx.trace.finish()

    # -- sonuç

    def finalize(self) -> None:
        """Cevap (tam ya da yarım) üzerinde kaynak doğrulama ve sayısal denetimi çalıştırır, ize yazar."""
        ctx, gen = self.ctx, self.gen
        answer = ctx.answer
        if answer and not self.llm_skipped:
            if gen.verify_citations:
                self.citations = extract_citations(answer, len(self.sources))
            unsupported: list[dict[str, str]] = []
            if gen.numeric_check:
                texts = [hit["content"] for hit in ctx.hits] + [ctx.question, ctx.query]
                unsupported = check_numbers(answer, texts)
            self.warnings = build_warnings(self.citations, unsupported)
        self.no_answer = bool(self.llm_skipped) or (
            bool(answer) and looks_like_no_answer(answer, self.citations["used"])
        )
        ctx.trace.extra["generation"] = {
            "options": gen.model_dump(mode="json", exclude={"custom_system_prompt"}),
            "context": self.context_info,
            "used_sources": self.citations["used"],
            "invalid_citations": self.citations["invalid"],
            "warnings": self.warnings,
            "no_answer": self.no_answer,
            "llm_skipped": self.llm_skipped,
            "interrupted": self.interrupted,
            "error_code": self.error_code,
            "followups": self.followups,
            "usage": self.usage,
            "answer_chars": len(answer),
        }

    def message_meta(self) -> dict[str, Any]:
        """Kayıtlı asistan mesajının `meta` alanı."""
        return {
            "trace_id": str(self.ctx.trace.id),
            "model": self.ctx.options.model,
            "template": self.gen.template,
            "used_sources": self.citations["used"],
            "invalid_citations": self.citations["invalid"],
            "warnings": self.warnings,
            "no_answer": self.no_answer,
            "interrupted": self.interrupted,
            "followups": self.followups,
        }

    def done_fields(self) -> dict[str, Any]:
        """`done` olayına eklenen alanlar (`trace_id` ve `message_id` çağıran tarafından eklenir)."""
        return {
            "used_sources": self.citations["used"],
            "invalid_citations": self.citations["invalid"],
            "warnings": self.warnings,
            "no_answer": self.no_answer,
            "interrupted": self.interrupted,
            "usage": self.usage,
            "context": {
                key: self.context_info.get(key)
                for key in ("hits_total", "hits_used", "dropped", "truncated", "summary_used")
            },
        }

    def saved_sources(self) -> list[dict]:
        return mark_used_sources(self.sources, self.citations["used"])


# ---------------------------------------------------------------- yardımcı LLM çağrıları


async def generate_title(question: str, model: str | None, fallback: str) -> str:
    """İlk mesajdan kısa sohbet başlığı; LLM hata verirse `fallback`."""
    try:
        raw = await ollama.chat(
            prompts.build_title_messages(question), temperature=0.2, model=model, num_predict=40, timeout=60
        )
    except ollama.OllamaError:
        log.warning("Başlık üretilemedi", exc_info=True)
        return fallback
    return prompts.clean_title(raw, fallback)


async def summarize_messages(
    previous_summary: str | None, messages: list[dict], model: str | None
) -> str | None:
    """Eski mesajların özeti; LLM hata verirse None (özet güncellenmez)."""
    try:
        raw = await ollama.chat(
            prompts.build_summary_messages(previous_summary, messages),
            temperature=0.1,
            model=model,
            num_predict=400,
            timeout=120,
        )
    except ollama.OllamaError:
        log.warning("Sohbet özeti üretilemedi", exc_info=True)
        return None
    return raw.strip()[:4000] or None
