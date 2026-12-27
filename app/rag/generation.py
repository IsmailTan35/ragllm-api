"""Answer generation: prompt template, context budget, "not found" shortcut, streaming, citation
verification, numeric fidelity check and follow-up questions.

The search stages live in `app.rag.pipeline.run_retrieval` and are not changed here; this module handles
what happens after the search finishes. The chat endpoints use `GenerationRun`:

    run = GenerationRun(ctx, gen_options, summary=..., max_concurrent=2, timeout_s=180)
    async for event in run.events():   # sources, (queue), token..., (followups), (error)
        ...
    run.finalize()                     # citation verification + warnings; writes ctx.trace.extra["generation"]

The top half of the file is pure functions (no LLM or database needed; see tests/unit/test_chat_*.py).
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
    """Answer generation options. The defaults keep the current behaviour; they are overridden, in order, by the
    runtime settings (`/api/settings`), the conversation's saved options and the request's `generation` field."""

    model_config = ConfigDict(extra="forbid")

    template: TemplateName = Field(
        default="default",
        description="System prompt template: default (short and clear), concise (at most two sentences), detailed "
        "(detailed explanation), bullets (bullet points), quotes (quotes only), custom (your own prompt).",
    )
    custom_system_prompt: str | None = Field(
        default=None,
        max_length=8000,
        description="System prompt used when template=custom. If you do not write the source number ([1]) rule "
        "yourself, citation verification returns nothing.",
    )
    num_ctx: int | None = Field(
        default=None,
        ge=1024,
        le=131072,
        description="Context window of the model (tokens). LLM_NUM_CTX if empty. Raising it increases VRAM use.",
    )
    max_tokens: int | None = Field(
        default=None, ge=16, le=8192, description="Maximum number of tokens in the answer. No limit if empty."
    )
    top_p: float | None = Field(
        default=None, gt=0, le=1, description="Nucleus sampling (top_p). The model default if empty."
    )
    seed: int | None = Field(default=None, ge=0, description="Fixed seed; to get the same answer for the same request.")
    history_messages: int = Field(
        default=6, ge=0, le=40, description="Number of previous messages given to the model and to query rewriting."
    )
    summarize_history: bool = Field(
        default=True,
        description="Older messages outside the window are summarized by the LLM and added to the system prompt.",
    )
    language_reminder: bool = Field(
        default=True, description="Adds an 'answer in the language of the question' reminder to the question."
    )
    fidelity_reminder: bool = Field(
        default=True, description="Adds a 'copy numbers and codes exactly as in the context' reminder to the question."
    )
    no_answer_mode: Literal["llm", "skip"] = Field(
        default="llm",
        description="llm: the model answers even if no chunk is found (current behaviour). skip: if there is no chunk "
        "or the best vector similarity is below min_vector_score, the 'not found' answer is given without calling "
        "the LLM.",
    )
    min_vector_score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Threshold for no_answer_mode=skip: 'not found' if the cosine similarity of the best chunk "
        "(vector_score) is below it. Keyword mode has no vector score, so only the 'no chunk at all' rule applies.",
    )
    no_answer_text: str | None = Field(
        default=None,
        max_length=500,
        description="Text of the 'not found' answer. If empty, a stock text in the language of the question.",
    )
    verify_citations: bool = Field(
        default=True, description="The [n] markers in the answer are extracted; used and invalid numbers are returned."
    )
    numeric_check: bool = Field(
        default=True,
        description="Numbers and codes in the answer are looked up in the retrieved chunks; missing ones become "
        "warnings (the answer is not changed).",
    )
    followups: bool = Field(
        default=False, description="Suggested follow-up questions are generated after the answer (extra LLM call)."
    )
    followup_count: int = Field(default=3, ge=1, le=5, description="Number of suggested follow-up questions.")


# ---------------------------------------------------------------- citation markers

_CITATION = re.compile(r"\[\s*(\d{1,3}(?:\s*[,;\-–]\s*\d{1,3})*)\s*\]")
_RANGE = re.compile(r"(\d{1,3})\s*[\-–]\s*(\d{1,3})")


def _citation_numbers(group: str) -> list[int]:
    numbers: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        match = _RANGE.fullmatch(part.strip())
        if match:
            low, high = int(match.group(1)), int(match.group(2))
            # "[1-3]" is a range; a reversed or overly wide range counts as two separate numbers.
            numbers += list(range(low, high + 1)) if low <= high <= low + 20 else [low, high]
        elif part.strip().isdigit():
            numbers.append(int(part))
    return numbers


def extract_citations(answer: str, source_count: int) -> dict[str, list[int]]:
    """Extracts the `[1]`, `[1, 2]`, `[1-3]` markers from the answer.

    `used`: numbers in the range 1..source_count; `invalid`: source numbers that do not exist (both sorted, unique).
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


# ---------------------------------------------------------------- numeric fidelity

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
    # Keep lowercasing the Turkish capital İ/I from producing a combining dot; both sides get the same treatment.
    return text.replace("İ", "i").replace("I", "ı").lower()


def _number_variants(raw: str) -> set[str]:
    """Equivalent spellings of a number: "1.200" = "1,200" = "1200", "14,0" = "14", "0,30" = "0,3"."""
    variants = {raw, raw.replace(",", "."), raw.replace(".", ","), re.sub(r"[.,]", "", raw)}
    match = re.fullmatch(r"(\d+)[.,](\d+)", raw)
    if match:
        whole, frac = match.group(1), match.group(2).rstrip("0")
        variants |= {f"{whole}.{frac}", f"{whole},{frac}"} if frac else {whole}
    return variants


def _context_index(texts: list[str]) -> tuple[str, set[str]]:
    """(lowercased joined text, all spellings of the numbers that occur in the text)."""
    folded = _fold("\n".join(texts))
    numbers: set[str] = set()
    for raw in _PLAIN_NUMBER.findall(folded):
        numbers |= _number_variants(raw)
    for word in re.findall(r"[a-zçğıöşü]+", folded):
        if word in _NUMBER_WORDS:
            numbers.add(str(_NUMBER_WORDS[word]))
    return folded, numbers


def check_numbers(answer: str, context_texts: list[str]) -> list[dict[str, str]]:
    """Returns the numbers and codes in the answer that do not occur in the context:
    `[{"kind": "number"|"code", "value": ...}]`.

    - Citation markers (`[1]`) and list numbers at the start of a line (`1.`) are not counted.
    - Code: a word containing both letters and digits (`XR-2040`, `ERR-7Q42`, `IP30`); case-insensitive.
    - Number: decimal and thousands separator differences are ignored (`1.200` = `1200`, `0,3` = `0.3`); small
      numbers spelled out in the context (not `on dört`, but `on`, `iki`) are accepted as digits too.
    `context_texts` must contain the question along with the chunk texts (repeating a number from the question
    is not an error). The check only asks "does this value occur in the context at all"; it cannot catch the
    right number being attributed to the wrong thing (4 months instead of 14 months).
    """
    folded, numbers = _context_index(context_texts)

    def in_context(text: str) -> bool:
        # Search with word boundaries: "XR-204" must not count as occurring inside "XR-2040".
        return re.search(rf"(?<![{_ALNUM}]){re.escape(_fold(text))}(?![{_ALNUM}])", folded) is not None

    def supported(token: str) -> bool:
        if _PLAIN_NUMBER.fullmatch(token):
            return bool(_number_variants(token) & numbers)
        if in_context(token):
            return True
        # Compound value ("10:30", "2026-014", "5-dakika"): every piece containing a digit must be in the context.
        for piece in re.split(r"[-–./,:_]", token):
            if not any(ch.isdigit() for ch in piece):
                continue
            if piece.isdigit():
                ok = bool(_number_variants(piece) & numbers)
            else:
                # Attached units such as "30dk", "5V": accept if the numeric part is in the context.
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
    """Did the model say "this is not in the documents"? A short answer with no citation and a stock phrase."""
    return not used_citations and len(answer) < 400 and bool(_NO_ANSWER.search(answer))


# ---------------------------------------------------------------- context budget

# In Turkish text one token is roughly 3 characters (range measured with the gemma tokenizer: 2.8–3.6);
# the lower end is used so the budget is not exceeded.
CHARS_PER_TOKEN = 3.0
# Share reserved for the answer when max_tokens is not given.
DEFAULT_OUTPUT_RESERVE = 1024
# Allowance for message framing, headers and reminders.
PROMPT_OVERHEAD = 160
# History messages may take up at most this share of the window.
HISTORY_SHARE = 0.3
MIN_TRUNCATED_CHARS = 200


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def fit_history(history: list[dict], max_tokens: int) -> tuple[list[dict], int]:
    """Fits the history into the budget by dropping the oldest first. Returns (kept history, dropped count)."""
    kept = list(history)
    while kept and sum(estimate_tokens(m["content"]) for m in kept) > max_tokens:
        kept.pop(0)
    return kept, len(history) - len(kept)


def fit_context(hits: list[dict], available_tokens: int) -> tuple[list[dict], dict[str, Any]]:
    """Fits the chunks into the budget in order (best first).

    Everything from the first chunk that does not fit is dropped (no chunk is picked from the middle, so the
    numbers do not shift). If no chunk fits, the first one is given truncated. The returned info goes to the trace:
    `{available_tokens, context_tokens, hits_total, hits_used, dropped: [n], truncated: [n]}`.
    """
    kept: list[dict] = []
    used = 0
    truncated: list[int] = []
    for n, hit in enumerate(hits, start=1):
        cost = estimate_tokens(hit["content"]) + 12  # header line: "[n] (file, sayfa X)"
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
    """In `skip` mode, the reason the LLM is skipped (`no_hits` | `below_threshold`), or None."""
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
    """Source list in the saved message: each source gets a flag saying whether the answer actually cited it."""
    used_set = set(used)
    return [{**source, "used": source["n"] in used_set} for source in sources]


def build_warnings(citations: dict[str, list[int]], unsupported: list[dict[str, str]]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = [
        {
            "type": "invalid_citation",
            "value": n,
            "message": f"The answer cites source [{n}], but there is no such source.",
        }
        for n in citations["invalid"]
    ]
    for item in unsupported:
        kind = "unsupported_code" if item["kind"] == "code" else "unsupported_number"
        label = "code" if item["kind"] == "code" else "number"
        warnings.append(
            {
                "type": kind,
                "value": item["value"],
                "message": f"The {label} \"{item['value']}\" in the answer does not occur in the retrieved chunks.",
            }
        )
    return warnings


# ---------------------------------------------------------------- run


class GenerationRun:
    """The search + generation run of one question. When `events()` finishes (or is cancelled),
    `finalize()` is called; the result fields (`citations`, `warnings`, `no_answer`...) are filled after that."""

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

    # -- preparation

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

    # -- generation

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
                log.warning("Could not generate follow-up questions", exc_info=True)
                return []
        return prompts.parse_followups(raw, gen.followup_count)

    async def events(self) -> AsyncIterator[dict]:
        """Stream events. Does not raise (except on cancellation): an error is an `error{message, code}` event."""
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
                f"Answer generation hit the {self.timeout_s:g}-second timeout; the text up to that point was saved."
            )
            ctx.trace.fail(message)
            yield {"type": "error", "message": message, "code": "timeout"}
        except Exception as exc:  # noqa: BLE001 - the error is passed to the user inside the stream
            log.exception("Could not generate the answer")
            self.error_code = ollama.error_code(exc)
            if ctx.answer:
                self.interrupted = "error"
            ctx.trace.fail(exc)
            yield {"type": "error", "message": str(exc), "code": self.error_code}
        finally:
            ctx.trace.finish()

    # -- result

    def finalize(self) -> None:
        """Runs citation verification and the numeric check on the answer (full or partial), writes to the trace."""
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
        """The `meta` field of the saved assistant message."""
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
        """Fields added to the `done` event (`trace_id` and `message_id` are added by the caller)."""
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


# ---------------------------------------------------------------- auxiliary LLM calls


async def generate_title(question: str, model: str | None, fallback: str) -> str:
    """Short conversation title from the first message; `fallback` if the LLM fails."""
    try:
        raw = await ollama.chat(
            prompts.build_title_messages(question), temperature=0.2, model=model, num_predict=40, timeout=60
        )
    except ollama.OllamaError:
        log.warning("Could not generate the title", exc_info=True)
        return fallback
    return prompts.clean_title(raw, fallback)


async def summarize_messages(
    previous_summary: str | None, messages: list[dict], model: str | None
) -> str | None:
    """Summary of the old messages; None if the LLM fails (the summary is not updated)."""
    try:
        raw = await ollama.chat(
            prompts.build_summary_messages(previous_summary, messages),
            temperature=0.1,
            model=model,
            num_predict=400,
            timeout=120,
        )
    except ollama.OllamaError:
        log.warning("Could not generate the conversation summary", exc_info=True)
        return None
    return raw.strip()[:4000] or None
