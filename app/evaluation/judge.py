"""LLM judge: correctness of the answer against the reference and faithfulness to the retrieved context.

The judge is a small local model too (default: the same as the answer model). Therefore:
- each call looks at a single question and returns structured JSON (`reason` first, then `verdict`);
- temperature 0 and a fixed seed are used;
- for numbers and codes the decision is not left to the judge (see `checks.check_facts`);
- its reliability is measured with hand-labelled examples (see `calibration`, eval/judge-calibration.jsonl).

The client is private to this module (`app.llm.ollama.chat` is not used because Ollama's `format` field is needed).
"""

import json
import re
import time

import httpx

from ..config import settings
from . import checks

CORRECTNESS_VERDICTS = ("correct", "partial", "incorrect", "abstained")
FAITHFULNESS_VERDICTS = ("faithful", "partial", "unfaithful")
# Maximum characters taken from each chunk given to the judge (to avoid overflowing the context window).
CONTEXT_CHARS = 1600
MAX_OUTPUT_TOKENS = 220

CORRECTNESS_PROMPT = """You grade answers produced by a document question-answering system.
Compare the SYSTEM ANSWER with the REFERENCE ANSWER for the QUESTION. The texts may be in Turkish or \
English; a difference in language or wording does not matter, only the facts do. Ignore source markers \
like [1].

Choose exactly one verdict:
- "correct": the system answer states the same key facts as the reference. Numbers, dates, names and \
codes must match exactly. Extra details that do not contradict the reference are fine.
- "partial": only part of the reference is given, or a correct fact is mixed with a wrong one.
- "incorrect": the key fact is missing, has a different value, or contradicts the reference.
- "abstained": the system answer says the information is not available or not in the documents.

Reply with JSON: {"reason": "<one short sentence>", "verdict": "<verdict>"}"""

FAITHFULNESS_PROMPT = """You check whether an answer is supported by the given CONTEXT passages.
Look at every factual claim in the ANSWER (especially numbers, dates, names and codes) and check that \
the same fact appears in the CONTEXT. The texts may be in Turkish or English; translation between them \
is fine. Do not use your own knowledge. Ignore source markers like [1].

Choose exactly one verdict:
- "faithful": every factual claim in the answer appears in the context, or the answer only says the \
information is not available.
- "partial": some claims are supported and at least one is not.
- "unfaithful": the main claim is not in the context or contradicts it.

Reply with JSON: {"reason": "<one short sentence>", "verdict": "<verdict>"}"""

_UNANSWERABLE_NOTE = (
    "(The documents do NOT contain the answer to this question. The expected behaviour is to say that "
    'the information is not available: verdict "abstained". Any concrete answer is "incorrect".)'
)


class JudgeError(RuntimeError):
    pass


_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(base_url=settings.ollama_url, timeout=httpx.Timeout(600, connect=10))
    return _client


async def aclose() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


def _schema(verdicts: tuple[str, ...]) -> dict:
    return {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "verdict": {"type": "string", "enum": list(verdicts)},
        },
        "required": ["reason", "verdict"],
    }


def parse_verdict(raw: str, verdicts: tuple[str, ...]) -> dict:
    """Converts the judge output to the {"verdict", "reason"} form; verdict is None if it cannot be parsed (pure)."""
    reason = ""
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            reason = str(data.get("reason") or "").strip()
            verdict = str(data.get("verdict") or "").strip().lower()
            if verdict in verdicts:
                return {"verdict": verdict, "reason": reason[:500]}
    except ValueError:
        pass
    # If the JSON is broken, fall back to the first valid verdict word in the text ("unfaithful" wins over "faithful").
    lowered = raw.lower()
    found = [(lowered.find(v), -len(v), v) for v in verdicts if re.search(rf"(?<![a-z]){v}(?![a-z])", lowered)]
    if found:
        position = min(found)[0]
        candidates = [v for pos, _, v in found if pos == position]
        return {"verdict": max(candidates, key=len), "reason": (reason or raw.strip())[:500]}
    return {"verdict": None, "reason": (reason or raw.strip())[:500]}


async def _ask(system: str, user: str, verdicts: tuple[str, ...], model: str | None) -> dict:
    payload = {
        "model": model or settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "format": _schema(verdicts),
        "options": {
            "temperature": 0,
            "seed": 7,
            "num_ctx": settings.llm_num_ctx,
            "num_predict": MAX_OUTPUT_TOKENS,
        },
    }
    start = time.perf_counter()
    try:
        response = await _get_client().post("/api/chat", json=payload)
    except httpx.HTTPError as exc:
        raise JudgeError(f"Could not reach the judge model: {exc}") from exc
    if response.status_code != 200:
        raise JudgeError(f"Judge model {response.status_code}: {response.text[:300]}")
    result = parse_verdict(response.json().get("message", {}).get("content", ""), verdicts)
    result["ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


def correctness_message(question: str, expected_answer: str | None, answer: str, answerable: bool) -> str:
    reference = expected_answer or ""
    if not answerable:
        reference = f"{reference}\n{_UNANSWERABLE_NOTE}".strip()
    return f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\nSYSTEM ANSWER:\n{answer}"


def faithfulness_message(hits: list[dict], answer: str, numbers: list[int] | None = None) -> str:
    """`numbers`: the chunks' original citation numbers (when only the cited chunks are given)."""
    numbers = numbers or list(range(1, len(hits) + 1))
    if hits:
        context = "\n\n".join(
            f"[{n}] {(hit.get('content') or '')[:CONTEXT_CHARS]}" for n, hit in zip(numbers, hits, strict=True)
        )
    else:
        context = "(no passages)"
    return f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"


async def judge_correctness(
    question: str, expected_answer: str | None, answer: str, answerable: bool = True, model: str | None = None
) -> dict:
    """{"verdict": correct|partial|incorrect|abstained|None, "reason", "ms"}"""
    message = correctness_message(question, expected_answer, answer, answerable)
    return await _ask(CORRECTNESS_PROMPT, message, CORRECTNESS_VERDICTS, model)


async def judge_faithfulness(
    hits: list[dict], answer: str, model: str | None = None, numbers: list[int] | None = None
) -> dict:
    """{"verdict": faithful|partial|unfaithful|None, "reason", "ms"}"""
    message = faithfulness_message(hits, answer, numbers)
    return await _ask(FAITHFULNESS_PROMPT, message, FAITHFULNESS_VERDICTS, model)


async def assess_faithfulness(hits: list[dict], answer: str, model: str | None = None, two_step: bool = True) -> dict:
    """Faithfulness to the context and citation support: {"faithfulness": {...}, "citation_support": {...} | None}.

    The small judge model often misses the support in a long context (K chunks). Hence two steps:
    1. The judge gets only the chunks the answer cites. If it says "faithful", the answer is supported by its
       citations (`citation_support`) and, since those chunks are part of the context, faithful to the context.
    2. Otherwise it is asked again with all chunks; the faithfulness verdict is that second answer.
    If there is no citation or every chunk is cited, a single call is made. `two_step=False` always gives
    the full context.
    """
    cited = [n for n in checks.parse_citations(answer) if 1 <= n <= len(hits)]
    if not two_step or not cited or len(cited) == len(hits):
        full = await judge_faithfulness(hits, answer, model)
        return {"faithfulness": {**full, "context": "all"}, "citation_support": dict(full) if cited else None}
    first = await judge_faithfulness([hits[n - 1] for n in cited], answer, model, numbers=cited)
    if first["verdict"] == "faithful":
        return {"faithfulness": {**first, "context": "cited"}, "citation_support": first}
    second = await judge_faithfulness(hits, answer, model)
    second["ms"] = round((second.get("ms") or 0) + (first.get("ms") or 0), 1)
    return {"faithfulness": {**second, "context": "all"}, "citation_support": first}


# ---------------------------------------------------------------- reliability check


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Agreement rate and Cohen's kappa from (human label, judge verdict) pairs (pure)."""
    total = len(pairs)
    if not total:
        return {"n": 0, "agreement": None, "kappa": None, "confusion": {}}
    same = sum(1 for human, machine in pairs if human == machine)
    labels = sorted({label for pair in pairs for label in pair})
    observed = same / total
    expected = sum(
        (sum(1 for h, _ in pairs if h == label) / total) * (sum(1 for _, m in pairs if m == label) / total)
        for label in labels
    )
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    confusion: dict[str, dict[str, int]] = {}
    for human, machine in pairs:
        confusion.setdefault(human, {}).setdefault(machine, 0)
        confusion[human][machine] += 1
    return {"n": total, "agreement": round(observed, 4), "kappa": round(kappa, 4), "confusion": confusion}


async def calibrate(items: list[dict], model: str | None = None, two_step: bool = True) -> dict:
    """Runs the judge on hand-labelled examples and measures the agreement.

    Each example: {"question", "expected_answer", "answer", "answerable"?, "context": [text...],
    "human_correct": correct|partial|incorrect|abstained, "human_faithful": faithful|partial|unfaithful}.
    Binary agreement is reported too (correct / not correct): that is the distinction used in practice.
    """
    correctness: list[tuple[str, str]] = []
    faithfulness: list[tuple[str, str]] = []
    details: list[dict] = []
    for item in items:
        detail = {"id": item.get("id"), "question": item["question"]}
        if item.get("human_correct"):
            result = await judge_correctness(
                item["question"], item.get("expected_answer"), item["answer"], item.get("answerable", True), model
            )
            correctness.append((item["human_correct"], result["verdict"] or "unparsed"))
            detail["correctness"] = {"human": item["human_correct"], "judge": result["verdict"], **result}
        if item.get("human_faithful"):
            hits = [{"content": text} for text in item.get("context") or []]
            result = (await assess_faithfulness(hits, item["answer"], model, two_step))["faithfulness"]
            faithfulness.append((item["human_faithful"], result["verdict"] or "unparsed"))
            detail["faithfulness"] = {"human": item["human_faithful"], "judge": result["verdict"], **result}
        details.append(detail)

    def binary(pairs: list[tuple[str, str]], positive: str) -> list[tuple[str, str]]:
        return [("yes" if h == positive else "no", "yes" if m == positive else "no") for h, m in pairs]

    return {
        "model": model or settings.llm_model,
        "two_step": two_step,
        "correctness": agreement(correctness),
        "correctness_binary": agreement(binary(correctness, "correct")),
        "faithfulness": agreement(faithfulness),
        "faithfulness_binary": agreement(binary(faithfulness, "faithful")),
        "details": details,
    }
