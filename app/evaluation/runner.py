"""Değerlendirme çalıştırıcısı: bir soruyu hatta verir, ölçer; bir çalıştırmayı arka planda yürütür.

- `evaluate_case`: tek soru → arama (+ istenirse cevap, kurala dayalı kontroller ve hakem) → sonuç sözlüğü.
- `run_cases`: soru listesi üzerinde sırayla çalışır (API ve `scripts/eval.py` ortak kullanır).
- `execute_run`: veritabanındaki bir çalıştırmayı yürütür; ilerleme ve sonuçlar her sorudan sonra yazılır.
- `manager`: API sürecindeki tek işçili kuyruk. GPU ortak olduğu için çalıştırmalar sırayla işlenir.

Hat, sohbetle aynı giriş noktalarından çağrılır (`pipeline.search`, `pipeline.answer`); arama hattına
eklenen her aşama ve `RagOptions` alanı burada kendiliğinden ölçülür.
"""

import asyncio
import logging
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID

from .. import db
from ..config import settings
from ..rag import pipeline
from . import judge, metrics, scoring, store

log = logging.getLogger(__name__)

_HIT_SCALARS = (str, int, float, bool, type(None))


@dataclass
class RunConfig:
    """Bir çalıştırmanın hat dışı ayarları (hat ayarları `RagOptions` içindedir)."""

    # False: yalnızca arama (LLM çağrılmaz). True: cevap üretilir ve cevap kalitesi ölçülür.
    with_answers: bool = False
    # Cevap üretildiğinde LLM hakemi de çalışsın mı? (Kurala dayalı kontroller her zaman çalışır.)
    judge: bool = True
    # Hakem modeli; None ise LLM_MODEL.
    judge_model: str | None = None
    # Yalnızca ilk N soru.
    limit: int | None = None
    # Yalnızca bu türlerdeki sorular.
    question_types: list[str] | None = None
    # True: arama, veri kümesinin beklenen belgeleriyle sınırlanır (RagOptions.document_ids doldurulur).
    # Ortak veritabanında başka belgeler varken ölçümün karşılaştırılabilir kalması için.
    scope_to_dataset: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "RunConfig":
        data = data or {}
        return cls(**{key: data[key] for key in cls.__dataclass_fields__ if key in data})


def worker_id(role: str = "api") -> str:
    return f"{socket.gethostname()}:{role}"


def select_cases(cases: list[dict], config: RunConfig) -> list[dict]:
    selected = cases
    if config.question_types:
        wanted = set(config.question_types)
        selected = [c for c in selected if (c.get("question_type") or "untyped") in wanted]
    if config.limit:
        selected = selected[: config.limit]
    return selected


async def scope_options(
    options: pipeline.RagOptions, cases: list[dict], config: RunConfig
) -> pipeline.RagOptions:
    """`scope_to_dataset` açıksa aramayı veri kümesindeki beklenen belgelerle sınırlar.

    İstekte `document_ids` zaten verilmişse dokunmaz. Beklenen belgelerden hiçbiri yüklü değilse ValueError.
    """
    if not config.scope_to_dataset or options.document_ids is not None:
        return options
    names = sorted({name for case in cases for name in case.get("expected_files") or []})
    rows = await db.fetch_all(
        "SELECT id FROM documents WHERE filename = ANY(%s) AND status = 'ready' ORDER BY filename, id", (names,)
    )
    if not rows:
        raise ValueError("Veri kümesinin beklenen belgelerinden hiçbiri yüklü değil; önce belgeleri yükleyin")
    return options.model_copy(update={"document_ids": [row["id"] for row in rows]})


def model_names(options: pipeline.RagOptions, config: RunConfig) -> dict:
    return {
        "llm": options.model if config.with_answers else None,
        "embed": settings.embed_model,
        "judge": (config.judge_model or settings.llm_model) if config.with_answers and config.judge else None,
    }


def compact_hits(hits: list[dict]) -> list[dict]:
    """Parçaları saklanacak biçime indirger: metin ve tüm sayısal/metin alanlar (yeni aşamaların ekledikleri dahil)."""
    out = []
    for n, hit in enumerate(hits, start=1):
        item: dict[str, Any] = {"n": n, "chunk_id": hit.get("id")}
        for key, value in hit.items():
            if key == "id":
                continue
            if isinstance(value, UUID):
                item[key] = str(value)
            elif isinstance(value, _HIT_SCALARS):
                item[key] = value
        out.append(item)
    return out


def question_snapshot(case: dict) -> dict:
    return {
        key: case.get(key)
        for key in (
            "external_id",
            "expected_files",
            "expected_page",
            "expected_answer",
            "language",
            "answerable",
            "key_facts",
            "evidence",
        )
    }


async def _judge(case: dict, answer: str, hits: list[dict], config: RunConfig, timings: dict) -> dict:
    out: dict[str, Any] = {}
    answerable = bool(case.get("answerable", True))
    # Referans cevap yoksa doğruluk hakeme sorulamaz.
    if case.get("expected_answer") or not answerable:
        try:
            result = await judge.judge_correctness(
                case["question"], case.get("expected_answer"), answer, answerable, config.judge_model
            )
            timings["judge_correctness_ms"] = result.pop("ms", None)
            out["correctness"] = result
        except judge.JudgeError as exc:
            log.warning("Hakem çağrısı başarısız (doğruluk): %s", exc)
            out["correctness"] = {"verdict": None, "reason": f"hata: {exc}"[:300]}

    if scoring.is_pure_abstention(answer):
        # Yalnızca "belgelerde yok" diyen cevap tanım gereği sadıktır; küçük hakem burada uyduruyor.
        out["faithfulness"] = {"verdict": "faithful", "reason": "kural: yalnızca çekimser cevap", "by_rule": True}
        return out
    try:
        assessed = await judge.assess_faithfulness(hits, answer, config.judge_model)
        timings["judge_faithfulness_ms"] = assessed["faithfulness"].pop("ms", None)
        out["faithfulness"] = assessed["faithfulness"]
        if assessed["citation_support"] is not None:
            assessed["citation_support"].pop("ms", None)
            out["citation_support"] = assessed["citation_support"]
    except judge.JudgeError as exc:
        log.warning("Hakem çağrısı başarısız (sadakat): %s", exc)
        out["faithfulness"] = {"verdict": None, "reason": f"hata: {exc}"[:300]}
    return out


async def evaluate_case(case: dict, options: pipeline.RagOptions, config: RunConfig) -> dict:
    """Bir soruyu çalıştırır ve sonuç sözlüğünü döndürür. Hata fırlatmaz (iptal dışında); hata `error` alanındadır."""
    error: str | None = None
    hits: list[dict] = []
    answer: str | None = None
    timings: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    query = case["question"]
    started = time.perf_counter()
    try:
        if config.with_answers:
            ctx = pipeline.new_context(case["question"], options=options)
            async for event in pipeline.answer(ctx):
                if event.get("type") == "error":
                    error = str(event.get("message"))
            answer = ctx.answer or None
        else:
            ctx = await pipeline.search(case["question"], options)
        hits, query = ctx.hits, ctx.query
        timings = dict(ctx.trace.timings)
        extra = dict(ctx.trace.extra)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - tek sorunun hatası çalıştırmayı durdurmasın; sonuca yazılır
        log.warning("Soru çalıştırılamadı: %s", exc, exc_info=True)
        error = f"{type(exc).__name__}: {exc}"
    timings.setdefault("total_ms", round((time.perf_counter() - started) * 1000, 1))

    k = options.top_k or settings.top_k
    retrieval = metrics.retrieval_metrics(hits, case, k) if error is None or hits else None
    answer_metrics = None
    if config.with_answers and answer and error is None:
        verdicts = await _judge(case, answer, hits, config, timings) if config.judge else None
        answer_metrics = scoring.score_answer(case, answer, hits, retrieval, verdicts)
    elif config.with_answers and error is None:
        error = "Model boş cevap döndürdü"

    return {
        "position": case["position"],
        "question": case["question"],
        "question_type": case.get("question_type"),
        "question_data": question_snapshot(case),
        "query": query,
        "hits": compact_hits(hits),
        "answer": answer,
        "timings": timings,
        "extra": extra,
        "retrieval": retrieval,
        "answer_metrics": answer_metrics,
        "error_tags": scoring.error_tags(answer_metrics, error),
        "error": error[:2000] if error else None,
    }


async def run_cases(
    cases: list[dict],
    options: pipeline.RagOptions,
    config: RunConfig,
    on_result: Callable[[dict], Awaitable[None]] | None = None,
    should_stop: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[list[dict], bool]:
    """Soruları sırayla çalıştırır. (sonuçlar, tamamlandı mı) döndürür; `should_stop` True derse erken biter."""
    results: list[dict] = []
    for case in cases:
        if should_stop is not None and await should_stop():
            return results, False
        result = await evaluate_case(case, options, config)
        results.append(result)
        if on_result is not None:
            await on_result(result)
    return results, True


def summarize(results: list[dict], options: pipeline.RagOptions) -> dict:
    return metrics.aggregate(results, options.top_k or settings.top_k)


# ---------------------------------------------------------------- kayıtlı çalıştırmalar


async def execute_run(run_id: UUID, worker: str) -> None:
    """Veritabanındaki çalıştırmayı yürütür. Yarım kalmış bir çalıştırmada yazılmış soruları atlar (sürdürür)."""
    run = await store.get_run(run_id)
    if run is None or run["status"] not in store.ACTIVE:
        return
    try:
        options = pipeline.RagOptions(**run["options"])
    except ValueError as exc:  # kayıt ile çalıştırma arasında RagOptions şeması değişmiş olabilir
        await store.finish_run(run_id, "failed", None, None, f"Kayıtlı seçenekler artık geçerli değil: {exc}"[:2000])
        return
    config = RunConfig.from_dict(run["config"])
    results: list[dict] = []
    try:
        if run["dataset_id"] is None:
            raise RuntimeError("Veri kümesi silinmiş; çalıştırma sürdürülemiyor")
        cases = select_cases(await store.get_questions(run["dataset_id"]), config)
        if not cases:
            raise RuntimeError("Seçime uyan soru yok")
        if not await store.start_run(run_id, len(cases), worker):
            return  # bu arada iptal edilmiş
        results = await store.get_results(run_id)
        done = {r["position"] for r in results}

        async def save(result: dict) -> None:
            await store.add_result(run_id, result)

        async def stop() -> bool:
            return await store.cancel_requested(run_id)

        new, finished = await run_cases([c for c in cases if c["position"] not in done], options, config, save, stop)
        results += new
        if not finished:
            await _finish(run_id, "cancelled", results, options)
            return
        errors = [r["error"] for r in results if r.get("error")]
        if errors and len(errors) == len(results):
            await _finish(run_id, "failed", results, options, f"Tüm sorular hata verdi. İlk hata: {errors[0]}")
        else:
            await _finish(run_id, "completed", results, options)
    except asyncio.CancelledError:
        # Görev iptal edildi: istenmiş iptalse `cancelled` yaz; süreç kapanıyorsa durum `running` kalır
        # ve bir sonraki açılışta kaldığı yerden sürer (bkz. Manager.start).
        if await asyncio.shield(store.cancel_requested(run_id)):
            results = await asyncio.shield(store.get_results(run_id))
            await asyncio.shield(_finish(run_id, "cancelled", results, options))
        raise
    except Exception as exc:  # noqa: BLE001 - arka plan görevi; hata çalıştırma kaydına yazılır
        log.exception("Değerlendirme çalıştırması başarısız: %s", run_id)
        await _finish(run_id, "failed", results, options, f"{type(exc).__name__}: {exc}"[:2000])


async def _finish(
    run_id: UUID, status: str, results: list[dict], options: pipeline.RagOptions, error: str | None = None
) -> None:
    summary = summarize(results, options) if results else None
    fingerprint = metrics.retrieval_fingerprint(results) if results and status == "completed" else None
    await store.finish_run(run_id, status, summary, fingerprint, error)


class Manager:
    """API sürecindeki çalıştırma kuyruğu: tek işçi, sırayla."""

    def __init__(self) -> None:
        self.worker = worker_id("api")
        self._queue: asyncio.Queue[UUID] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._current: asyncio.Task | None = None
        self.current_run: UUID | None = None

    async def start(self) -> None:
        """İşçiyi başlatır; bu sürecin (yeniden başlatma öncesinden) yarım kalan çalıştırmalarını kuyruğa alır."""
        await store.fail_stale_runs()
        for run in await store.unfinished_runs(self.worker):
            self._queue.put_nowait(run["id"])
        self._task = asyncio.create_task(self._work(), name="evaluation-worker")

    async def stop(self) -> None:
        for task in (self._current, self._task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._current, self._task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001 - kapanışta hata yutulur
                    pass
        self._task = self._current = None

    def enqueue(self, run_id: UUID) -> None:
        self._queue.put_nowait(run_id)

    def cancel_current(self, run_id: UUID) -> None:
        """Şu an bu süreçte çalışan çalıştırmayı (süren LLM çağrısını beklemeden) keser."""
        if self.current_run == run_id and self._current is not None:
            self._current.cancel()

    async def _work(self) -> None:
        while True:
            run_id = await self._queue.get()
            self.current_run = run_id
            self._current = asyncio.create_task(execute_run(run_id, self.worker), name=f"evaluation-run-{run_id}")
            try:
                await self._current
            except asyncio.CancelledError:
                if not self._current.cancelled():
                    raise  # işçinin kendisi iptal edildi (kapanış)
            except Exception:  # noqa: BLE001 - execute_run hataları kendisi yazar; işçi yaşamaya devam eder
                log.exception("Değerlendirme işçisi beklenmeyen hata aldı")
            finally:
                self.current_run = None


manager = Manager()
