"""Markdown reports: single run, comparison and experiment matrix (pure)."""

from typing import Any

from .dataset import TYPE_LABELS
from .scoring import ERROR_LABELS

RETRIEVAL_ROWS = (
    ("hit_at_1", "İsabet@1"),
    ("hit_at_3", "İsabet@3"),
    ("hit_at_k", "İsabet@K"),
    ("mrr", "MRR"),
    ("ndcg", "nDCG@K (belge)"),
    ("recall", "Recall@K (beklenen belgeler)"),
    ("all_found", "Tüm beklenen belgeler bulundu"),
    ("evidence_hit", "Cevabı içeren parça ilk K'da (en az biri)"),
    ("context_has_answer", "Bağlam cevabın tamamını içeriyor"),
)
ANSWER_ROWS = (
    ("accuracy", "Doğruluk (nihai; cevapsız sorular dahil)"),
    ("answerable_accuracy", "Doğruluk (cevaplanabilir sorular)"),
    ("facts_accuracy", "Kural: referanstaki sayı/kod cevapta var"),
    ("judge_accuracy", "Hakem: doğru"),
    ("judge_score", "Hakem puanı (doğru=1, kısmi=0,5)"),
    ("faithfulness", "Hakem: bağlama sadık"),
    ("grounded_numbers", "Kural: cevaptaki tüm sayılar bağlamda var"),
    ("citation_rate", "Kaynak gösterilen cevaplar"),
    ("citation_accuracy", "Atıf doğru parçayı gösteriyor"),
    ("citation_precision", "Atıf kesinliği (ortalama)"),
    ("citation_support", "Hakem: atıf yapılan parçalar cevabı destekliyor"),
    ("abstention", "Cevapsız sorularda çekimser kalma"),
    ("false_abstention", "Cevaplanabilir soruda yersiz \"bilgi yok\""),
    ("language_match", "Cevap dili = soru dili"),
)
LATENCY_LABELS = {
    "rewrite_ms": "sorgu yeniden yazma",
    "embed_ms": "soru embedding'i",
    "search_ms": "veritabanı araması",
    "rerank_ms": "yeniden sıralama",
    "first_token_ms": "ilk token",
    "llm_ms": "LLM (cevabın tamamı)",
    "total_ms": "hattın tamamı",
    "judge_correctness_ms": "hakem: doğruluk",
    "judge_faithfulness_ms": "hakem: sadakat",
}


def num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}".replace(".", ",")


def rate(node: Any) -> str:
    """{rate, count, total} → `27/30 (%90)`; plain number → `0,950`."""
    if node is None:
        return "–"
    if isinstance(node, dict):
        return f"{node['count']}/{node['total']} (%{round(node['rate'] * 100)})"
    return num(node)


def cell(text: Any) -> str:
    return str(text if text is not None else "–").replace("|", "\\|").replace("\n", " ")


def table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return lines


def options_line(options: dict | None) -> str:
    if not options:
        return "varsayılan"
    return ", ".join(f"`{k}={v}`" for k, v in options.items() if v is not None)


def _metric_table(section: dict | None, rows: tuple[tuple[str, str], ...]) -> list[str]:
    if not section:
        return ["Ölçülmedi."]
    return table(["Metrik", "Değer"], [[label, rate(section.get(key))] for key, label in rows if key in section])


def type_breakdown(metrics: dict) -> list[str]:
    rows = []
    for name, section in (metrics.get("by_type") or {}).items():
        retrieval, answers = section.get("retrieval") or {}, section.get("answers") or {}
        rows.append(
            [
                TYPE_LABELS.get(name, name),
                section["count"],
                rate(retrieval.get("hit_at_1")),
                rate(retrieval.get("hit_at_k")),
                num(retrieval.get("mrr")),
                num(retrieval.get("ndcg")),
                num(retrieval.get("recall")),
                rate(answers.get("accuracy")),
                rate(answers.get("faithfulness")),
                rate(answers.get("citation_accuracy")),
            ]
        )
    headers = ["Tür", "Soru", "İsabet@1", "İsabet@K", "MRR", "nDCG", "Recall", "Doğruluk", "Sadakat", "Atıf"]
    return table(headers, rows)


def latency_table(metrics: dict) -> list[str]:
    latency = metrics.get("latency") or {}
    if not latency:
        return ["Ölçülmedi."]
    rows = [
        [LATENCY_LABELS.get(key, key), f"`{key}`", num(v["p50"], 1), num(v["p95"], 1), num(v["mean"], 1), v["n"]]
        for key, v in latency.items()
    ]
    return table(["Aşama", "Anahtar", "p50 (ms)", "p95 (ms)", "Ortalama (ms)", "Ölçüm"], rows)


def error_section(metrics: dict, results: list[dict], examples: int = 3) -> list[str]:
    errors = metrics.get("errors") or {}
    if not errors:
        return ["Hata etiketi yok."]
    lines = table(
        ["Hata türü", "Etiket", "Soru sayısı"],
        [[ERROR_LABELS.get(tag, tag), f"`{tag}`", count] for tag, count in errors.items()],
    )
    for tag in errors:
        tagged = [r for r in results if tag in (r.get("error_tags") or [])][:examples]
        if not tagged:
            continue
        lines += ["", f"**{ERROR_LABELS.get(tag, tag)}** (`{tag}`), örnekler:", ""]
        for result in tagged:
            data = result.get("question_data") or {}
            answer_metrics = result.get("answer_metrics") or {}
            details = []
            missing = (answer_metrics.get("facts") or {}).get("missing")
            if missing:
                details.append(f"eksik bilgi: {', '.join(missing)}")
            if answer_metrics.get("ungrounded_numbers"):
                details.append(f"bağlamda olmayan sayılar: {', '.join(answer_metrics['ungrounded_numbers'])}")
            if result.get("error"):
                details.append(f"hata: {result['error'][:200]}")
            lines.append(f"- **S{result['position']}** {cell(result['question'])}")
            if data.get("expected_answer"):
                lines.append(f"  - beklenen: {cell(data['expected_answer'])}")
            if result.get("answer"):
                lines.append(f"  - cevap: {cell(result['answer'][:400])}")
            if details:
                lines.append(f"  - {'; '.join(details)}")
    return lines


def question_table(results: list[dict]) -> list[str]:
    rows = []
    for result in results:
        retrieval, answers = result.get("retrieval") or {}, result.get("answer_metrics") or {}
        correct = answers.get("correct")
        rows.append(
            [
                result["position"],
                TYPE_LABELS.get(result.get("question_type"), result.get("question_type") or "–"),
                retrieval.get("rank") or ("–" if not result.get("retrieval") else "yok"),
                {True: "evet", False: "HAYIR", None: "–"}[correct],
                ", ".join(result.get("error_tags") or []) or "–",
                result["question"],
            ]
        )
    return table(["#", "Tür", "Sıra", "Doğru", "Hata etiketleri", "Soru"], rows)


def run_header(run: dict) -> list[str]:
    models = run.get("models") or {}
    config = run.get("config") or {}
    lines = [
        f"- Veri kümesi: {run.get('dataset_name') or '–'}",
        f"- Durum: `{run.get('status')}`, soru: {run.get('progress_done')}/{run.get('progress_total')}",
        f"- Başlangıç: {run.get('started_at') or run.get('created_at') or '–'}",
        f"- Süre: {num((run['duration_ms'] or 0) / 1000, 1)} sn" if run.get("duration_ms") else "- Süre: –",
        f"- Seçenekler (`RagOptions`): {options_line(run.get('options'))}",
        f"- Modeller: cevap `{models.get('llm') or '–'}`, embedding `{models.get('embed') or '–'}`, "
        f"hakem `{models.get('judge') or '–'}`",
        f"- Kapsam: {'arama + cevap kalitesi' if config.get('with_answers') else 'yalnızca arama'}",
    ]
    if run.get("error"):
        lines.append(f"- Not: {run['error']}")
    return lines


def run_report(run: dict, results: list[dict]) -> str:
    metrics = run.get("metrics") or {}
    answers = metrics.get("answers") or {}
    lines = [f"# Değerlendirme: {run.get('name')}", "", *run_header(run), ""]
    lines += ["## Arama metrikleri", "", *_metric_table(metrics.get("retrieval"), RETRIEVAL_ROWS), ""]
    lines += ["## Cevap kalitesi", "", *_metric_table(metrics.get("answers"), ANSWER_ROWS), ""]
    if answers:
        lines += [
            f"Bağlam cevabı içerdiği halde cevabın yanlış olduğu soru: "
            f"**{answers.get('retrieval_ok_answer_wrong')}** / {answers.get('retrieval_ok')}.",
            "",
        ]
    if metrics:
        lines += ["## Soru türüne göre kırılım", "", *type_breakdown(metrics), ""]
        lines += ["## Aşama gecikmeleri", "", *latency_table(metrics), ""]
        lines += ["## Hata türleri", "", *error_section(metrics, results), ""]
    if results:
        lines += ["## Soru bazında sonuçlar", "", *question_table(results), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- experiment matrix


def experiment_rows(runs: list[dict]) -> list[dict]:
    """Rows of the experiment table (shared by the API and Markdown)."""
    rows: list[dict] = []
    first_by_fingerprint: dict[str, str] = {}
    for run in runs:
        metrics = run.get("metrics") or {}
        retrieval, answers, latency = (
            metrics.get("retrieval") or {},
            metrics.get("answers") or {},
            metrics.get("latency") or {},
        )
        note = run.get("error")
        fingerprint = run.get("fingerprint")
        if fingerprint:
            if fingerprint in first_by_fingerprint:
                same = f"Arama sonuçları \"{first_by_fingerprint[fingerprint]}\" ile birebir aynı"
                note = f"{same}; {note}" if note else same
            else:
                first_by_fingerprint[fingerprint] = run.get("name") or str(run.get("id"))
        # Notes left by the pipeline (e.g. reranker service down): the option may be requested but not applied.
        for text, count in list((metrics.get("pipeline_notes") or {}).items())[:2]:
            extra_note = f"{text} ({count} soru)"
            note = f"{note}; {extra_note}" if note else extra_note
        rows.append(
            {
                "run_id": run.get("id"),
                "position": run.get("experiment_position"),
                "label": run.get("name"),
                "status": run.get("status"),
                "requested_options": run.get("requested_options"),
                "options": run.get("options"),
                "progress_done": run.get("progress_done"),
                "progress_total": run.get("progress_total"),
                "k": retrieval.get("k"),
                "hit_at_1": retrieval.get("hit_at_1"),
                "hit_at_3": retrieval.get("hit_at_3"),
                "hit_at_k": retrieval.get("hit_at_k"),
                "mrr": retrieval.get("mrr"),
                "ndcg": retrieval.get("ndcg"),
                "recall": retrieval.get("recall"),
                "context_has_answer": retrieval.get("context_has_answer"),
                "accuracy": answers.get("accuracy"),
                "faithfulness": answers.get("faithfulness"),
                "citation_accuracy": answers.get("citation_accuracy"),
                "abstention": answers.get("abstention"),
                "retrieval_ok_answer_wrong": answers.get("retrieval_ok_answer_wrong"),
                "search_p50_ms": (latency.get("search_ms") or {}).get("p50"),
                "total_p50_ms": (latency.get("total_ms") or {}).get("p50"),
                "total_p95_ms": (latency.get("total_ms") or {}).get("p95"),
                "duration_ms": run.get("duration_ms"),
                "note": note,
            }
        )
    return rows


def experiment_table(rows: list[dict]) -> list[str]:
    headers = [
        "#", "Yapılandırma", "Durum", "İsabet@1", "İsabet@3", "İsabet@K", "MRR", "nDCG", "Recall",
        "Bağlam tam", "Doğruluk", "Sadakat", "Atıf", "p50 toplam (ms)", "Not",
    ]  # fmt: skip
    body = [
        [
            row["position"],
            row["label"],
            row["status"],
            rate(row["hit_at_1"]),
            rate(row["hit_at_3"]),
            rate(row["hit_at_k"]),
            num(row["mrr"]),
            num(row["ndcg"]),
            num(row["recall"]),
            rate(row["context_has_answer"]),
            rate(row["accuracy"]),
            rate(row["faithfulness"]),
            rate(row["citation_accuracy"]),
            num(row["total_p50_ms"], 1),
            row["note"] or "–",
        ]
        for row in rows
    ]
    return table(headers, body)


def experiment_report(experiment: dict, runs: list[dict]) -> str:
    lines = [
        f"# Deney matrisi: {experiment.get('name')}",
        "",
        f"- Veri kümesi: {experiment.get('dataset_name') or '–'}",
        f"- Oluşturma: {experiment.get('created_at')}",
        f"- Yapılandırma sayısı: {len(runs)}",
        "",
        *experiment_table(experiment_rows(runs)),
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- comparison


def comparison_report(comparison: dict) -> str:
    base, candidate = comparison["base"], comparison["candidate"]
    lines = [
        f"# Karşılaştırma: {base.get('name')} → {candidate.get('name')}",
        "",
        f"- Taban: {base.get('name')} ({options_line(base.get('options'))})",
        f"- Aday: {candidate.get('name')} ({options_line(candidate.get('options'))})",
    ]
    changes = comparison.get("option_changes") or {}
    if changes:
        changed = ", ".join(f"`{k}`: {v['base']} → {v['candidate']}" for k, v in changes.items())
        lines.append(f"- Değişen seçenekler: {changed}")
    if comparison.get("same_retrieval"):
        lines.append("- Arama sonuçları iki çalıştırmada birebir aynı.")
    lines += ["", "## Metrik farkları", ""]
    marks = {True: "iyileşti", False: "geriledi", None: ""}
    lines += table(
        ["Metrik", "Taban", "Aday", "Fark", ""],
        [
            [f"`{m['metric']}`", num(m["base"]), num(m["candidate"]), num(m["delta"]), marks[m["better"]]]
            for m in comparison["metrics"]
        ],
    )
    questions = comparison["questions"]
    lines += [
        "",
        "## Sorular",
        "",
        f"- Eşleşen soru: {questions['matched']}",
        f"- Arama: {questions['retrieval']['improved']} iyileşti, {questions['retrieval']['regressed']} geriledi",
        f"- Cevap: {questions['answer']['improved']} iyileşti, {questions['answer']['regressed']} geriledi",
        "",
    ]
    for title, key in (("Gerileyen sorular", "regressed"), ("İyileşen sorular", "improved")):
        items = questions[key]
        lines += [f"### {title} ({len(items)})", ""]
        if not items:
            lines += ["Yok.", ""]
            continue
        lines += table(
            ["#", "Tür", "Sıra (taban → aday)", "Doğru (taban → aday)", "Soru"],
            [
                [
                    q["position"],
                    TYPE_LABELS.get(q["question_type"], q["question_type"] or "–"),
                    f"{q['base']['rank'] or 'yok'} → {q['candidate']['rank'] or 'yok'}",
                    f"{_yn(q['base']['correct'])} → {_yn(q['candidate']['correct'])}",
                    q["question"],
                ]
                for q in items
            ],
        )
        lines.append("")
    return "\n".join(lines)


def _yn(value: bool | None) -> str:
    return {True: "evet", False: "hayır", None: "–"}[value]
