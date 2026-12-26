"""İstatistikler: sayılar, günlük soru sayısı, aşama gecikmeleri, model kullanımı, geri bildirim oranı,
en çok kaynak gösterilen belgeler ve "bulunamadı" oranı. Kaynak: `traces`, `messages`, `feedback`."""

from fastapi import APIRouter, Query

from .. import db
from ..llm import ollama

router = APIRouter(prefix="/api/stats", tags=["istatistik"])

# İz yeniden çalıştırmaları (replay) kullanıcı sorusu değildir; kullanım istatistiklerine katılmaz.
_REAL = "NOT (t.extra ? 'replay_of')"
_PERIOD = "t.created_at >= now() - make_interval(days => %(days)s)"


def ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


@router.get("")
async def stats(days: int = Query(default=30, ge=1, le=365), top: int = Query(default=10, ge=1, le=50)):
    """`days`: günlük dağılım, gecikme, model, geri bildirim ve belge istatistiklerinin kapsadığı gün sayısı.
    `counts` her zaman tüm veriyi sayar."""
    params = {"days": days, "top": top}

    counts = await db.fetch_one(
        """
        SELECT (SELECT count(*) FROM documents) AS documents,
               (SELECT count(*) FROM documents WHERE status = 'ready') AS documents_ready,
               (SELECT count(*) FROM chunks) AS chunks,
               (SELECT count(*) FROM conversations) AS conversations,
               (SELECT count(*) FROM conversations WHERE archived) AS conversations_archived,
               (SELECT count(*) FROM messages) AS messages,
               (SELECT count(*) FROM messages WHERE role = 'user') AS user_messages,
               (SELECT count(*) FROM messages WHERE role = 'assistant') AS assistant_messages,
               (SELECT count(*) FROM traces) AS traces,
               (SELECT count(*) FROM feedback) AS feedback
        """
    )

    per_day = await db.fetch_all(
        f"""
        SELECT to_char(d.day, 'YYYY-MM-DD') AS date,
               count(t.id) AS questions,
               count(t.id) FILTER (WHERE t.error IS NOT NULL) AS errors
        FROM generate_series(current_date - (%(days)s - 1), current_date, interval '1 day') AS d(day)
        LEFT JOIN traces t ON t.created_at::date = d.day::date AND {_REAL}
        GROUP BY d.day ORDER BY d.day
        """,
        params,
    )

    # Aşama adları izdeki anahtarlardan gelir; yeni bir aşama (ör. rerank_ms) kendiliğinden görünür.
    latency_rows = await db.fetch_all(
        f"""
        SELECT e.key,
               count(*) AS count,
               round(percentile_cont(0.5) WITHIN GROUP (ORDER BY e.value::float8)::numeric, 1)::float8 AS p50,
               round(percentile_cont(0.95) WITHIN GROUP (ORDER BY e.value::float8)::numeric, 1)::float8 AS p95,
               round(avg(e.value::float8)::numeric, 1)::float8 AS avg
        FROM traces t, jsonb_each_text(t.timings) AS e(key, value)
        WHERE {_PERIOD} AND {_REAL} AND t.error IS NULL AND e.key LIKE '%%\\_ms'
        GROUP BY e.key ORDER BY e.key
        """,
        params,
    )
    latency = {
        row["key"].removesuffix("_ms"): {k: row[k] for k in ("p50", "p95", "avg", "count")} for row in latency_rows
    }

    models = await db.fetch_all(
        f"""
        SELECT t.model,
               count(*) AS requests,
               count(*) FILTER (WHERE t.error IS NOT NULL) AS errors,
               round(percentile_cont(0.5) WITHIN GROUP (ORDER BY (t.timings->>'total_ms')::float8)::numeric, 1)::float8
                   AS p50_total_ms,
               round(percentile_cont(0.95) WITHIN GROUP (ORDER BY (t.timings->>'total_ms')::float8)::numeric, 1)::float8
                   AS p95_total_ms,
               coalesce(sum((t.extra->'generation'->'usage'->>'completion_tokens')::bigint), 0) AS completion_tokens,
               coalesce(sum((t.extra->'generation'->'usage'->>'prompt_tokens')::bigint), 0) AS prompt_tokens,
               max(t.created_at) AS last_used_at
        FROM traces t
        WHERE {_PERIOD} AND {_REAL}
        GROUP BY t.model ORDER BY requests DESC, t.model
        """,
        params,
    )

    answers = await db.fetch_one(
        f"""
        SELECT count(*) AS total,
               count(*) FILTER (WHERE t.error IS NULL) AS answered,
               count(*) FILTER (WHERE t.error IS NOT NULL) AS errors,
               count(*) FILTER (WHERE (t.extra->'generation'->>'no_answer')::boolean) AS no_answer,
               count(*) FILTER (WHERE t.extra->'generation'->>'llm_skipped' IS NOT NULL) AS llm_skipped,
               count(*) FILTER (WHERE t.extra->'generation'->>'interrupted' IS NOT NULL) AS interrupted,
               count(*) FILTER (WHERE jsonb_array_length(coalesce(t.extra->'generation'->'warnings', '[]')) > 0)
                   AS with_warnings,
               count(*) FILTER (
                   WHERE jsonb_array_length(coalesce(t.extra->'generation'->'invalid_citations', '[]')) > 0
               ) AS with_invalid_citations,
               count(*) FILTER (WHERE t.extra ? 'generation') AS checked
        FROM traces t WHERE {_PERIOD} AND {_REAL}
        """,
        params,
    )

    feedback = await db.fetch_one(
        """
        SELECT count(*) FILTER (WHERE f.rating > 0) AS up,
               count(*) FILTER (WHERE f.rating < 0) AS down,
               (SELECT count(*) FROM messages m
                 WHERE m.role = 'assistant' AND m.created_at >= now() - make_interval(days => %(days)s)) AS answers
        FROM feedback f WHERE f.created_at >= now() - make_interval(days => %(days)s)
        """,
        params,
    )
    reasons = await db.fetch_all(
        "SELECT coalesce(reason, 'unspecified') AS reason, count(*) AS count FROM feedback "
        "WHERE rating < 0 AND created_at >= now() - make_interval(days => %(days)s) GROUP BY 1 ORDER BY 2 DESC",
        params,
    )
    rated = feedback["up"] + feedback["down"]

    # citations: cevapta gerçekten atıf yapılan ([n]) kaynak sayısı; retrieved: modele verilen parça sayısı.
    # Kaynak doğrulamadan önce kaydedilmiş eski mesajlarda `used` alanı yoktur ve atıf sayılmaz.
    top_documents = await db.fetch_all(
        """
        SELECT s->>'document_id' AS document_id,
               max(s->>'filename') AS filename,
               count(*) FILTER (WHERE (s->>'used')::boolean) AS citations,
               count(*) AS retrieved,
               count(DISTINCT m.id) FILTER (WHERE (s->>'used')::boolean) AS answers
        FROM messages m, jsonb_array_elements(m.sources) AS s
        WHERE m.role = 'assistant' AND m.created_at >= now() - make_interval(days => %(days)s)
        GROUP BY 1 ORDER BY citations DESC, retrieved DESC, filename LIMIT %(top)s
        """,
        params,
    )

    return {
        "period_days": days,
        "counts": counts,
        "questions_per_day": per_day,
        "latency_ms": latency,
        "models": models,
        "answers": {
            **answers,
            "error_rate": ratio(answers["errors"], answers["total"]),
            "interrupted_rate": ratio(answers["interrupted"], answers["total"]),
        },
        # "Bulunamadı": LLM çağrılmadan verilen hazır cevap ya da modelin kaynak göstermeden
        # "bu bilgi belgelerde yok" demesi (kalıp eşleşmesiyle saptanır; yaklaşık değerdir).
        "no_answer": {
            "count": answers["no_answer"],
            "answered": answers["answered"],
            "rate": ratio(answers["no_answer"], answers["answered"]),
        },
        "feedback": {
            "up": feedback["up"],
            "down": feedback["down"],
            "rated": rated,
            "answers": feedback["answers"],
            # Geri bildirim verilen cevapların oranı ve verilenler içinde beğeni oranı.
            "rate": ratio(rated, feedback["answers"]),
            "satisfaction": ratio(feedback["up"], rated),
            "down_reasons": reasons,
        },
        "top_documents": top_documents,
        "generation_queue": ollama.limiter.snapshot(),
    }
