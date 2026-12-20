"""Construction de la couche Gold (Delta Lake) à partir des sorties ML du Membre 2.

Lit les 3 tables produites par le Membre 2 :
  - `machine-learning/lakehouse/ml/social_posts_scored`
  - `machine-learning/lakehouse/ml/trending_keywords`
  - `machine-learning/lakehouse/ml/sentiment_anomalies`
Et optionnellement les tables Silver/Quarantaine du Membre 1 pour la santé du pipeline.

Produit 6 tables Gold prêtes pour la BI (Superset), le Monitoring (Grafana/Prometheus)
et le reporting exécutif :
  1. `gold_sentiment_daily`    — KPIs journaliers par source et langue
  2. `gold_sentiment_hourly`   — Séries horaires par source
  3. `gold_source_performance` — Comparatif consolidé par plateforme
  4. `gold_trending_topics`    — Tendances enrichies (polarité dominante, ratios)
  5. `gold_anomaly_alerts`     — Alertes anomalies enrichies avec action recommandée
  6. `gold_pipeline_health`    — Snapshot santé, couverture ML et qualité lakehouse
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from config.gold_config import GoldConfig, get_config
from config.logging_config import get_logger
from config.spark_session import create_spark_session

logger = get_logger(__name__)

RECOMMENDED_ACTIONS: dict[str, str] = {
    "critical": "Escalade immédiate : analyser les termes négatifs dominants et déclencher une cellule de veille crise.",
    "warning": "Surveillance renforcée : vérifier les sources concernées et l'évolution sur la prochaine fenêtre.",
    "normal": "Aucune action requise : distribution des sentiments dans la norme statistique.",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_date_str(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, date):
        return value.isoformat()
    raw = str(value).strip()
    if len(raw) >= 10:
        return raw[:10]
    return raw or "unknown"


def _to_hour_str(created_at: Any, created_date: Any = None) -> str:
    if isinstance(created_at, datetime):
        return created_at.strftime("%Y-%m-%d %H:00:00")
    if created_at is not None:
        raw = str(created_at).strip().replace("T", " ")
        if len(raw) >= 13:
            return f"{raw[:13]}:00:00"
    d = _to_date_str(created_date)
    return f"{d} 00:00:00" if d != "unknown" else "unknown"


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _polarity_from_row(row: dict[str, Any]) -> float:
    if row.get("sentiment_polarity") is not None and row.get("sentiment_polarity") != "":
        return _safe_float(row["sentiment_polarity"], 0.0)
    sent = str(row.get("sentiment", "neutral")).lower()
    if sent == "positive":
        return 1.0
    if sent == "negative":
        return -1.0
    return 0.0


# ---------------------------------------------------------------------------
# Fonctions d'agrégation en Python pur (déterministes & testables sans Spark)
# ---------------------------------------------------------------------------


def compute_daily_sentiment(
    scored_rows: Sequence[dict[str, Any]],
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Agrège les posts scorés par (`created_date`, `source`, `language`)."""
    ts = computed_at or _utc_now_iso()
    buckets: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "pos": 0,
            "neu": 0,
            "neg": 0,
            "polarity_sum": 0.0,
            "conf_sum": 0.0,
            "likes_sum": 0,
            "comments_sum": 0,
        }
    )

    for row in scored_rows:
        d = _to_date_str(row.get("created_date") or row.get("created_at"))
        source = str(row.get("source") or "unknown").lower()
        language = str(row.get("language") or "unknown").lower()
        sentiment = str(row.get("sentiment") or "neutral").lower()

        b = buckets[(d, source, language)]
        b["total"] += 1
        if sentiment == "positive":
            b["pos"] += 1
        elif sentiment == "negative":
            b["neg"] += 1
        else:
            b["neu"] += 1
        b["polarity_sum"] += _polarity_from_row(row)
        b["conf_sum"] += _safe_float(row.get("confidence"), 0.0)
        b["likes_sum"] += max(0, _safe_int(row.get("likes_count"), 0))
        b["comments_sum"] += max(0, _safe_int(row.get("comments_count"), 0))

    results: list[dict[str, Any]] = []
    for (d, source, language), b in sorted(buckets.items()):
        total = b["total"]
        pos_pct = round(100.0 * b["pos"] / total, 2)
        neu_pct = round(100.0 * b["neu"] / total, 2)
        neg_pct = round(100.0 * b["neg"] / total, 2)
        nss = round(100.0 * (b["pos"] - b["neg"]) / total, 2)
        engagement = round((b["likes_sum"] + b["comments_sum"]) / total, 2)

        results.append(
            {
                "created_date": d,
                "source": source,
                "language": language,
                "total_posts": total,
                "positive_count": b["pos"],
                "neutral_count": b["neu"],
                "negative_count": b["neg"],
                "positive_pct": pos_pct,
                "neutral_pct": neu_pct,
                "negative_pct": neg_pct,
                "net_sentiment_score": nss,
                "avg_polarity": round(b["polarity_sum"] / total, 4),
                "avg_confidence": round(b["conf_sum"] / total, 4),
                "total_likes": b["likes_sum"],
                "total_comments": b["comments_sum"],
                "avg_engagement": engagement,
                "computed_at": ts,
            }
        )
    return results


def compute_hourly_sentiment(
    scored_rows: Sequence[dict[str, Any]],
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Agrège les posts scorés par fenêtre horaire (`event_hour`, `source`)."""
    ts = computed_at or _utc_now_iso()
    buckets: dict[tuple[str, str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "pos": 0,
            "neu": 0,
            "neg": 0,
            "polarity_sum": 0.0,
            "conf_sum": 0.0,
        }
    )

    for row in scored_rows:
        hour_key = _to_hour_str(row.get("created_at"), row.get("created_date"))
        d = _to_date_str(row.get("created_date") or row.get("created_at"))
        source = str(row.get("source") or "unknown").lower()
        sentiment = str(row.get("sentiment") or "neutral").lower()

        b = buckets[(hour_key, d, source)]
        b["total"] += 1
        if sentiment == "positive":
            b["pos"] += 1
        elif sentiment == "negative":
            b["neg"] += 1
        else:
            b["neu"] += 1
        b["polarity_sum"] += _polarity_from_row(row)
        b["conf_sum"] += _safe_float(row.get("confidence"), 0.0)

    results: list[dict[str, Any]] = []
    for (hour_key, d, source), b in sorted(buckets.items()):
        total = b["total"]
        results.append(
            {
                "event_hour": hour_key,
                "created_date": d,
                "source": source,
                "total_posts": total,
                "positive_count": b["pos"],
                "neutral_count": b["neu"],
                "negative_count": b["neg"],
                "negative_ratio": round(b["neg"] / total, 4),
                "avg_polarity": round(b["polarity_sum"] / total, 4),
                "avg_confidence": round(b["conf_sum"] / total, 4),
                "computed_at": ts,
            }
        )
    return results


def compute_source_performance(
    scored_rows: Sequence[dict[str, Any]],
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Compare la performance et la tonalité de chaque plateforme sociale."""
    ts = computed_at or _utc_now_iso()
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "authors": set(),
            "pos": 0,
            "neu": 0,
            "neg": 0,
            "polarity_sum": 0.0,
            "conf_sum": 0.0,
            "likes_sum": 0,
            "comments_sum": 0,
            "len_sum": 0,
        }
    )

    for row in scored_rows:
        source = str(row.get("source") or "unknown").lower()
        sentiment = str(row.get("sentiment") or "neutral").lower()
        b = buckets[source]
        b["total"] += 1
        author = row.get("author_id")
        if author:
            b["authors"].add(str(author))
        if sentiment == "positive":
            b["pos"] += 1
        elif sentiment == "negative":
            b["neg"] += 1
        else:
            b["neu"] += 1
        b["polarity_sum"] += _polarity_from_row(row)
        b["conf_sum"] += _safe_float(row.get("confidence"), 0.0)
        b["likes_sum"] += max(0, _safe_int(row.get("likes_count"), 0))
        b["comments_sum"] += max(0, _safe_int(row.get("comments_count"), 0))
        text_len = row.get("text_length")
        if text_len is None:
            text_len = len(str(row.get("text") or ""))
        b["len_sum"] += max(0, _safe_int(text_len, 0))

    results: list[dict[str, Any]] = []
    for source, b in sorted(buckets.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
        total = b["total"]
        results.append(
            {
                "source": source,
                "total_posts": total,
                "unique_authors": len(b["authors"]),
                "positive_count": b["pos"],
                "neutral_count": b["neu"],
                "negative_count": b["neg"],
                "positive_pct": round(100.0 * b["pos"] / total, 2),
                "neutral_pct": round(100.0 * b["neu"] / total, 2),
                "negative_pct": round(100.0 * b["neg"] / total, 2),
                "net_sentiment_score": round(100.0 * (b["pos"] - b["neg"]) / total, 2),
                "avg_polarity": round(b["polarity_sum"] / total, 4),
                "avg_confidence": round(b["conf_sum"] / total, 4),
                "total_likes": b["likes_sum"],
                "total_comments": b["comments_sum"],
                "avg_text_length": round(b["len_sum"] / total, 2),
                "computed_at": ts,
            }
        )
    return results


def enrich_trending_topics(
    trends_rows: Sequence[dict[str, Any]],
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Enrichit `trending_keywords` avec la tonalité dominante et les ratios BI."""
    ts = computed_at or _utc_now_iso()
    results: list[dict[str, Any]] = []

    for row in trends_rows:
        mentions = max(1, _safe_int(row.get("mention_count"), 0))
        pos = _safe_int(row.get("positive_count"), 0)
        neu = _safe_int(row.get("neutral_count"), 0)
        neg = _safe_int(row.get("negative_count"), 0)
        avg_score = _safe_float(row.get("avg_sentiment_score"), 0.0)

        if pos >= neg and pos >= neu and avg_score > 0.1:
            dominant = "positive"
        elif neg >= pos and neg >= neu and avg_score < -0.1:
            dominant = "negative"
        else:
            dominant = "neutral"

        results.append(
            {
                "created_date": _to_date_str(row.get("created_date")),
                "source": str(row.get("source") or "unknown").lower(),
                "language": str(row.get("language") or "unknown").lower(),
                "term_type": str(row.get("term_type") or "keyword").lower(),
                "term": str(row.get("term") or ""),
                "mention_count": mentions,
                "positive_count": pos,
                "neutral_count": neu,
                "negative_count": neg,
                "positive_ratio": round(pos / mentions, 4),
                "negative_ratio": round(neg / mentions, 4),
                "avg_sentiment_score": round(avg_score, 4),
                "dominant_sentiment": dominant,
                "rank": _safe_int(row.get("rank"), 1),
                "computed_at": ts,
            }
        )

    results.sort(key=lambda r: (r["created_date"], r["term_type"], r["rank"], -r["mention_count"]))
    return results


def enrich_anomaly_alerts(
    anomaly_rows: Sequence[dict[str, Any]],
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Enrichit `sentiment_anomalies` avec un identifiant d'alerte stable et une recommandation."""
    ts = computed_at or _utc_now_iso()
    results: list[dict[str, Any]] = []

    for row in anomaly_rows:
        window_key = str(row.get("window_key") or "unknown")
        granularity = str(row.get("window_granularity") or "day")
        severity = str(row.get("severity") or "normal").lower()
        is_anomaly = bool(row.get("is_anomaly", False))
        if isinstance(row.get("is_anomaly"), str):
            is_anomaly = row["is_anomaly"].strip().lower() in {"true", "1", "yes"}

        alert_seed = f"{granularity}:{window_key}"
        alert_id = "alert_" + hashlib.sha1(alert_seed.encode("utf-8")).hexdigest()[:12]

        results.append(
            {
                "alert_id": alert_id,
                "window_key": window_key,
                "window_granularity": granularity,
                "total_posts": _safe_int(row.get("total_posts"), 0),
                "negative_count": _safe_int(row.get("negative_count"), 0),
                "neutral_count": _safe_int(row.get("neutral_count"), 0),
                "positive_count": _safe_int(row.get("positive_count"), 0),
                "negative_ratio": round(_safe_float(row.get("negative_ratio"), 0.0), 4),
                "baseline_mean": round(_safe_float(row.get("baseline_mean"), 0.0), 4),
                "baseline_std": round(_safe_float(row.get("baseline_std"), 0.0), 4),
                "z_score": round(_safe_float(row.get("z_score"), 0.0), 4),
                "is_anomaly": is_anomaly,
                "severity": severity,
                "top_negative_terms": str(row.get("top_negative_terms") or ""),
                "recommended_action": RECOMMENDED_ACTIONS.get(
                    severity, RECOMMENDED_ACTIONS["normal"]
                ),
                "detected_at": str(row.get("detected_at") or ts),
                "computed_at": ts,
            }
        )

    results.sort(key=lambda r: (not r["is_anomaly"], -r["z_score"], r["window_key"]))
    return results


def compute_pipeline_health(
    scored_rows: Sequence[dict[str, Any]],
    anomaly_alerts: Sequence[dict[str, Any]],
    silver_count: int | None = None,
    quarantine_count: int = 0,
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Construit un snapshot synthétique de santé du pipeline (qualité + ML + alertes)."""
    ts = computed_at or _utc_now_iso()
    scored_total = len(scored_rows)
    resolved_silver = silver_count if silver_count is not None else scored_total
    total_ingested_silver_scope = resolved_silver + max(0, quarantine_count)

    ml_coverage = round(scored_total / resolved_silver, 4) if resolved_silver > 0 else 0.0
    quarantine_ratio = (
        round(quarantine_count / total_ingested_silver_scope, 4)
        if total_ingested_silver_scope > 0
        else 0.0
    )

    pos = sum(1 for r in scored_rows if str(r.get("sentiment", "")).lower() == "positive")
    neu = sum(1 for r in scored_rows if str(r.get("sentiment", "")).lower() == "neutral")
    neg = sum(1 for r in scored_rows if str(r.get("sentiment", "")).lower() == "negative")
    avg_conf = (
        round(sum(_safe_float(r.get("confidence"), 0.0) for r in scored_rows) / scored_total, 4)
        if scored_total > 0
        else 0.0
    )
    net_sentiment = round(100.0 * (pos - neg) / scored_total, 2) if scored_total > 0 else 0.0

    critical_count = sum(1 for a in anomaly_alerts if a.get("severity") == "critical")
    warning_count = sum(1 for a in anomaly_alerts if a.get("severity") == "warning")

    model_name = "unknown"
    model_version = "unknown"
    latest_post_date = "unknown"
    if scored_rows:
        model_name = str(scored_rows[0].get("model_name") or "unknown")
        model_version = str(scored_rows[0].get("model_version") or "unknown")
        dates = [
            _to_date_str(r.get("created_date") or r.get("created_at"))
            for r in scored_rows
            if r.get("created_date") or r.get("created_at")
        ]
        if dates:
            latest_post_date = max(dates)

    if critical_count > 0 or quarantine_ratio > 0.25:
        status = "degraded"
    elif warning_count > 0 or (resolved_silver > 0 and ml_coverage < 0.90):
        status = "warning"
    else:
        status = "healthy"

    return [
        {
            "snapshot_id": ts,
            "pipeline_status": status,
            "silver_posts_count": resolved_silver,
            "quarantine_posts_count": max(0, quarantine_count),
            "quarantine_ratio": quarantine_ratio,
            "scored_posts_count": scored_total,
            "ml_coverage_ratio": ml_coverage,
            "positive_posts_count": pos,
            "neutral_posts_count": neu,
            "negative_posts_count": neg,
            "global_net_sentiment_score": net_sentiment,
            "global_avg_confidence": avg_conf,
            "critical_anomalies_count": critical_count,
            "warning_anomalies_count": warning_count,
            "active_model_name": model_name,
            "active_model_version": model_version,
            "latest_post_date": latest_post_date,
            "computed_at": ts,
        }
    ]


def build_all_gold_datasets_in_memory(
    scored_rows: Sequence[dict[str, Any]],
    trends_rows: Sequence[dict[str, Any]] = (),
    anomaly_rows: Sequence[dict[str, Any]] = (),
    silver_count: int | None = None,
    quarantine_count: int = 0,
    computed_at: str | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Calcule les 6 datasets Gold en mémoire (utilisable en tests et mode léger)."""
    ts = computed_at or _utc_now_iso()
    daily = compute_daily_sentiment(scored_rows, computed_at=ts)
    hourly = compute_hourly_sentiment(scored_rows, computed_at=ts)
    sources = compute_source_performance(scored_rows, computed_at=ts)
    topics = enrich_trending_topics(trends_rows, computed_at=ts)
    alerts = enrich_anomaly_alerts(anomaly_rows, computed_at=ts)
    health = compute_pipeline_health(
        scored_rows=scored_rows,
        anomaly_alerts=alerts,
        silver_count=silver_count,
        quarantine_count=quarantine_count,
        computed_at=ts,
    )
    return {
        "gold_sentiment_daily": daily,
        "gold_sentiment_hourly": hourly,
        "gold_source_performance": sources,
        "gold_trending_topics": topics,
        "gold_anomaly_alerts": alerts,
        "gold_pipeline_health": health,
    }


# ---------------------------------------------------------------------------
# Exécution Spark + Delta Lake (production Big Data)
# ---------------------------------------------------------------------------


def _read_spark_table_if_exists(spark, path: str, fmt: str):
    p = Path(path)
    if not p.exists():
        return None
    try:
        if fmt == "delta":
            return spark.read.format("delta").load(str(p))
        if fmt == "parquet":
            return spark.read.parquet(str(p))
        return spark.read.option("header", "true").csv(str(p))
    except Exception as exc:  # pragma: no cover - dépend des fichiers runtime
        logger.warning("Lecture table optionnelle ignorée", extra={"path": path, "error": str(exc)})
        return None


def _write_spark_table(spark, rows: list[dict[str, Any]], schema, output_path: str, fmt: str, partition_col: str | None = None) -> int:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df = spark.createDataFrame(rows, schema=schema)
    writer = df.write.mode("overwrite")
    if fmt == "delta":
        writer = writer.format("delta").option("overwriteSchema", "true")
        if partition_col and partition_col in df.columns and rows:
            writer = writer.partitionBy(partition_col)
        writer.save(str(target))
    elif fmt == "parquet":
        if partition_col and partition_col in df.columns and rows:
            writer = writer.partitionBy(partition_col)
        writer.parquet(str(target))
    else:
        df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(target))
    return len(rows)


def _gold_schemas():
    from pyspark.sql import types as T

    return {
        "gold_sentiment_daily": T.StructType(
            [
                T.StructField("created_date", T.StringType(), False),
                T.StructField("source", T.StringType(), False),
                T.StructField("language", T.StringType(), False),
                T.StructField("total_posts", T.IntegerType(), False),
                T.StructField("positive_count", T.IntegerType(), False),
                T.StructField("neutral_count", T.IntegerType(), False),
                T.StructField("negative_count", T.IntegerType(), False),
                T.StructField("positive_pct", T.DoubleType(), False),
                T.StructField("neutral_pct", T.DoubleType(), False),
                T.StructField("negative_pct", T.DoubleType(), False),
                T.StructField("net_sentiment_score", T.DoubleType(), False),
                T.StructField("avg_polarity", T.DoubleType(), False),
                T.StructField("avg_confidence", T.DoubleType(), False),
                T.StructField("total_likes", T.IntegerType(), False),
                T.StructField("total_comments", T.IntegerType(), False),
                T.StructField("avg_engagement", T.DoubleType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
        "gold_sentiment_hourly": T.StructType(
            [
                T.StructField("event_hour", T.StringType(), False),
                T.StructField("created_date", T.StringType(), False),
                T.StructField("source", T.StringType(), False),
                T.StructField("total_posts", T.IntegerType(), False),
                T.StructField("positive_count", T.IntegerType(), False),
                T.StructField("neutral_count", T.IntegerType(), False),
                T.StructField("negative_count", T.IntegerType(), False),
                T.StructField("negative_ratio", T.DoubleType(), False),
                T.StructField("avg_polarity", T.DoubleType(), False),
                T.StructField("avg_confidence", T.DoubleType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
        "gold_source_performance": T.StructType(
            [
                T.StructField("source", T.StringType(), False),
                T.StructField("total_posts", T.IntegerType(), False),
                T.StructField("unique_authors", T.IntegerType(), False),
                T.StructField("positive_count", T.IntegerType(), False),
                T.StructField("neutral_count", T.IntegerType(), False),
                T.StructField("negative_count", T.IntegerType(), False),
                T.StructField("positive_pct", T.DoubleType(), False),
                T.StructField("neutral_pct", T.DoubleType(), False),
                T.StructField("negative_pct", T.DoubleType(), False),
                T.StructField("net_sentiment_score", T.DoubleType(), False),
                T.StructField("avg_polarity", T.DoubleType(), False),
                T.StructField("avg_confidence", T.DoubleType(), False),
                T.StructField("total_likes", T.IntegerType(), False),
                T.StructField("total_comments", T.IntegerType(), False),
                T.StructField("avg_text_length", T.DoubleType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
        "gold_trending_topics": T.StructType(
            [
                T.StructField("created_date", T.StringType(), False),
                T.StructField("source", T.StringType(), False),
                T.StructField("language", T.StringType(), False),
                T.StructField("term_type", T.StringType(), False),
                T.StructField("term", T.StringType(), False),
                T.StructField("mention_count", T.IntegerType(), False),
                T.StructField("positive_count", T.IntegerType(), False),
                T.StructField("neutral_count", T.IntegerType(), False),
                T.StructField("negative_count", T.IntegerType(), False),
                T.StructField("positive_ratio", T.DoubleType(), False),
                T.StructField("negative_ratio", T.DoubleType(), False),
                T.StructField("avg_sentiment_score", T.DoubleType(), False),
                T.StructField("dominant_sentiment", T.StringType(), False),
                T.StructField("rank", T.IntegerType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
        "gold_anomaly_alerts": T.StructType(
            [
                T.StructField("alert_id", T.StringType(), False),
                T.StructField("window_key", T.StringType(), False),
                T.StructField("window_granularity", T.StringType(), False),
                T.StructField("total_posts", T.IntegerType(), False),
                T.StructField("negative_count", T.IntegerType(), False),
                T.StructField("neutral_count", T.IntegerType(), False),
                T.StructField("positive_count", T.IntegerType(), False),
                T.StructField("negative_ratio", T.DoubleType(), False),
                T.StructField("baseline_mean", T.DoubleType(), False),
                T.StructField("baseline_std", T.DoubleType(), False),
                T.StructField("z_score", T.DoubleType(), False),
                T.StructField("is_anomaly", T.BooleanType(), False),
                T.StructField("severity", T.StringType(), False),
                T.StructField("top_negative_terms", T.StringType(), True),
                T.StructField("recommended_action", T.StringType(), False),
                T.StructField("detected_at", T.StringType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
        "gold_pipeline_health": T.StructType(
            [
                T.StructField("snapshot_id", T.StringType(), False),
                T.StructField("pipeline_status", T.StringType(), False),
                T.StructField("silver_posts_count", T.IntegerType(), False),
                T.StructField("quarantine_posts_count", T.IntegerType(), False),
                T.StructField("quarantine_ratio", T.DoubleType(), False),
                T.StructField("scored_posts_count", T.IntegerType(), False),
                T.StructField("ml_coverage_ratio", T.DoubleType(), False),
                T.StructField("positive_posts_count", T.IntegerType(), False),
                T.StructField("neutral_posts_count", T.IntegerType(), False),
                T.StructField("negative_posts_count", T.IntegerType(), False),
                T.StructField("global_net_sentiment_score", T.DoubleType(), False),
                T.StructField("global_avg_confidence", T.DoubleType(), False),
                T.StructField("critical_anomalies_count", T.IntegerType(), False),
                T.StructField("warning_anomalies_count", T.IntegerType(), False),
                T.StructField("active_model_name", T.StringType(), False),
                T.StructField("active_model_version", T.StringType(), False),
                T.StructField("latest_post_date", T.StringType(), False),
                T.StructField("computed_at", T.StringType(), False),
            ]
        ),
    }


def save_metrics_snapshot(
    gold_datasets: dict[str, list[dict[str, Any]]],
    snapshot_path: str | Path,
) -> Path:
    """Sauvegarde un snapshot JSON compact pour l'exportateur Prometheus/Grafana."""
    out = Path(snapshot_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": _utc_now_iso(),
        "pipeline_health": (gold_datasets.get("gold_pipeline_health") or [{}])[0],
        "source_performance": gold_datasets.get("gold_source_performance", []),
        "anomaly_alerts": gold_datasets.get("gold_anomaly_alerts", []),
        "top_topics": gold_datasets.get("gold_trending_topics", [])[:25],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return out


def build_gold_tables_spark(
    config: GoldConfig,
    input_format: str = "delta",
    output_format: str = "delta",
) -> dict[str, Any]:
    """Exécute la construction complète de la couche Gold sous Spark + Delta Lake."""
    use_delta = input_format == "delta" or output_format == "delta"
    spark = create_spark_session(config=config, enable_delta=use_delta)

    scored_df = _read_spark_table_if_exists(spark, config.scored_input_path, input_format)
    if scored_df is None:
        raise FileNotFoundError(
            f"Table ML introuvable : {config.scored_input_path}. "
            "Exécutez d'abord le pipeline Membre 2 (models/predict.py)."
        )

    trends_df = _read_spark_table_if_exists(spark, config.trends_input_path, input_format)
    anomalies_df = _read_spark_table_if_exists(spark, config.anomalies_input_path, input_format)
    silver_df = _read_spark_table_if_exists(spark, config.silver_input_path, input_format)
    quarantine_df = _read_spark_table_if_exists(spark, config.quarantine_input_path, input_format)

    scored_cols = [
        c
        for c in (
            "post_id",
            "source",
            "author_id",
            "language",
            "created_date",
            "created_at",
            "text_length",
            "likes_count",
            "comments_count",
            "sentiment",
            "sentiment_polarity",
            "confidence",
            "model_name",
            "model_version",
        )
        if c in scored_df.columns
    ]
    scored_rows = [r.asDict() for r in scored_df.select(*scored_cols).collect()]
    trends_rows = [r.asDict() for r in trends_df.collect()] if trends_df is not None else []
    anomaly_rows = [r.asDict() for r in anomalies_df.collect()] if anomalies_df is not None else []
    silver_count = silver_df.count() if silver_df is not None else len(scored_rows)
    quarantine_count = quarantine_df.count() if quarantine_df is not None else 0

    gold_datasets = build_all_gold_datasets_in_memory(
        scored_rows=scored_rows,
        trends_rows=trends_rows,
        anomaly_rows=anomaly_rows,
        silver_count=silver_count,
        quarantine_count=quarantine_count,
    )

    schemas = _gold_schemas()
    partition_map: dict[str, str | None] = {
        "gold_sentiment_daily": "created_date",
        "gold_sentiment_hourly": "created_date",
        "gold_source_performance": None,
        "gold_trending_topics": "created_date",
        "gold_anomaly_alerts": None,
        "gold_pipeline_health": None,
    }

    written_counts: dict[str, int] = {}
    for table_name, rows in gold_datasets.items():
        out_path = config.gold_table_path(table_name)
        written_counts[table_name] = _write_spark_table(
            spark=spark,
            rows=rows,
            schema=schemas[table_name],
            output_path=out_path,
            fmt=output_format,
            partition_col=partition_map[table_name],
        )

    snapshot_file = save_metrics_snapshot(gold_datasets, config.metrics_snapshot_path)

    summary = {
        "gold_base_path": config.gold_base_path,
        "output_format": output_format,
        "tables": written_counts,
        "pipeline_status": gold_datasets["gold_pipeline_health"][0]["pipeline_status"],
        "metrics_snapshot": str(snapshot_file),
    }
    logger.info("Couche Gold construite avec succès", extra=summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construit les 6 tables analytiques Gold (Membre 3).")
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    summary = build_gold_tables_spark(
        config=cfg,
        input_format=args.input_format,
        output_format=args.output_format,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
