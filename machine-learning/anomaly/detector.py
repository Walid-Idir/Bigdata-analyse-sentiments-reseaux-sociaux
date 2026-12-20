"""Détection d'anomalies : repère les pics inhabituels de commentaires négatifs.

Méthode :
- Agrégation par fenêtre temporelle (`day` ou `hour`) du volume et du ratio négatif.
- Calcul du **Z-score** du ratio négatif par rapport à la baseline historique
  (moyenne et écart-type calculés sur les autres fenêtres — *leave-one-out* — afin
  qu'un pic extrême ne gonfle pas artificiellement sa propre baseline sur des petits historiques).
- Classification de sévérité : `normal` | `warning` | `critical`.
- Extraction des `top_negative_terms` associés à la fenêtre pour expliquer l'alerte au métier.

Sortie : `lakehouse/ml/sentiment_anomalies` (Delta Lake)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable

from config.logging_config import get_logger
from config.ml_config import MLConfig, get_config
from config.spark_session import create_spark_session
from nlp.trends import top_terms_from_texts

logger = get_logger(__name__)


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)


def detect_anomalies_from_posts(
    scored_rows: Iterable[dict[str, Any]],
    window: str = "day",
    zscore_warning: float = 1.8,
    zscore_critical: float = 2.5,
    min_negative_ratio: float = 0.40,
    min_posts: int = 5,
    top_terms_n: int = 5,
) -> list[dict[str, Any]]:
    """Détecte les fenêtres présentant un pic anormal de sentiments négatifs."""
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total_posts": 0,
            "negative_count": 0,
            "neutral_count": 0,
            "positive_count": 0,
            "negative_texts": [],
        }
    )

    for row in scored_rows:
        if window == "hour":
            raw_ts = str(row.get("created_at", row.get("created_date", "unknown")))
            bucket_key = raw_ts[:13] + ":00:00Z" if len(raw_ts) >= 13 else raw_ts
        else:
            bucket_key = str(row.get("created_date") or str(row.get("created_at", "unknown"))[:10])

        sentiment = str(row.get("sentiment", "neutral")).lower()
        b = buckets[bucket_key]
        b["total_posts"] += 1
        if sentiment == "negative":
            b["negative_count"] += 1
            b["negative_texts"].append(str(row.get("text", "")))
        elif sentiment == "positive":
            b["positive_count"] += 1
        else:
            b["neutral_count"] += 1

    ordered_keys = sorted(buckets.keys())
    ratios = {
        k: buckets[k]["negative_count"] / max(1, buckets[k]["total_posts"])
        for k in ordered_keys
    }

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    results: list[dict[str, Any]] = []

    for key in ordered_keys:
        b = buckets[key]
        total = b["total_posts"]
        neg_ratio = ratios[key]

        # Baseline leave-one-out pour éviter qu'un pic massif masque sa propre anomalie
        other_ratios = [ratios[ok] for ok in ordered_keys if ok != key]
        baseline_mean, baseline_std = _mean_std(other_ratios) if other_ratios else (neg_ratio, 0.0)

        if baseline_std > 1e-6:
            z_score = (neg_ratio - baseline_mean) / baseline_std
        elif neg_ratio > baseline_mean + 0.15:
            z_score = 3.0
        else:
            z_score = 0.0

        eligible = total >= min_posts and neg_ratio >= min_negative_ratio
        if eligible and z_score >= zscore_critical:
            severity = "critical"
            is_anomaly = True
        elif eligible and z_score >= zscore_warning:
            severity = "warning"
            is_anomaly = True
        else:
            severity = "normal"
            is_anomaly = False

        results.append(
            {
                "window_key": key,
                "window_granularity": window,
                "total_posts": total,
                "negative_count": b["negative_count"],
                "neutral_count": b["neutral_count"],
                "positive_count": b["positive_count"],
                "negative_ratio": round(neg_ratio, 4),
                "baseline_mean": round(baseline_mean, 4),
                "baseline_std": round(baseline_std, 4),
                "z_score": round(z_score, 4),
                "is_anomaly": is_anomaly,
                "severity": severity,
                "top_negative_terms": ", ".join(
                    top_terms_from_texts(b["negative_texts"], top_n=top_terms_n)
                ),
                "detected_at": now_iso,
            }
        )

    return results


def detect_anomalies_spark(
    config: MLConfig,
    scored_path: str | None = None,
    output_path: str | None = None,
    input_format: str = "delta",
    output_format: str = "delta",
    window: str | None = None,
) -> dict[str, Any]:
    """Lit `social_posts_scored`, détecte les pics négatifs et écrit `sentiment_anomalies`."""
    from pyspark.sql import types as T

    use_delta = input_format == "delta" or output_format == "delta"
    spark = create_spark_session(config=config, enable_delta=use_delta)

    resolved_input = scored_path or config.scored_output_path
    resolved_output = output_path or config.anomalies_output_path
    resolved_window = window or config.anomaly_window

    if input_format == "delta":
        df = spark.read.format("delta").load(resolved_input)
    elif input_format == "parquet":
        df = spark.read.parquet(resolved_input)
    else:
        df = spark.read.option("header", "true").csv(resolved_input)

    # Les agrégations temporelles sont compactes : collecte sécurisée des colonnes utiles
    cols = [c for c in ("created_date", "created_at", "sentiment", "text") if c in df.columns]
    rows = [r.asDict() for r in df.select(*cols).collect()]

    anomalies = detect_anomalies_from_posts(
        scored_rows=rows,
        window=resolved_window,
        zscore_warning=config.anomaly_zscore_warning,
        zscore_critical=config.anomaly_zscore_critical,
        min_negative_ratio=config.anomaly_min_negative_ratio,
        min_posts=config.anomaly_min_posts_in_window,
    )

    schema = T.StructType(
        [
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
            T.StructField("detected_at", T.StringType(), False),
        ]
    )

    out_df = spark.createDataFrame(anomalies, schema=schema)
    if output_format == "delta":
        out_df.write.format("delta").mode("overwrite").save(resolved_output)
    elif output_format == "parquet":
        out_df.write.mode("overwrite").parquet(resolved_output)
    else:
        out_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(resolved_output)

    flagged = [a for a in anomalies if a["is_anomaly"]]
    summary = {
        "windows_analyzed": len(anomalies),
        "anomalies_detected": len(flagged),
        "flagged_windows": flagged,
        "output_path": resolved_output,
        "output_format": output_format,
    }
    logger.info("Détection d'anomalies terminée", extra=summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Détecte les pics inhabituels de sentiments négatifs.")
    parser.add_argument("--input-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--window", choices=["day", "hour"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    summary = detect_anomalies_spark(
        config=cfg,
        scored_path=args.input_path,
        output_path=args.output_path,
        input_format=args.input_format,
        output_format=args.output_format,
        window=args.window,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

