"""Export idempotent des tables Gold (Delta Lake) vers le Data Mart PostgreSQL.

Aligne les données analytiques pour :
- Apache Superset (tableaux de bord BI & SQL Lab)
- Grafana (panneaux SQL analytiques en complément de Prometheus)

Supporte aussi SQLite via SQLAlchemy pour les tests unitaires sans serveur PostgreSQL.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, text

from config.gold_config import GOLD_TABLE_NAMES, GoldConfig, get_config
from config.logging_config import get_logger
from config.spark_session import create_spark_session

logger = get_logger(__name__)

FACT_COLUMNS: tuple[str, ...] = (
    "post_id",
    "source",
    "language",
    "author_id",
    "text",
    "created_date",
    "created_at",
    "likes_count",
    "comments_count",
    "sentiment",
    "sentiment_index",
    "sentiment_polarity",
    "confidence",
    "prob_negative",
    "prob_neutral",
    "prob_positive",
    "model_name",
    "model_version",
    "scored_at",
)

GOLD_TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "gold_sentiment_daily": (
        "created_date",
        "source",
        "language",
        "total_posts",
        "positive_count",
        "neutral_count",
        "negative_count",
        "positive_pct",
        "neutral_pct",
        "negative_pct",
        "net_sentiment_score",
        "avg_polarity",
        "avg_confidence",
        "total_likes",
        "total_comments",
        "avg_engagement",
        "computed_at",
    ),
    "gold_sentiment_hourly": (
        "event_hour",
        "created_date",
        "source",
        "total_posts",
        "positive_count",
        "neutral_count",
        "negative_count",
        "negative_ratio",
        "avg_polarity",
        "avg_confidence",
        "computed_at",
    ),
    "gold_source_performance": (
        "source",
        "total_posts",
        "unique_authors",
        "positive_count",
        "neutral_count",
        "negative_count",
        "positive_pct",
        "neutral_pct",
        "negative_pct",
        "net_sentiment_score",
        "avg_polarity",
        "avg_confidence",
        "total_likes",
        "total_comments",
        "avg_text_length",
        "computed_at",
    ),
    "gold_trending_topics": (
        "created_date",
        "source",
        "language",
        "term_type",
        "term",
        "mention_count",
        "positive_count",
        "neutral_count",
        "negative_count",
        "positive_ratio",
        "negative_ratio",
        "avg_sentiment_score",
        "dominant_sentiment",
        "rank",
        "computed_at",
    ),
    "gold_anomaly_alerts": (
        "alert_id",
        "window_key",
        "window_granularity",
        "total_posts",
        "negative_count",
        "neutral_count",
        "positive_count",
        "negative_ratio",
        "baseline_mean",
        "baseline_std",
        "z_score",
        "is_anomaly",
        "severity",
        "top_negative_terms",
        "recommended_action",
        "detected_at",
        "computed_at",
    ),
    "gold_pipeline_health": (
        "snapshot_id",
        "pipeline_status",
        "silver_posts_count",
        "quarantine_posts_count",
        "quarantine_ratio",
        "scored_posts_count",
        "ml_coverage_ratio",
        "positive_posts_count",
        "neutral_posts_count",
        "negative_posts_count",
        "global_net_sentiment_score",
        "global_avg_confidence",
        "critical_anomalies_count",
        "warning_anomalies_count",
        "active_model_name",
        "active_model_version",
        "latest_post_date",
        "computed_at",
    ),
    "fact_social_posts_scored": FACT_COLUMNS,
}


def _is_postgres(uri: str) -> bool:
    return uri.startswith("postgresql")


def ensure_analytics_schema(engine, schema: str) -> None:
    """Crée le schéma analytique PostgreSQL s'il n'existe pas (no-op sur SQLite)."""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))


def refresh_analytics_views(engine, schema: str) -> None:
    """Crée ou rafraîchit les vues analytiques BI pour Superset & Grafana."""
    prefix = f"{schema}." if engine.dialect.name == "postgresql" else ""
    if engine.dialect.name == "postgresql":
        views_sql = [
            f"""
            CREATE OR REPLACE VIEW {prefix}v_executive_kpis AS
            SELECT
                COALESCE(SUM(total_posts), 0) AS total_posts,
                COALESCE(SUM(positive_count), 0) AS positive_posts,
                COALESCE(SUM(neutral_count), 0) AS neutral_posts,
                COALESCE(SUM(negative_count), 0) AS negative_posts,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND((100.0 * (SUM(positive_count) - SUM(negative_count)) / SUM(total_posts))::numeric, 2)
                    ELSE 0
                END AS net_sentiment_score,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND((100.0 * SUM(negative_count) / SUM(total_posts))::numeric, 2)
                    ELSE 0
                END AS negative_pct,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND((SUM(avg_confidence * total_posts) / SUM(total_posts))::numeric, 4)
                    ELSE 0
                END AS avg_model_confidence,
                COALESCE(SUM(total_likes), 0) AS total_likes,
                COALESCE(SUM(total_comments), 0) AS total_comments
            FROM {prefix}gold_source_performance
            """,
            f"""
            CREATE OR REPLACE VIEW {prefix}v_active_anomaly_alerts AS
            SELECT
                alert_id,
                window_key,
                window_granularity,
                severity,
                z_score,
                negative_ratio,
                baseline_mean,
                total_posts,
                negative_count,
                top_negative_terms,
                recommended_action,
                detected_at
            FROM {prefix}gold_anomaly_alerts
            WHERE is_anomaly = TRUE
            ORDER BY
                CASE severity WHEN 'critical' THEN 1 WHEN 'warning' THEN 2 ELSE 3 END,
                z_score DESC
            """,
            f"""
            CREATE OR REPLACE VIEW {prefix}v_top_hashtags_sentiment AS
            SELECT
                term AS hashtag,
                SUM(mention_count) AS total_mentions,
                SUM(positive_count) AS positive_mentions,
                SUM(neutral_count) AS neutral_mentions,
                SUM(negative_count) AS negative_mentions,
                ROUND(AVG(avg_sentiment_score)::numeric, 4) AS avg_sentiment_score
            FROM {prefix}gold_trending_topics
            WHERE term_type = 'hashtag'
            GROUP BY term
            ORDER BY total_mentions DESC
            """,
        ]
    else:
        views_sql = [
            f"DROP VIEW IF EXISTS {prefix}v_executive_kpis",
            f"""
            CREATE VIEW {prefix}v_executive_kpis AS
            SELECT
                COALESCE(SUM(total_posts), 0) AS total_posts,
                COALESCE(SUM(positive_count), 0) AS positive_posts,
                COALESCE(SUM(neutral_count), 0) AS neutral_posts,
                COALESCE(SUM(negative_count), 0) AS negative_posts,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND(100.0 * (SUM(positive_count) - SUM(negative_count)) / SUM(total_posts), 2)
                    ELSE 0
                END AS net_sentiment_score,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND(100.0 * SUM(negative_count) / SUM(total_posts), 2)
                    ELSE 0
                END AS negative_pct,
                CASE
                    WHEN COALESCE(SUM(total_posts), 0) > 0
                    THEN ROUND(SUM(avg_confidence * total_posts) / SUM(total_posts), 4)
                    ELSE 0
                END AS avg_model_confidence,
                COALESCE(SUM(total_likes), 0) AS total_likes,
                COALESCE(SUM(total_comments), 0) AS total_comments
            FROM {prefix}gold_source_performance
            """,
            f"DROP VIEW IF EXISTS {prefix}v_active_anomaly_alerts",
            f"""
            CREATE VIEW {prefix}v_active_anomaly_alerts AS
            SELECT
                alert_id,
                window_key,
                window_granularity,
                severity,
                z_score,
                negative_ratio,
                baseline_mean,
                total_posts,
                negative_count,
                top_negative_terms,
                recommended_action,
                detected_at
            FROM {prefix}gold_anomaly_alerts
            WHERE is_anomaly = 1
            ORDER BY
                CASE severity WHEN 'critical' THEN 1 WHEN 'warning' THEN 2 ELSE 3 END,
                z_score DESC
            """,
            f"DROP VIEW IF EXISTS {prefix}v_top_hashtags_sentiment",
            f"""
            CREATE VIEW {prefix}v_top_hashtags_sentiment AS
            SELECT
                term AS hashtag,
                SUM(mention_count) AS total_mentions,
                SUM(positive_count) AS positive_mentions,
                SUM(neutral_count) AS neutral_mentions,
                SUM(negative_count) AS negative_mentions,
                ROUND(AVG(avg_sentiment_score), 4) AS avg_sentiment_score
            FROM {prefix}gold_trending_topics
            WHERE term_type = 'hashtag'
            GROUP BY term
            ORDER BY total_mentions DESC
            """,
        ]

    with engine.begin() as conn:
        for stmt in views_sql:
            conn.execute(text(stmt))


def export_dataframes_to_warehouse(
    tables: dict[str, pd.DataFrame],
    warehouse_uri: str,
    schema: str = "analytics",
    create_views: bool = True,
) -> dict[str, int]:
    """Charge un dictionnaire de DataFrames Pandas dans le Data Mart SQL."""
    engine = create_engine(warehouse_uri, future=True)
    ensure_analytics_schema(engine, schema)
    target_schema = schema if engine.dialect.name == "postgresql" else None

    loaded_counts: dict[str, int] = {}
    for table_name, df in tables.items():
        if df is None:
            continue
        if len(df.columns) == 0:
            default_cols = GOLD_TABLE_COLUMNS.get(table_name)
            if not default_cols:
                loaded_counts[table_name] = 0
                continue
            df = pd.DataFrame(columns=list(default_cols))
        # Remplacement atomique compatible avec les vues dépendantes PostgreSQL
        if engine.dialect.name == "postgresql":
            with engine.begin() as conn:
                exists = conn.execute(
                    text(
                        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                        "WHERE table_schema = :schema AND table_name = :tbl)"
                    ),
                    {"schema": schema, "tbl": table_name},
                ).scalar()
                if exists:
                    conn.execute(text(f'TRUNCATE TABLE "{schema}"."{table_name}"'))
                    if not df.empty:
                        df.to_sql(
                            name=table_name,
                            con=conn,
                            schema=target_schema,
                            if_exists="append",
                            index=False,
                            method="multi",
                            chunksize=500,
                        )
                else:
                    df.to_sql(
                        name=table_name,
                        con=conn,
                        schema=target_schema,
                        if_exists="replace",
                        index=False,
                        method="multi",
                        chunksize=500,
                    )
        else:
            df.to_sql(
                name=table_name,
                con=engine,
                if_exists="replace",
                index=False,
            )
        loaded_counts[table_name] = int(len(df))

    if create_views and "gold_source_performance" in tables:
        try:
            refresh_analytics_views(engine, schema)
        except Exception as exc:  # pragma: no cover
            logger.warning("Impossible de créer certaines vues BI", extra={"error": str(exc)})

    engine.dispose()
    logger.info("Export Data Mart SQL terminé", extra={"tables": loaded_counts})
    return loaded_counts


def export_gold_lakehouse_to_warehouse(
    config: GoldConfig,
    input_format: str = "delta",
    include_facts: bool = True,
    max_fact_rows: int = 50000,
) -> dict[str, Any]:
    """Lit les tables Gold (et `social_posts_scored`) via Spark puis les charge en SQL."""
    spark = create_spark_session(config=config, enable_delta=(input_format == "delta"))
    frames: dict[str, pd.DataFrame] = {}

    for table_name in GOLD_TABLE_NAMES:
        table_path = Path(config.gold_table_path(table_name))
        if not table_path.exists():
            logger.warning("Table Gold absente, export ignoré", extra={"table": table_name})
            continue
        if input_format == "delta":
            sdf = spark.read.format("delta").load(str(table_path))
        elif input_format == "parquet":
            sdf = spark.read.parquet(str(table_path))
        else:
            sdf = spark.read.option("header", "true").csv(str(table_path))
        frames[table_name] = sdf.toPandas()

    if include_facts and Path(config.scored_input_path).exists():
        if input_format == "delta":
            fact_sdf = spark.read.format("delta").load(config.scored_input_path)
        elif input_format == "parquet":
            fact_sdf = spark.read.parquet(config.scored_input_path)
        else:
            fact_sdf = spark.read.option("header", "true").csv(config.scored_input_path)
        available_cols = [c for c in FACT_COLUMNS if c in fact_sdf.columns]
        frames["fact_social_posts_scored"] = fact_sdf.select(*available_cols).limit(max_fact_rows).toPandas()

    counts = export_dataframes_to_warehouse(
        tables=frames,
        warehouse_uri=config.warehouse_uri,
        schema=config.analytics_schema,
        create_views=True,
    )
    return {
        "warehouse_schema": config.analytics_schema,
        "loaded_tables": counts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exporte les tables Gold vers PostgreSQL (Superset/Grafana).")
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--no-facts", action="store_true", help="N'exporte pas fact_social_posts_scored.")
    parser.add_argument("--max-fact-rows", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    result = export_gold_lakehouse_to_warehouse(
        config=cfg,
        input_format=args.input_format,
        include_facts=not args.no_facts,
        max_fact_rows=args.max_fact_rows,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
