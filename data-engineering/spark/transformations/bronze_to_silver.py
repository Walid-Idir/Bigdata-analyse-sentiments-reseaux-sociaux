"""Transformations Delta Lake Bronze -> Silver (PySpark + Delta Lake).

Effectue exclusivement le périmètre Data Engineering (sans classification de sentiments) :
1. Normalisation des types et des dates UTC (`TimestampType`).
2. Nettoyage des textes (HTML, URLs, caractères de contrôle, espaces superflus).
3. Traitement des valeurs nulles (`author_id`, `language`, `metadata`, compteurs).
4. Validation des champs obligatoires et des bornes numériques (`likes_count >= 0`, `comments_count >= 0`).
5. Isolation des lignes invalides en table de quarantaine Delta (`social_posts_quarantine`).
6. Déduplication déterministe par `post_id` (conservation de la version la plus récente).
7. Écriture idempotente en Delta Lake Silver via `MERGE` sur `post_id` (partitionné par `created_date`).
"""

from __future__ import annotations

import argparse
import os
from typing import Any

from delta.tables import DeltaTable
from dotenv import load_dotenv
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from monitoring.logging_config import get_logger
from spark.spark_session import create_spark_session

load_dotenv()
logger = get_logger(__name__)

ALLOWED_SOURCES = ["reddit", "youtube", "csv", "simulator", "bluesky", "mastodon"]


def _parse_utc_timestamp(col_name: str):
    """Parse plusieurs formats de dates courants vers `TimestampType` UTC sans lever d'exception."""
    trimmed = F.trim(F.col(col_name).cast("string"))
    return F.coalesce(
        F.to_timestamp(trimmed, "yyyy-MM-dd'T'HH:mm:ss'Z'"),
        F.to_timestamp(trimmed, "yyyy-MM-dd'T'HH:mm:ss.SSS'Z'"),
        F.to_timestamp(trimmed, "yyyy-MM-dd'T'HH:mm:ssXXX"),
        F.to_timestamp(trimmed, "yyyy-MM-dd'T'HH:mm:ss"),
        F.to_timestamp(trimmed, "yyyy-MM-dd HH:mm:ss"),
        F.to_timestamp(trimmed, "yyyy-MM-dd"),
    )


def clean_text_column(col_name: str):
    """Nettoie un texte brut pour les traitements ML ultérieurs (sans altérer le sens)."""
    cleaned = F.col(col_name).cast("string")
    # Supprimer les balises HTML
    cleaned = F.regexp_replace(cleaned, r"<[^>]+>", " ")
    # Supprimer les URLs http(s) et www
    cleaned = F.regexp_replace(cleaned, r"https?://\S+|www\.\S+", " ")
    # Remplacer retours à la ligne, tabulations et caractères de contrôle par un espace
    cleaned = F.regexp_replace(cleaned, r"[\r\n\t\x00-\x1f\x7f]+", " ")
    # Réduire les espaces multiples
    cleaned = F.regexp_replace(cleaned, r"\s{2,}", " ")
    return F.trim(cleaned)


def transform_bronze_to_silver(
    bronze_df: DataFrame,
) -> tuple[DataFrame, DataFrame, dict[str, int]]:
    """Applique l'ensemble des règles Bronze -> Silver.

    Returns:
        `(silver_df, invalid_df, metrics)` où :
        - `silver_df` contient les publications propres, typées et dédupliquées.
        - `invalid_df` contient les lignes rejetées avec leur `_rejection_reason`.
        - `metrics` résume les compteurs (reçues, invalides, doublons supprimés, prêtes Silver).
    """
    bronze_count = bronze_df.count()

    # 1. Normalisation des champs et typage explicite
    normalized_df = (
        bronze_df.withColumn("post_id", F.trim(F.col("post_id").cast("string")))
        .withColumn("source", F.lower(F.trim(F.col("source").cast("string"))))
        .withColumn(
            "author_id",
            F.when(
                F.col("author_id").isNull()
                | (F.trim(F.col("author_id").cast("string")) == "")
                | F.lower(F.trim(F.col("author_id").cast("string"))).isin(
                    "none", "null", "nan", "[deleted]", "[removed]"
                ),
                F.lit("anonymous"),
            ).otherwise(F.trim(F.col("author_id").cast("string"))),
        )
        .withColumn("text_raw", F.trim(F.col("text").cast("string")))
        .withColumn("text", clean_text_column("text"))
        .withColumn("created_at_ts", _parse_utc_timestamp("created_at"))
        .withColumn(
            "collected_at_ts",
            F.coalesce(_parse_utc_timestamp("collected_at"), F.col("ingested_at"), F.current_timestamp()),
        )
        .withColumn(
            "language",
            F.when(
                F.col("language").isNull()
                | (F.trim(F.col("language").cast("string")) == "")
                | F.lower(F.trim(F.col("language").cast("string"))).isin("none", "null", "nan", "und"),
                F.lit("unknown"),
            ).otherwise(F.lower(F.split(F.trim(F.col("language").cast("string")), r"[-_]").getItem(0))),
        )
        .withColumn("likes_raw", F.col("likes_count").cast("int"))
        .withColumn("comments_raw", F.col("comments_count").cast("int"))
        .withColumn(
            "metadata",
            F.when(
                F.col("metadata").isNull() | (F.trim(F.col("metadata").cast("string")) == ""),
                F.lit("{}"),
            ).otherwise(F.trim(F.col("metadata").cast("string"))),
        )
    )

    # 2. Validation des champs obligatoires, dates et valeurs numériques
    rejection_expr = (
        F.when(F.col("post_id").isNull() | (F.col("post_id") == ""), F.lit("missing_post_id"))
        .when(F.col("source").isNull() | ~F.col("source").isin(ALLOWED_SOURCES), F.lit("invalid_source"))
        .when(F.col("text").isNull() | (F.col("text") == ""), F.lit("empty_clean_text"))
        .when(F.col("created_at_ts").isNull(), F.lit("invalid_created_at"))
        .when(F.col("likes_raw").isNotNull() & (F.col("likes_raw") < 0), F.lit("negative_likes_count"))
        .when(
            F.col("comments_raw").isNotNull() & (F.col("comments_raw") < 0),
            F.lit("negative_comments_count"),
        )
        .otherwise(F.lit(None).cast("string"))
    )

    validated_df = normalized_df.withColumn("_rejection_reason", rejection_expr)

    invalid_df = (
        validated_df.filter(F.col("_rejection_reason").isNotNull())
        .withColumn("quarantined_at", F.current_timestamp())
        .select(
            "post_id",
            "source",
            "author_id",
            F.col("text_raw").alias("text"),
            "created_at",
            "likes_count",
            "comments_count",
            "ingestion_mode",
            "ingested_at",
            "_rejection_reason",
            "quarantined_at",
        )
    )

    valid_before_dedup = validated_df.filter(F.col("_rejection_reason").isNull())
    valid_before_dedup_count = valid_before_dedup.count()
    invalid_count = bronze_count - valid_before_dedup_count

    # 3. Déduplication déterministe par `post_id` (priorité au dernier événement ingéré)
    dedup_window = Window.partitionBy("post_id").orderBy(
        F.col("ingested_at").desc_nulls_last(),
        F.col("kafka_offset").desc_nulls_last(),
        F.col("collected_at_ts").desc_nulls_last(),
    )

    silver_df = (
        valid_before_dedup.withColumn("_row_num", F.row_number().over(dedup_window))
        .filter(F.col("_row_num") == 1)
        .select(
            F.col("post_id"),
            F.col("source"),
            F.col("author_id"),
            F.col("text"),
            F.col("text_raw"),
            F.length(F.col("text")).cast("int").alias("text_length"),
            F.col("created_at_ts").alias("created_at"),
            F.col("collected_at_ts").alias("collected_at"),
            F.to_date(F.col("created_at_ts")).alias("created_date"),
            F.col("language"),
            F.coalesce(F.col("likes_raw"), F.lit(0)).cast("int").alias("likes_count"),
            F.coalesce(F.col("comments_raw"), F.lit(0)).cast("int").alias("comments_count"),
            F.col("metadata"),
            F.col("ingestion_mode"),
            F.col("ingested_at"),
            F.current_timestamp().alias("silver_processed_at"),
        )
    )

    silver_count = silver_df.count()
    duplicates_removed = valid_before_dedup_count - silver_count

    metrics = {
        "bronze_rows_read": bronze_count,
        "invalid_rows_quarantined": invalid_count,
        "valid_before_dedup": valid_before_dedup_count,
        "duplicates_removed": duplicates_removed,
        "silver_rows_ready": silver_count,
    }
    return silver_df, invalid_df, metrics


def upsert_silver_delta(spark: SparkSession, silver_df: DataFrame, silver_path: str) -> None:
    """Écrit la couche Silver de manière idempotente via Delta `MERGE` sur `post_id`."""
    if DeltaTable.isDeltaTable(spark, silver_path):
        target = DeltaTable.forPath(spark, silver_path)
        (
            target.alias("target")
            .merge(silver_df.alias("source"), "target.post_id = source.post_id")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
        logger.info("Table Delta Silver mise à jour via MERGE", extra={"silver_path": silver_path})
    else:
        (
            silver_df.write.format("delta")
            .mode("overwrite")
            .partitionBy("created_date")
            .save(silver_path)
        )
        logger.info("Table Delta Silver créée", extra={"silver_path": silver_path})


def run_bronze_to_silver(
    bronze_path: str | None = None,
    silver_path: str | None = None,
    quarantine_path: str | None = None,
    spark: SparkSession | None = None,
) -> dict[str, Any]:
    """Orchestre la lecture Bronze, les transformations Silver et l'écriture Delta."""
    resolved_bronze = bronze_path or os.getenv("BRONZE_PATH", "/app/lakehouse/bronze/social_posts")
    resolved_silver = silver_path or os.getenv("SILVER_PATH", "/app/lakehouse/silver/social_posts")
    resolved_quarantine = quarantine_path or os.getenv(
        "QUARANTINE_PATH", f"{resolved_silver}_quarantine"
    )

    session = spark or create_spark_session(app_name="bronze-to-silver-transform", include_kafka=False)

    if not DeltaTable.isDeltaTable(session, resolved_bronze):
        raise FileNotFoundError(
            f"Table Delta Bronze introuvable à l'emplacement : {resolved_bronze}"
        )

    bronze_df = session.read.format("delta").load(resolved_bronze)
    silver_df, invalid_df, metrics = transform_bronze_to_silver(bronze_df)

    if metrics["silver_rows_ready"] > 0:
        upsert_silver_delta(session, silver_df, resolved_silver)

    if metrics["invalid_rows_quarantined"] > 0:
        (
            invalid_df.write.format("delta")
            .mode("overwrite")
            .save(resolved_quarantine)
        )

    final_silver_count = (
        session.read.format("delta").load(resolved_silver).count()
        if DeltaTable.isDeltaTable(session, resolved_silver)
        else 0
    )

    report = {
        **metrics,
        "silver_total_in_table": final_silver_count,
        "bronze_path": resolved_bronze,
        "silver_path": resolved_silver,
        "quarantine_path": resolved_quarantine,
    }
    logger.info("Transformation Bronze -> Silver terminée", extra=report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transforme les données Delta Lake Bronze vers la couche Silver nettoyée."
    )
    parser.add_argument("--bronze-path", type=str, default=None, help="Chemin Delta Lake Bronze")
    parser.add_argument("--silver-path", type=str, default=None, help="Chemin Delta Lake Silver")
    parser.add_argument(
        "--quarantine-path", type=str, default=None, help="Chemin Delta Lake de quarantaine"
    )
    args = parser.parse_args()

    run_bronze_to_silver(
        bronze_path=args.bronze_path,
        silver_path=args.silver_path,
        quarantine_path=args.quarantine_path,
    )


if __name__ == "__main__":
    main()
