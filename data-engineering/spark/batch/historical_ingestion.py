"""Traitement Spark Batch : chargement des données historiques CSV vers Delta Lake Bronze.

Aligne strictement le schéma de sortie sur celui de `kafka_to_bronze.py` afin que la
couche Bronze reste homogène pour le traitement `bronze_to_silver.py`.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from monitoring.logging_config import get_logger
from spark.spark_session import create_spark_session

load_dotenv()
logger = get_logger(__name__)


def prepare_historical_bronze_df(raw_csv_df: DataFrame, source_file_name: str) -> tuple[DataFrame, DataFrame]:
    """Aligne un DataFrame CSV brut sur le schéma Bronze et sépare valides / invalides."""
    # Construire une représentation JSON brute de la ligne d'origine pour préserver la traçabilité
    raw_payload_col = F.to_json(F.struct(*[F.col(c) for c in raw_csv_df.columns]))

    # Vérifier la présence des colonnes optionnelles
    cols_lower = {c.lower(): c for c in raw_csv_df.columns}

    def opt_col(name: str, cast_type: str = "string"):
        if name in cols_lower:
            return F.col(cols_lower[name]).cast(cast_type)
        return F.lit(None).cast(cast_type)

    aligned_df = raw_csv_df.select(
        opt_col("post_id", "string").alias("post_id"),
        F.coalesce(opt_col("source", "string"), F.lit("csv")).alias("source"),
        opt_col("author_id", "string").alias("author_id"),
        opt_col("text", "string").alias("text"),
        opt_col("created_at", "string").alias("created_at"),
        opt_col("collected_at", "string").alias("collected_at"),
        opt_col("language", "string").alias("language"),
        opt_col("likes_count", "int").alias("likes_count"),
        opt_col("comments_count", "int").alias("comments_count"),
        opt_col("metadata", "string").alias("metadata"),
        raw_payload_col.alias("raw_payload"),
        F.lit(None).cast("string").alias("kafka_topic"),
        F.lit(None).cast("int").alias("kafka_partition"),
        F.lit(None).cast("long").alias("kafka_offset"),
        F.lit(None).cast("timestamp").alias("kafka_timestamp"),
        F.lit(None).cast("string").alias("kafka_key"),
        F.current_timestamp().alias("ingested_at"),
        F.to_date(F.current_timestamp()).alias("ingestion_date"),
        F.lit("batch_csv").alias("ingestion_mode"),
        F.lit(source_file_name).alias("source_file"),
    )

    is_valid_cond = (
        F.col("post_id").isNotNull()
        & (F.trim(F.col("post_id")) != "")
        & F.col("source").isNotNull()
        & (F.trim(F.col("source")) != "")
        & F.col("text").isNotNull()
        & (F.trim(F.col("text")) != "")
        & F.col("created_at").isNotNull()
        & (F.trim(F.col("created_at")) != "")
    )

    valid_df = aligned_df.filter(is_valid_cond)
    invalid_df = aligned_df.filter(~is_valid_cond)
    return valid_df, invalid_df


def ingest_historical_csv_to_bronze(
    csv_path: str,
    bronze_path: str | None = None,
    spark: SparkSession | None = None,
) -> dict[str, Any]:
    """Charge un fichier CSV historique dans la couche Delta Lake Bronze."""
    resolved_bronze = bronze_path or os.getenv("BRONZE_PATH", "/app/lakehouse/bronze/social_posts")
    file_name = Path(csv_path).name

    session = spark or create_spark_session(app_name="historical-csv-to-bronze", include_kafka=False)

    raw_df = (
        session.read.option("header", "true")
        .option("multiLine", "true")
        .option("escape", '"')
        .option("quote", '"')
        .csv(csv_path)
    )

    valid_df, invalid_df = prepare_historical_bronze_df(raw_df, source_file_name=file_name)
    valid_df = valid_df.cache()
    invalid_df = invalid_df.cache()

    try:
        valid_count = valid_df.count()
        invalid_count = invalid_df.count()
        total_count = valid_count + invalid_count

        if valid_count > 0:
            (
                valid_df.write.format("delta")
                .mode("append")
                .partitionBy("ingestion_date")
                .save(resolved_bronze)
            )

        summary = {
            "csv_path": csv_path,
            "bronze_path": resolved_bronze,
            "total_received": total_count,
            "valid_written_bronze": valid_count,
            "invalid_rejected": invalid_count,
        }
        logger.info("Ingestion batch CSV vers Bronze terminée", extra=summary)
        return summary
    finally:
        valid_df.unpersist()
        invalid_df.unpersist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Charge un fichier CSV historique dans Delta Lake Bronze."
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="/app/data/raw/sample_social_posts.csv",
        help="Chemin du fichier CSV historique (dans le conteneur Spark ou local)",
    )
    parser.add_argument(
        "--bronze-path",
        type=str,
        default=None,
        help="Chemin de destination Delta Lake Bronze",
    )
    args = parser.parse_args()

    ingest_historical_csv_to_bronze(csv_path=args.csv_path, bronze_path=args.bronze_path)


if __name__ == "__main__":
    main()
