"""Contrôles qualité et monitoring du pipeline Data Engineering (Kafka, Bronze, Silver).

Vérifie systématiquement :
- Nombre de messages reçus dans Kafka (`social_posts` et `social_posts_dlq`).
- Nombre de messages valides et rejetés (DLQ + quarantaine Silver).
- Nombre de doublons en Bronze et absence totale de doublons en Silver.
- Nombre de publications enregistrées dans Bronze et dans Silver.
- Intégrité stricte de la couche Silver (champs obligatoires, types, compteurs >= 0).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from confluent_kafka import Consumer, TopicPartition
from dotenv import load_dotenv
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from kafka.kafka_config import KafkaSettings
from monitoring.logging_config import get_logger
from spark.spark_session import create_spark_session

load_dotenv()
logger = get_logger(__name__)


@dataclass
class QualityReport:
    """Rapport consolidé des métriques et contrôles qualité du pipeline."""

    kafka_posts_received: int = 0
    kafka_dlq_rejected: int = 0
    bronze_total_rows: int = 0
    bronze_distinct_post_ids: int = 0
    bronze_duplicates: int = 0
    bronze_by_mode: dict[str, int] = field(default_factory=dict)
    silver_total_rows: int = 0
    silver_distinct_post_ids: int = 0
    silver_duplicates: int = 0
    silver_quarantine_rejected: int = 0
    silver_by_source: dict[str, int] = field(default_factory=dict)
    silver_integrity_errors: dict[str, int] = field(default_factory=dict)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_kafka_topic_messages(
    bootstrap_servers: str, topic: str, timeout: float = 10.0
) -> int:
    """Calcule rapidement le nombre total de messages présents sur un topic via les watermarks."""
    consumer = Consumer(
        {
            "bootstrap.servers": bootstrap_servers,
            "group.id": "de-quality-watermark-checker",
            "enable.auto.commit": False,
        }
    )
    try:
        metadata = consumer.list_topics(topic=topic, timeout=timeout)
        topic_meta = metadata.topics.get(topic)
        if topic_meta is None or topic_meta.error is not None:
            return 0

        total = 0
        for partition_id in topic_meta.partitions.keys():
            tp = TopicPartition(topic, partition_id)
            low, high = consumer.get_watermark_offsets(tp, timeout=timeout)
            total += max(0, high - low)
        return total
    except Exception as exc:  # pragma: no cover - dépend du broker externe
        logger.warning(
            "Impossible d'interroger les offsets Kafka",
            extra={"topic": topic, "error": str(exc)},
        )
        return 0
    finally:
        consumer.close()


def validate_silver_dataframe(silver_df: DataFrame) -> dict[str, int]:
    """Exécute les assertions d'intégrité sur un DataFrame Silver et retourne les anomalies."""
    total_rows = silver_df.count()
    distinct_ids = silver_df.select("post_id").distinct().count()

    checks = {
        "duplicate_post_ids": total_rows - distinct_ids,
        "null_or_empty_post_id": silver_df.filter(
            F.col("post_id").isNull() | (F.trim(F.col("post_id")) == "")
        ).count(),
        "null_or_empty_text": silver_df.filter(
            F.col("text").isNull() | (F.trim(F.col("text")) == "")
        ).count(),
        "null_created_at": silver_df.filter(F.col("created_at").isNull()).count(),
        "null_source": silver_df.filter(F.col("source").isNull()).count(),
        "negative_likes": silver_df.filter(F.col("likes_count") < 0).count(),
        "negative_comments": silver_df.filter(F.col("comments_count") < 0).count(),
    }
    return checks


def run_quality_checks(
    bronze_path: str | None = None,
    silver_path: str | None = None,
    quarantine_path: str | None = None,
    check_kafka: bool = True,
    spark: SparkSession | None = None,
) -> QualityReport:
    """Exécute tous les contrôles qualité (Kafka + Bronze + Silver) et retourne `QualityReport`."""
    from delta.tables import DeltaTable

    resolved_bronze = bronze_path or os.getenv("BRONZE_PATH", "/app/lakehouse/bronze/social_posts")
    resolved_silver = silver_path or os.getenv("SILVER_PATH", "/app/lakehouse/silver/social_posts")
    resolved_quarantine = quarantine_path or os.getenv(
        "QUARANTINE_PATH", f"{resolved_silver}_quarantine"
    )

    report = QualityReport()

    if check_kafka:
        kafka_cfg = KafkaSettings.from_env()
        report.kafka_posts_received = count_kafka_topic_messages(
            kafka_cfg.bootstrap_servers, kafka_cfg.topic_posts
        )
        report.kafka_dlq_rejected = count_kafka_topic_messages(
            kafka_cfg.bootstrap_servers, kafka_cfg.topic_dlq
        )

    session = spark or create_spark_session(app_name="data-quality-validation", include_kafka=False)

    if DeltaTable.isDeltaTable(session, resolved_bronze):
        bronze_df = session.read.format("delta").load(resolved_bronze)
        report.bronze_total_rows = bronze_df.count()
        report.bronze_distinct_post_ids = bronze_df.select("post_id").distinct().count()
        report.bronze_duplicates = report.bronze_total_rows - report.bronze_distinct_post_ids
        report.bronze_by_mode = {
            str(r["ingestion_mode"]): int(r["count"])
            for r in bronze_df.groupBy("ingestion_mode").count().collect()
        }
    else:
        logger.warning("Table Delta Bronze introuvable", extra={"bronze_path": resolved_bronze})
        report.passed = False

    if DeltaTable.isDeltaTable(session, resolved_silver):
        silver_df = session.read.format("delta").load(resolved_silver)
        report.silver_total_rows = silver_df.count()
        report.silver_distinct_post_ids = silver_df.select("post_id").distinct().count()
        report.silver_duplicates = report.silver_total_rows - report.silver_distinct_post_ids
        report.silver_by_source = {
            str(r["source"]): int(r["count"])
            for r in silver_df.groupBy("source").count().collect()
        }
        report.silver_integrity_errors = validate_silver_dataframe(silver_df)
        if any(v > 0 for v in report.silver_integrity_errors.values()):
            report.passed = False
    else:
        logger.warning("Table Delta Silver introuvable", extra={"silver_path": resolved_silver})
        report.passed = False

    if DeltaTable.isDeltaTable(session, resolved_quarantine):
        quarantine_df = session.read.format("delta").load(resolved_quarantine)
        report.silver_quarantine_rejected = quarantine_df.count()

    logger.info("Rapport qualité pipeline Data Engineering", extra=report.to_dict())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exécute les contrôles qualité sur Kafka, Delta Bronze et Delta Silver."
    )
    parser.add_argument("--bronze-path", type=str, default=None)
    parser.add_argument("--silver-path", type=str, default=None)
    parser.add_argument("--quarantine-path", type=str, default=None)
    parser.add_argument("--skip-kafka", action="store_true", help="Ignorer le comptage Kafka")
    args = parser.parse_args()

    report = run_quality_checks(
        bronze_path=args.bronze_path,
        silver_path=args.silver_path,
        quarantine_path=args.quarantine_path,
        check_kafka=not args.skip_kafka,
    )
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    if not report.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
