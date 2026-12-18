"""Traitement Spark Structured Streaming : Kafka (`social_posts`) -> Delta Lake Bronze.

Étapes réalisées dans chaque micro-batch :
1. Lecture du flux Kafka depuis le topic `social_posts`.
2. Conservation de la charge brute (`raw_payload`) et des métadonnées Kafka (topic, partition, offset, timestamp, key).
3. Désérialisation JSON avec le schéma explicite `get_spark_post_schema()`.
4. Validation des champs obligatoires (`post_id`, `source`, `text`, `created_at`).
5. Séparation des messages valides et invalides :
   - Valides -> écrits en append dans la table Delta Lake Bronze (partitionnée par `ingestion_date`).
   - Invalides -> routés vers le topic Kafka `social_posts_dlq` avec le détail de l'erreur.
6. Checkpointing persistant pour garantir la reprise exacte sur panne ou redémarrage.
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.streaming import StreamingQuery

from ingestion.schemas.post_schema import get_spark_post_schema
from monitoring.logging_config import get_logger
from spark.spark_session import create_spark_session

load_dotenv()
logger = get_logger(__name__)


def parse_and_tag_kafka_stream(raw_kafka_df: DataFrame) -> DataFrame:
    """Désérialise les messages Kafka avec schéma explicite et ajoute le diagnostic de validité."""
    post_schema = get_spark_post_schema()

    decoded_df = raw_kafka_df.select(
        F.col("topic").alias("kafka_topic"),
        F.col("partition").alias("kafka_partition"),
        F.col("offset").alias("kafka_offset"),
        F.col("timestamp").alias("kafka_timestamp"),
        F.col("key").cast("string").alias("kafka_key"),
        F.col("value").cast("string").alias("raw_payload"),
    )

    parsed_df = decoded_df.withColumn(
        "parsed", F.from_json(F.col("raw_payload"), post_schema)
    ).select(
        F.col("parsed.post_id").alias("post_id"),
        F.col("parsed.source").alias("source"),
        F.col("parsed.author_id").alias("author_id"),
        F.col("parsed.text").alias("text"),
        F.col("parsed.created_at").alias("created_at"),
        F.col("parsed.collected_at").alias("collected_at"),
        F.col("parsed.language").alias("language"),
        F.col("parsed.likes_count").alias("likes_count"),
        F.col("parsed.comments_count").alias("comments_count"),
        F.col("parsed.metadata").alias("metadata"),
        F.col("raw_payload"),
        F.col("kafka_topic"),
        F.col("kafka_partition"),
        F.col("kafka_offset"),
        F.col("kafka_timestamp"),
        F.col("kafka_key"),
        F.current_timestamp().alias("ingested_at"),
        F.to_date(F.current_timestamp()).alias("ingestion_date"),
        F.lit("streaming").alias("ingestion_mode"),
        F.lit(None).cast("string").alias("source_file"),
    )

    validation_error_expr = (
        F.when(F.col("raw_payload").isNull() | (F.trim(F.col("raw_payload")) == ""), F.lit("empty_payload"))
        .when(
            F.col("post_id").isNull()
            & F.col("source").isNull()
            & F.col("text").isNull()
            & F.col("created_at").isNull(),
            F.lit("invalid_json_or_schema"),
        )
        .when(F.col("post_id").isNull() | (F.trim(F.col("post_id")) == ""), F.lit("missing_post_id"))
        .when(F.col("source").isNull() | (F.trim(F.col("source")) == ""), F.lit("missing_source"))
        .when(F.col("text").isNull() | (F.trim(F.col("text")) == ""), F.lit("missing_text"))
        .when(F.col("created_at").isNull() | (F.trim(F.col("created_at")) == ""), F.lit("missing_created_at"))
        .otherwise(F.lit(None).cast("string"))
    )

    return parsed_df.withColumn("_validation_error", validation_error_expr)


def split_valid_and_invalid(tagged_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Sépare un DataFrame annoté en `(valid_bronze_df, invalid_dlq_df)`."""
    valid_df = tagged_df.filter(F.col("_validation_error").isNull()).drop("_validation_error")
    invalid_df = tagged_df.filter(F.col("_validation_error").isNotNull())
    return valid_df, invalid_df


def write_batch_to_bronze_and_dlq(
    batch_df: DataFrame,
    batch_id: int,
    bronze_path: str,
    kafka_bootstrap: str,
    dlq_topic: str,
) -> None:
    """Traite un micro-batch : écrit les messages valides dans Delta Bronze et les rejets vers DLQ."""
    if batch_df.isEmpty():
        logger.debug("Micro-batch vide ignoré", extra={"batch_id": batch_id})
        return

    cached_df = batch_df.cache()
    try:
        total_count = cached_df.count()
        valid_df, invalid_df = split_valid_and_invalid(cached_df)
        valid_count = valid_df.count()
        invalid_count = invalid_df.count()

        if valid_count > 0:
            (
                valid_df.write.format("delta")
                .mode("append")
                .partitionBy("ingestion_date")
                .save(bronze_path)
            )

        if invalid_count > 0:
            dlq_df = invalid_df.select(
                F.coalesce(F.col("kafka_key"), F.lit("invalid_spark_msg")).alias("key"),
                F.to_json(
                    F.struct(
                        F.lit("spark_streaming_bronze").alias("source_stage"),
                        F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("failed_at"),
                        F.col("_validation_error").alias("error_reason"),
                        F.col("kafka_topic"),
                        F.col("kafka_partition"),
                        F.col("kafka_offset"),
                        F.col("raw_payload").alias("original_payload"),
                    )
                ).alias("value"),
            )
            (
                dlq_df.write.format("kafka")
                .option("kafka.bootstrap.servers", kafka_bootstrap)
                .option("topic", dlq_topic)
                .save()
            )

        logger.info(
            "Micro-batch traité vers Bronze / DLQ",
            extra={
                "batch_id": batch_id,
                "total_received": total_count,
                "valid_written_bronze": valid_count,
                "invalid_routed_dlq": invalid_count,
                "bronze_path": bronze_path,
            },
        )
    finally:
        cached_df.unpersist()


def run_kafka_to_bronze_stream(
    spark: SparkSession | None = None,
    kafka_bootstrap: str | None = None,
    source_topic: str | None = None,
    dlq_topic: str | None = None,
    bronze_path: str | None = None,
    checkpoint_path: str | None = None,
    starting_offsets: str = "earliest",
    trigger_mode: str = "availableNow",
    processing_interval: str = "10 seconds",
) -> StreamingQuery:
    """Lance le job Spark Structured Streaming de Kafka vers Delta Lake Bronze."""
    bootstrap = kafka_bootstrap or os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
    topic_in = source_topic or os.getenv("KAFKA_TOPIC_POSTS", "social_posts")
    topic_dlq = dlq_topic or os.getenv("KAFKA_TOPIC_DLQ", "social_posts_dlq")
    out_bronze = bronze_path or os.getenv("BRONZE_PATH", "/app/lakehouse/bronze/social_posts")
    out_checkpoint = checkpoint_path or os.getenv(
        "CHECKPOINT_PATH", "/app/lakehouse/checkpoints/kafka_to_bronze"
    )

    session = spark or create_spark_session(app_name="kafka-to-bronze-streaming", include_kafka=True)

    raw_stream = (
        session.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap)
        .option("subscribe", topic_in)
        .option("startingOffsets", starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
    )

    tagged_stream = parse_and_tag_kafka_stream(raw_stream)

    writer = (
        tagged_stream.writeStream.foreachBatch(
            lambda df, bid: write_batch_to_bronze_and_dlq(
                batch_df=df,
                batch_id=bid,
                bronze_path=out_bronze,
                kafka_bootstrap=bootstrap,
                dlq_topic=topic_dlq,
            )
        )
        .option("checkpointLocation", out_checkpoint)
        .queryName("kafka_to_bronze_social_posts")
    )

    if trigger_mode == "availableNow":
        writer = writer.trigger(availableNow=True)
    else:
        writer = writer.trigger(processingTime=processing_interval)

    logger.info(
        "Démarrage du flux Spark Structured Streaming",
        extra={
            "kafka_bootstrap": bootstrap,
            "source_topic": topic_in,
            "dlq_topic": topic_dlq,
            "bronze_path": out_bronze,
            "checkpoint_path": out_checkpoint,
            "trigger_mode": trigger_mode,
        },
    )

    query = writer.start()
    query.awaitTermination()
    return query


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Spark Structured Streaming : Kafka `social_posts` -> Delta Lake Bronze."
    )
    parser.add_argument(
        "--trigger-mode",
        choices=["availableNow", "continuous"],
        default="availableNow",
        help="`availableNow` traite tous les messages présents puis s'arrête ; `continuous` tourne en continu.",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default="10 seconds",
        help="Intervalle de micro-batch en mode continuous",
    )
    parser.add_argument(
        "--starting-offsets",
        choices=["earliest", "latest"],
        default="earliest",
        help="Offset de départ Kafka lors du premier démarrage sans checkpoint",
    )
    args = parser.parse_args()

    run_kafka_to_bronze_stream(
        trigger_mode=args.trigger_mode,
        processing_interval=args.interval,
        starting_offsets=args.starting_offsets,
    )


if __name__ == "__main__":
    main()
