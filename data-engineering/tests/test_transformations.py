"""Tests unitaires Pytest pour les transformations PySpark (Streaming, Batch, Bronze -> Silver)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from pyspark.sql.types import (
    BinaryType,
    DateType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

from quality.validation import validate_silver_dataframe
from spark.batch.historical_ingestion import prepare_historical_bronze_df
from spark.spark_session import create_spark_session
from spark.streaming.kafka_to_bronze import parse_and_tag_kafka_stream, split_valid_and_invalid
from spark.transformations.bronze_to_silver import transform_bronze_to_silver


@pytest.fixture(scope="module")
def spark():
    session = create_spark_session(
        app_name="pytest-spark-transformations",
        master="local[2]",
        include_kafka=False,
        shuffle_partitions=2,
    )
    yield session
    session.stop()


def test_parse_and_split_kafka_stream(spark):
    now = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
    kafka_schema = StructType(
        [
            StructField("topic", StringType()),
            StructField("partition", IntegerType()),
            StructField("offset", LongType()),
            StructField("timestamp", TimestampType()),
            StructField("key", BinaryType()),
            StructField("value", BinaryType()),
        ]
    )
    valid_bytes = json.dumps(
        {
            "post_id": "k_1",
            "source": "reddit",
            "author_id": "user_001",
            "text": "Spark Streaming test",
            "created_at": "2026-12-18T10:00:00Z",
            "collected_at": "2026-12-18T10:05:00Z",
            "language": "en",
            "likes_count": 12,
            "comments_count": 3,
            "metadata": {},
        }
    ).encode("utf-8")
    missing_text_bytes = json.dumps(
        {
            "post_id": "k_2",
            "source": "reddit",
            "text": "   ",
            "created_at": "2026-12-18T10:00:00Z",
        }
    ).encode("utf-8")

    raw_df = spark.createDataFrame(
        [
            ("social_posts", 0, 1, now, b"k_1", valid_bytes),
            ("social_posts", 0, 2, now, b"k_2", missing_text_bytes),
            ("social_posts", 0, 3, now, b"k_3", b"{corrupt-json"),
        ],
        schema=kafka_schema,
    )

    tagged = parse_and_tag_kafka_stream(raw_df)
    valid_df, invalid_df = split_valid_and_invalid(tagged)

    assert valid_df.count() == 1
    assert invalid_df.count() == 2
    assert valid_df.first()["post_id"] == "k_1"
    errors = sorted(r["_validation_error"] for r in invalid_df.select("_validation_error").collect())
    assert errors == ["invalid_json_or_schema", "missing_text"]


def test_prepare_historical_bronze_df(spark):
    csv_schema = StructType(
        [
            StructField("post_id", StringType()),
            StructField("source", StringType()),
            StructField("author_id", StringType()),
            StructField("text", StringType()),
            StructField("created_at", StringType()),
            StructField("collected_at", StringType()),
            StructField("language", StringType()),
            StructField("likes_count", StringType()),
            StructField("comments_count", StringType()),
            StructField("metadata", StringType()),
        ]
    )
    raw_df = spark.createDataFrame(
        [
            ("b_1", "csv", "user_10", "Historic post", "2026-12-17T08:00:00Z", None, "fr", "5", "1", "{}"),
            ("", "csv", "user_11", "No ID", "2026-12-17T08:00:00Z", None, "fr", "5", "1", "{}"),
        ],
        schema=csv_schema,
    )

    valid_df, invalid_df = prepare_historical_bronze_df(raw_df, source_file_name="hist.csv")
    assert valid_df.count() == 1
    assert invalid_df.count() == 1
    row = valid_df.first()
    assert row["ingestion_mode"] == "batch_csv"
    assert row["source_file"] == "hist.csv"
    assert row["raw_payload"] is not None


def test_bronze_to_silver_cleaning_dedup_and_validation(spark):
    bronze_schema = StructType(
        [
            StructField("post_id", StringType()),
            StructField("source", StringType()),
            StructField("author_id", StringType()),
            StructField("text", StringType()),
            StructField("created_at", StringType()),
            StructField("collected_at", StringType()),
            StructField("language", StringType()),
            StructField("likes_count", IntegerType()),
            StructField("comments_count", IntegerType()),
            StructField("metadata", StringType()),
            StructField("raw_payload", StringType()),
            StructField("kafka_topic", StringType()),
            StructField("kafka_partition", IntegerType()),
            StructField("kafka_offset", LongType()),
            StructField("kafka_timestamp", TimestampType()),
            StructField("kafka_key", StringType()),
            StructField("ingested_at", TimestampType()),
            StructField("ingestion_date", DateType()),
            StructField("ingestion_mode", StringType()),
            StructField("source_file", StringType()),
        ]
    )

    t1 = datetime(2026, 12, 18, 10, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 18, 11, 0, 0, tzinfo=timezone.utc)
    d1 = t1.date()

    rows = [
        # Version ancienne de p_1
        ("p_1", "Reddit", None, "<b>Old</b> text https://spam.io  \n ok", "2026-12-18T09:00:00Z", None, "EN-us", None, 2, None, "{}", "social_posts", 0, 1, t1, "p_1", t1, d1, "streaming", None),
        # Version plus récente de p_1 (doit gagner la déduplication)
        ("p_1", "REDDIT", "user_001", "<b>Super</b> produit ! https://example.com\t\nTop  qualité.", "2026-12-18T09:00:00Z", "2026-12-18T09:05:00Z", "FR-fr", 42, None, "{}", "{}", "social_posts", 0, 2, t2, "p_1", t2, d1, "streaming", None),
        # Invalide : date non parseable
        ("p_bad_date", "csv", "user_002", "Texte valide", "not-a-date", None, "fr", 1, 0, "{}", "{}", None, None, None, None, None, t1, d1, "batch_csv", "f.csv"),
        # Invalide : compteur négatif
        ("p_neg", "youtube", "user_003", "Texte valide", "2026-12-18T09:00:00Z", None, "en", -10, 0, "{}", "{}", None, None, None, None, None, t1, d1, "batch_csv", "f.csv"),
        # Invalide : texte uniquement composé d'une URL -> vide après nettoyage
        ("p_only_url", "reddit", "user_004", "https://only-a-link.com", "2026-12-18T09:00:00Z", None, "en", 5, 0, "{}", "{}", None, None, None, None, None, t1, d1, "batch_csv", "f.csv"),
    ]

    bronze_df = spark.createDataFrame(rows, schema=bronze_schema)
    silver_df, invalid_df, metrics = transform_bronze_to_silver(bronze_df)

    assert metrics["bronze_rows_read"] == 5
    assert metrics["invalid_rows_quarantined"] == 3
    assert metrics["duplicates_removed"] == 1
    assert metrics["silver_rows_ready"] == 1

    # Vérifier le résultat Silver nettoyé et dédupliqué
    row = silver_df.first()
    assert row["post_id"] == "p_1"
    assert row["source"] == "reddit"
    assert row["author_id"] == "user_001"
    assert row["text"] == "Super produit ! Top qualité."
    assert row["language"] == "fr"
    assert row["likes_count"] == 42
    assert row["comments_count"] == 0
    assert row["created_date"] == d1

    # Vérifier les 3 raisons de rejet en quarantaine
    reasons = sorted(r["_rejection_reason"] for r in invalid_df.select("_rejection_reason").collect())
    assert reasons == ["empty_clean_text", "invalid_created_at", "negative_likes_count"]

    # Vérifier les contrôles d'intégrité de quality/validation.py
    integrity = validate_silver_dataframe(silver_df)
    assert all(count == 0 for count in integrity.values()), integrity
