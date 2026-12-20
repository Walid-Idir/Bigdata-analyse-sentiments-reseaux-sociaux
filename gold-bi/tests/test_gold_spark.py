"""Test d'intégration Spark pour la construction de la couche Gold (Membre 3).

S'exécute automatiquement dès que PySpark est disponible (ex. conteneur `gold-bi-runner`).
"""

from __future__ import annotations

import importlib.util

import pytest

if importlib.util.find_spec("pyspark") is None:
    pytest.skip("PySpark indisponible dans l'environnement local", allow_module_level=True)

from config.gold_config import GOLD_TABLE_NAMES, GoldConfig
from config.spark_session import create_spark_session
from gold.aggregations import build_gold_tables_spark


def test_build_gold_tables_spark_parquet(tmp_path):
    cfg = GoldConfig(
        spark_master="local[1]",
        shuffle_partitions=1,
        scored_input_path=str(tmp_path / "ml" / "social_posts_scored"),
        trends_input_path=str(tmp_path / "ml" / "trending_keywords"),
        anomalies_input_path=str(tmp_path / "ml" / "sentiment_anomalies"),
        silver_input_path=str(tmp_path / "silver" / "social_posts"),
        quarantine_input_path=str(tmp_path / "silver" / "quarantine"),
        gold_base_path=str(tmp_path / "gold"),
        metrics_snapshot_path=str(tmp_path / "snapshot.json"),
    )

    spark = create_spark_session(config=cfg, enable_delta=False)
    scored_df = spark.createDataFrame(
        [
            (
                "p1",
                "reddit",
                "u1",
                "fr",
                "2026-05-01",
                "2026-05-01T10:00:00Z",
                35,
                8,
                2,
                "positive",
                1.0,
                0.91,
                "logistic_regression",
                "v2",
            ),
            (
                "p2",
                "youtube",
                "u2",
                "en",
                "2026-05-01",
                "2026-05-01T11:00:00Z",
                45,
                1,
                0,
                "negative",
                -1.0,
                0.86,
                "logistic_regression",
                "v2",
            ),
        ],
        [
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
        ],
    )
    scored_df.write.mode("overwrite").parquet(cfg.scored_input_path)

    summary = build_gold_tables_spark(cfg, input_format="parquet", output_format="parquet")
    assert set(summary["tables"].keys()) == set(GOLD_TABLE_NAMES)
    assert summary["tables"]["gold_source_performance"] == 2
    assert summary["tables"]["gold_pipeline_health"] == 1
    assert (tmp_path / "snapshot.json").exists()
