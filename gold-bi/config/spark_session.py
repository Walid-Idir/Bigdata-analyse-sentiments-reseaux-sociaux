"""Fabrique centralisée de SparkSession configurée pour la couche Gold + Delta Lake 3.2.1."""

from __future__ import annotations

from typing import TYPE_CHECKING

from config.gold_config import DELTA_PACKAGE, GoldConfig, get_config
from config.logging_config import get_logger

if TYPE_CHECKING:
    from pyspark.sql import SparkSession

logger = get_logger(__name__)


def create_spark_session(
    config: GoldConfig | None = None,
    app_name: str | None = None,
    master: str | None = None,
    enable_delta: bool = True,
) -> "SparkSession":
    """Construit et retourne une `SparkSession` prête pour les agrégations Gold."""
    from pyspark.sql import SparkSession

    cfg = config or get_config()
    resolved_app = app_name or cfg.spark_app_name
    resolved_master = master or cfg.spark_master

    builder = (
        SparkSession.builder.appName(resolved_app)
        .master(resolved_master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(cfg.shuffle_partitions))
    )

    if enable_delta:
        builder = (
            builder.config("spark.jars.packages", DELTA_PACKAGE)
            .config("spark.jars.ivy", cfg.spark_ivy_dir)
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
            .config(
                "spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog",
            )
            .config("spark.databricks.delta.schema.autoMerge.enabled", "true")
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(cfg.spark_log_level)

    logger.info(
        "SparkSession Gold initialisée",
        extra={
            "app_name": resolved_app,
            "master": resolved_master,
            "spark_version": spark.version,
            "delta_enabled": enable_delta,
        },
    )
    return spark
