"""Fabrique centralisée de SparkSession configurée pour Delta Lake 3.2.1 et Kafka 3.5.3.

Garantit :
- Extensions et catalogue Delta Lake activés.
- Packages Maven alignés (Spark 3.5.3 / Scala 2.12 / Delta 3.2.1).
- Cache Ivy partagé (`/tmp/.ivy2`) pour éviter de retélécharger les JARs à chaque exécution.
- Fuseau horaire UTC strict pour toutes les opérations de dates/timestamps.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from pyspark.sql import SparkSession

from monitoring.logging_config import get_logger

load_dotenv()
logger = get_logger(__name__)

DELTA_PACKAGE = "io.delta:delta-spark_2.12:3.2.1"
KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"


def create_spark_session(
    app_name: str | None = None,
    master: str | None = None,
    include_kafka: bool = True,
    shuffle_partitions: int = 4,
) -> SparkSession:
    """Construit et retourne une `SparkSession` prête pour Delta Lake (et Kafka)."""
    resolved_app = app_name or os.getenv("SPARK_APP_NAME", "social-sentiment-data-engineering")
    resolved_master = master or os.getenv("SPARK_EXECUTION_MASTER", "local[*]")

    packages = [DELTA_PACKAGE]
    if include_kafka:
        packages.append(KAFKA_PACKAGE)

    ivy_dir = os.getenv("SPARK_IVY_DIR", "/tmp/.ivy2")

    builder = (
        SparkSession.builder.appName(resolved_app)
        .master(resolved_master)
        .config("spark.jars.packages", ",".join(packages))
        .config("spark.jars.ivy", ivy_dir)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.databricks.delta.schema.autoMerge.enabled", "true")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(os.getenv("SPARK_LOG_LEVEL", "WARN"))

    logger.info(
        "SparkSession initialisée",
        extra={
            "app_name": resolved_app,
            "master": resolved_master,
            "spark_version": spark.version,
            "packages": packages,
        },
    )
    return spark
