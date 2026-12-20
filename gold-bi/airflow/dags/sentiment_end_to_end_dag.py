"""DAG Apache Airflow — Orchestration bout-en-bout de la plateforme Big Data.

Enchaîne de manière idempotente et observable les 3 modules de la plateforme :
  1. [Membre 1 — Data Engineering]
     - Vérification/création des topics Kafka
     - Ingestion multi-sources vers Kafka (`social_posts` + `social_posts_dlq`)
     - Spark Structured Streaming (`availableNow`) Kafka -> Delta Bronze
     - Transformation & déduplication Delta MERGE Bronze -> Silver
     - Contrôle qualité Silver (`quality/validation.py`)
  2. [Membre 2 — Machine Learning / NLP]
     - Inférence Spark MLlib sur Silver -> `social_posts_scored`
     - Extraction des tendances -> `trending_keywords`
     - Détection des pics négatifs -> `sentiment_anomalies`
  3. [Membre 3 — Gold / BI / MLOps / Monitoring]
     - Construction des 6 tables Gold Delta Lake
     - Export vers le Data Mart PostgreSQL (`analytics`) pour Superset & Grafana
     - Synchronisation des métriques & rapports MLflow
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator
from airflow.utils.task_group import TaskGroup

logger = logging.getLogger(__name__)

DE_CONTAINER = os.getenv("DE_SPARK_CONTAINER", "de-spark-master")
ML_CONTAINER = os.getenv("ML_RUNNER_CONTAINER", "ml-sentiment-runner")
GOLD_CONTAINER = os.getenv("GOLD_RUNNER_CONTAINER", "gold-bi-runner")


def _on_failure_callback(context: dict) -> None:
    """Journalise un résumé exploitable en cas d'échec d'une tâche du DAG."""
    ti = context.get("task_instance")
    dag_id = getattr(ti, "dag_id", "unknown")
    task_id = getattr(ti, "task_id", "unknown")
    exc = context.get("exception")
    logger.error(
        "Échec de la tâche Airflow %s.%s : %s",
        dag_id,
        task_id,
        exc,
    )


default_args = {
    "owner": "membre3-gold-bi",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=30),
    "on_failure_callback": _on_failure_callback,
}

with DAG(
    dag_id="sentiment_platform_end_to_end",
    description="Pipeline unifié Big Data : Data Engineering (Kafka/Bronze/Silver) -> ML/NLP -> Gold/BI/Monitoring",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    tags=["big-data", "sentiment", "medallion", "gold-bi", "membre-3"],
    params={
        "source": Param("simulator", type="string", enum=["simulator", "csv", "reddit", "youtube"]),
        "count": Param(40, type="integer", minimum=1, maximum=10000),
        "invalid_ratio": Param(0.1, type="number", minimum=0.0, maximum=0.5),
        "sync_mlflow": Param(True, type="boolean"),
    },
) as dag:
    with TaskGroup(group_id="data_engineering", tooltip="Membre 1 — Kafka, Bronze & Silver") as de_group:
        ensure_kafka_topics = BashOperator(
            task_id="ensure_kafka_topics",
            bash_command=(
                f"docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 {DE_CONTAINER} "
                "python3 /app/kafka/create_topics.py"
            ),
        )

        ingest_to_kafka = BashOperator(
            task_id="ingest_to_kafka",
            bash_command=(
                f"docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 {DE_CONTAINER} "
                "python3 /app/ingestion/producer.py "
                "--source {{ params.source }} "
                "--count {{ params.count }} "
                "--invalid-ratio {{ params.invalid_ratio }}"
            ),
        )

        kafka_to_bronze = BashOperator(
            task_id="kafka_to_bronze",
            bash_command=(
                f"docker exec {DE_CONTAINER} "
                "python3 /app/spark/streaming/kafka_to_bronze.py --trigger-mode availableNow"
            ),
        )

        bronze_to_silver = BashOperator(
            task_id="bronze_to_silver",
            bash_command=(
                f"docker exec {DE_CONTAINER} "
                "python3 /app/spark/transformations/bronze_to_silver.py"
            ),
        )

        validate_silver_quality = BashOperator(
            task_id="validate_silver_quality",
            bash_command=f"docker exec {DE_CONTAINER} python3 /app/quality/validation.py",
        )

        ensure_kafka_topics >> ingest_to_kafka >> kafka_to_bronze >> bronze_to_silver >> validate_silver_quality

    with TaskGroup(group_id="machine_learning", tooltip="Membre 2 — Inférence NLP, Tendances & Anomalies") as ml_group:
        run_ml_inference_and_insights = BashOperator(
            task_id="run_ml_inference_and_insights",
            bash_command=(
                f"docker exec {ML_CONTAINER} python3 -m scripts.run_ml_pipeline "
                "--skip-train "
                "--input-path /data-engineering/lakehouse/silver/social_posts "
                "--input-format delta "
                "--output-format delta"
            ),
        )

    with TaskGroup(group_id="gold_bi_monitoring", tooltip="Membre 3 — Gold, Warehouse BI & MLflow") as gold_group:
        build_gold_tables = BashOperator(
            task_id="build_gold_tables",
            bash_command=(
                f"docker exec {GOLD_CONTAINER} python3 -m gold.aggregations "
                "--input-format delta --output-format delta"
            ),
        )

        export_gold_to_postgres = BashOperator(
            task_id="export_gold_to_postgres",
            bash_command=(
                f"docker exec {GOLD_CONTAINER} python3 -m gold.export_to_warehouse "
                "--input-format delta"
            ),
        )

        sync_mlflow_tracking = BashOperator(
            task_id="sync_mlflow_tracking",
            bash_command=(
                f"if [ '{{{{ params.sync_mlflow }}}}' = 'True' ]; then "
                f"docker exec {GOLD_CONTAINER} python3 -m mlflow_ops.sync_experiments --allow-offline; "
                "else echo 'Sync MLflow désactivée par paramètre'; fi"
            ),
        )

        build_gold_tables >> [export_gold_to_postgres, sync_mlflow_tracking]

    de_group >> ml_group >> gold_group
