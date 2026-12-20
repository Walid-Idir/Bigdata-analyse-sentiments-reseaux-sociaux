"""DAG Apache Airflow — Réentraînement planifié des modèles NLP + Suivi MLflow.

Exécuté chaque semaine (`@weekly`) ou à la demande :
  1. Entraîne et compare les modèles Spark MLlib du Membre 2 avec journalisation
     directe sur le serveur MLflow centralisé (`http://mlflow:5000`).
  2. Synchronise les rapports consolidés (Spark MLlib + Transformers) dans MLflow
     et met à jour le registre de modèles (`social-sentiment-classifier`).
  3. Relance la couche Gold et le rafraîchissement Data Mart PostgreSQL.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

ML_CONTAINER = os.getenv("ML_RUNNER_CONTAINER", "ml-sentiment-runner")
GOLD_CONTAINER = os.getenv("GOLD_RUNNER_CONTAINER", "gold-bi-runner")
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

default_args = {
    "owner": "membre3-mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=1),
}

with DAG(
    dag_id="sentiment_ml_retraining_mlflow",
    description="Réentraînement périodique Spark MLlib + Tracking/Registry MLflow + rafraîchissement Gold",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "mlflow", "retraining", "membre-3"],
    params={
        "fast_mode": Param(True, type="boolean"),
        "refresh_data": Param(False, type="boolean"),
    },
) as dag:
    retrain_spark_models = BashOperator(
        task_id="retrain_spark_models",
        bash_command=(
            f"docker exec "
            f"-e MLFLOW_ENABLED=true "
            f"-e MLFLOW_TRACKING_URI={MLFLOW_URI} "
            f"{ML_CONTAINER} python3 -m scripts.run_ml_pipeline "
            "{% if params.fast_mode %}--fast {% endif %}"
            "{% if params.refresh_data %}--refresh-data {% endif %}"
            "--skip-inference"
        ),
    )

    sync_reports_to_mlflow = BashOperator(
        task_id="sync_reports_to_mlflow",
        bash_command=(
            f"docker exec {GOLD_CONTAINER} python3 -m mlflow_ops.sync_experiments --allow-offline"
        ),
    )

    refresh_gold_after_retrain = BashOperator(
        task_id="refresh_gold_after_retrain",
        bash_command=(
            f"docker exec {GOLD_CONTAINER} python3 -m scripts.run_gold_pipeline "
            "--input-format delta --output-format delta --skip-mlflow-sync"
        ),
    )

    retrain_spark_models >> sync_reports_to_mlflow >> refresh_gold_after_retrain
