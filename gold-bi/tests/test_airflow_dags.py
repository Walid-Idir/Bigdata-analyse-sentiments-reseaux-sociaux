"""Tests de validation syntaxique et structurelle des DAGs Apache Airflow (Membre 3)."""

from __future__ import annotations

import ast
from pathlib import Path

DAGS_DIR = Path(__file__).resolve().parent.parent / "airflow" / "dags"


def test_all_airflow_dags_parse_cleanly():
    dag_files = sorted(DAGS_DIR.glob("*.py"))
    assert len(dag_files) >= 2

    for dag_file in dag_files:
        source = dag_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(dag_file))
        assert tree is not None


def test_end_to_end_dag_contains_all_three_members():
    content = (DAGS_DIR / "sentiment_end_to_end_dag.py").read_text(encoding="utf-8")
    assert 'dag_id="sentiment_platform_end_to_end"' in content
    assert 'group_id="data_engineering"' in content
    assert 'group_id="machine_learning"' in content
    assert 'group_id="gold_bi_monitoring"' in content
    assert "kafka_to_bronze" in content
    assert "bronze_to_silver" in content
    assert "run_ml_pipeline" in content
    assert "gold.aggregations" in content
    assert "gold.export_to_warehouse" in content
    assert "mlflow_ops.sync_experiments" in content
    assert "de_group >> ml_group >> gold_group" in content


def test_ml_retraining_dag_structure():
    content = (DAGS_DIR / "ml_retraining_dag.py").read_text(encoding="utf-8")
    assert 'dag_id="sentiment_ml_retraining_mlflow"' in content
    assert 'schedule="@weekly"' in content
    assert "retrain_spark_models" in content
    assert "mlflow_ops.sync_experiments" in content
    assert "refresh_gold_after_retrain" in content
