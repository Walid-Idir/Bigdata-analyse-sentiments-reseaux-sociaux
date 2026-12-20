"""Tests de validation des configurations BI, Monitoring, Prometheus, Grafana & Docker."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import yaml

GOLD_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = GOLD_ROOT.parent


def test_prometheus_config_and_alert_rules_valid():
    prom_cfg = yaml.safe_load(
        (GOLD_ROOT / "monitoring" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    )
    job_names = {c["job_name"] for c in prom_cfg["scrape_configs"]}
    assert "gold_sentiment_metrics" in job_names

    rules = yaml.safe_load(
        (GOLD_ROOT / "monitoring" / "prometheus" / "alert_rules.yml").read_text(encoding="utf-8")
    )
    alert_names = {r["alert"] for g in rules["groups"] for r in g["rules"]}
    assert "CriticalNegativeSentimentAnomaly" in alert_names
    assert "HighNegativeSentimentRatioBySource" in alert_names
    assert "GoldMetricsExporterDown" in alert_names


def test_grafana_provisioning_and_dashboard_valid():
    ds = yaml.safe_load(
        (
            GOLD_ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "datasources.yml"
        ).read_text(encoding="utf-8")
    )
    ds_uids = {d["uid"] for d in ds["datasources"]}
    assert {"prometheus_ds", "postgres_gold_ds"} <= ds_uids

    dash_cfg = yaml.safe_load(
        (
            GOLD_ROOT / "monitoring" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
        ).read_text(encoding="utf-8")
    )
    assert len(dash_cfg["providers"]) >= 1

    dashboard = json.loads(
        (
            GOLD_ROOT
            / "monitoring"
            / "grafana"
            / "provisioning"
            / "dashboards"
            / "json"
            / "sentiment_platform_overview.json"
        ).read_text(encoding="utf-8")
    )
    assert dashboard["uid"] == "sentiment-platform-overview"
    assert len(dashboard["panels"]) >= 8


def test_superset_files_and_sql_queries_valid():
    for py_name in ("superset_config.py", "bootstrap_superset.py"):
        src = (GOLD_ROOT / "superset" / py_name).read_text(encoding="utf-8")
        ast.parse(src, filename=py_name)

    sql_text = (GOLD_ROOT / "superset" / "sql" / "kpi_queries.sql").read_text(encoding="utf-8")
    assert "analytics.v_executive_kpis" in sql_text
    assert "analytics.gold_sentiment_daily" in sql_text
    assert "analytics.gold_anomaly_alerts" in sql_text

    init_sql = (GOLD_ROOT / "warehouse" / "init_warehouse.sql").read_text(encoding="utf-8")
    assert "CREATE DATABASE mlflow" in init_sql
    assert "CREATE DATABASE superset" in init_sql
    assert "CREATE DATABASE airflow" in init_sql
    assert "CREATE SCHEMA IF NOT EXISTS analytics" in init_sql


def test_docker_compose_files_valid():
    standalone = yaml.safe_load((GOLD_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    for svc in ("postgres-bi", "gold-runner", "mlflow", "airflow-webserver", "superset", "prometheus", "grafana"):
        assert svc in standalone["services"]

    unified_path = REPO_ROOT / "docker-compose.yml"
    if unified_path.exists():
        unified = yaml.safe_load(unified_path.read_text(encoding="utf-8"))
        for svc in (
            "kafka",
            "spark-master",
            "spark-worker",
            "ml-runner",
            "postgres-bi",
            "gold-runner",
            "mlflow",
            "airflow-webserver",
            "airflow-scheduler",
            "superset",
            "gold-metrics-exporter",
            "prometheus",
            "grafana",
        ):
            assert svc in unified["services"]
