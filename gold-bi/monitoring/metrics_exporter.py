"""Exportateur Prometheus pour la plateforme Big Data d'Analyse des Sentiments (Membre 3).

Collecte périodiquement les indicateurs métier et techniques depuis :
  1. Le Data Mart PostgreSQL (`analytics.gold_*`) s'il est joignable, OU
  2. Le snapshot JSON généré par la couche Gold (`gold_metrics_snapshot.json`) en repli.

Expose sur `http://0.0.0.0:9108/metrics` :
  - `sentiment_posts_total{source, sentiment}`
  - `sentiment_net_score{source}`
  - `sentiment_negative_ratio{source}`
  - `sentiment_global_net_score`
  - `sentiment_avg_confidence`
  - `sentiment_anomalies_active{severity}`
  - `sentiment_pipeline_quarantine_ratio`
  - `sentiment_pipeline_ml_coverage_ratio`
  - `sentiment_pipeline_status_code` (0=healthy, 1=warning, 2=degraded)
  - `sentiment_gold_last_refresh_timestamp_seconds`
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Gauge, generate_latest, start_http_server
from sqlalchemy import create_engine, text

from config.gold_config import GoldConfig, get_config
from config.logging_config import get_logger

logger = get_logger(__name__)

STATUS_CODE_MAP: dict[str, int] = {
    "healthy": 0,
    "warning": 1,
    "degraded": 2,
}


def load_metrics_from_snapshot(snapshot_path: str | Path) -> dict[str, Any]:
    """Charge les indicateurs Gold depuis le fichier snapshot JSON."""
    p = Path(snapshot_path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_metrics_from_warehouse(warehouse_uri: str, schema: str = "analytics") -> dict[str, Any]:
    """Lit les dernières métriques Gold directement depuis PostgreSQL (ou SQLite)."""
    engine = create_engine(warehouse_uri, future=True)
    prefix = f"{schema}." if engine.dialect.name == "postgresql" else ""
    try:
        with engine.connect() as conn:
            health_row = conn.execute(
                text(f"SELECT * FROM {prefix}gold_pipeline_health ORDER BY computed_at DESC LIMIT 1")
            ).mappings().first()
            source_rows = conn.execute(
                text(f"SELECT * FROM {prefix}gold_source_performance")
            ).mappings().all()
            anomaly_rows = conn.execute(
                text(f"SELECT * FROM {prefix}gold_anomaly_alerts")
            ).mappings().all()
        return {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pipeline_health": dict(health_row) if health_row else {},
            "source_performance": [dict(r) for r in source_rows],
            "anomaly_alerts": [dict(r) for r in anomaly_rows],
        }
    finally:
        engine.dispose()


def build_prometheus_registry(metrics_payload: dict[str, Any]) -> CollectorRegistry:
    """Construit un `CollectorRegistry` Prometheus peuplé à partir d'un payload Gold."""
    registry = CollectorRegistry()

    posts_gauge = Gauge(
        "sentiment_posts_total",
        "Nombre de posts analysés par source et classe de sentiment",
        ["source", "sentiment"],
        registry=registry,
    )
    net_score_gauge = Gauge(
        "sentiment_net_score",
        "Net Sentiment Score (-100 à +100) par source",
        ["source"],
        registry=registry,
    )
    neg_ratio_gauge = Gauge(
        "sentiment_negative_ratio",
        "Ratio de posts négatifs (0 à 1) par source",
        ["source"],
        registry=registry,
    )
    global_net_gauge = Gauge(
        "sentiment_global_net_score",
        "Net Sentiment Score global sur l'ensemble de la plateforme",
        registry=registry,
    )
    avg_conf_gauge = Gauge(
        "sentiment_avg_confidence",
        "Confiance moyenne du modèle NLP actif",
        registry=registry,
    )
    anomalies_gauge = Gauge(
        "sentiment_anomalies_active",
        "Nombre d'anomalies de sentiment actives par sévérité",
        ["severity"],
        registry=registry,
    )
    quarantine_ratio_gauge = Gauge(
        "sentiment_pipeline_quarantine_ratio",
        "Ratio de lignes mises en quarantaine lors du passage Bronze -> Silver",
        registry=registry,
    )
    ml_coverage_gauge = Gauge(
        "sentiment_pipeline_ml_coverage_ratio",
        "Taux de couverture ML (posts scorés / posts Silver)",
        registry=registry,
    )
    status_code_gauge = Gauge(
        "sentiment_pipeline_status_code",
        "Statut global du pipeline (0=healthy, 1=warning, 2=degraded)",
        registry=registry,
    )
    last_refresh_gauge = Gauge(
        "sentiment_gold_last_refresh_timestamp_seconds",
        "Horodatage Unix du dernier rafraîchissement des métriques Gold",
        registry=registry,
    )

    health = metrics_payload.get("pipeline_health") or {}
    sources = metrics_payload.get("source_performance") or []
    alerts = metrics_payload.get("anomaly_alerts") or []

    for src in sources:
        source_name = str(src.get("source", "unknown"))
        total = max(1, int(src.get("total_posts", 0)))
        pos = int(src.get("positive_count", 0))
        neu = int(src.get("neutral_count", 0))
        neg = int(src.get("negative_count", 0))

        posts_gauge.labels(source=source_name, sentiment="positive").set(pos)
        posts_gauge.labels(source=source_name, sentiment="neutral").set(neu)
        posts_gauge.labels(source=source_name, sentiment="negative").set(neg)
        net_score_gauge.labels(source=source_name).set(float(src.get("net_sentiment_score", 0.0)))
        neg_ratio_gauge.labels(source=source_name).set(round(neg / total, 4))

    crit = sum(1 for a in alerts if str(a.get("severity", "")).lower() == "critical" and a.get("is_anomaly"))
    warn = sum(1 for a in alerts if str(a.get("severity", "")).lower() == "warning" and a.get("is_anomaly"))
    anomalies_gauge.labels(severity="critical").set(crit)
    anomalies_gauge.labels(severity="warning").set(warn)

    global_net_gauge.set(float(health.get("global_net_sentiment_score", 0.0)))
    avg_conf_gauge.set(float(health.get("global_avg_confidence", 0.0)))
    quarantine_ratio_gauge.set(float(health.get("quarantine_ratio", 0.0)))
    ml_coverage_gauge.set(float(health.get("ml_coverage_ratio", 0.0)))
    status_str = str(health.get("pipeline_status", "healthy")).lower()
    status_code_gauge.set(STATUS_CODE_MAP.get(status_str, 0))
    last_refresh_gauge.set(time.time())

    return registry


def collect_latest_payload(config: GoldConfig) -> dict[str, Any]:
    """Tente de lire PostgreSQL puis bascule sur le snapshot JSON en cas d'indisponibilité."""
    try:
        payload = load_metrics_from_warehouse(config.warehouse_uri, config.analytics_schema)
        if payload.get("pipeline_health") or payload.get("source_performance"):
            return payload
    except Exception as exc:
        logger.debug("Repli sur snapshot JSON (warehouse indisponible)", extra={"error": str(exc)})
    return load_metrics_from_snapshot(config.metrics_snapshot_path)


def render_metrics_text(config: GoldConfig) -> str:
    """Retourne les métriques courantes au format texte Prometheus."""
    payload = collect_latest_payload(config)
    registry = build_prometheus_registry(payload)
    return generate_latest(registry).decode("utf-8")


def serve_forever(config: GoldConfig) -> None:
    """Démarre le serveur HTTP Prometheus et rafraîchit périodiquement le registre."""
    # Pour servir sur un registre mis à jour dynamiquement, on expose un CustomCollector
    from prometheus_client import REGISTRY

    class _GoldCollector:
        def collect(self):
            payload = collect_latest_payload(config)
            reg = build_prometheus_registry(payload)
            yield from reg.collect()

    REGISTRY.register(_GoldCollector())
    start_http_server(config.metrics_exporter_port)
    logger.info(
        "Exportateur Prometheus Gold démarré",
        extra={"port": config.metrics_exporter_port},
    )
    while True:
        time.sleep(config.metrics_refresh_interval)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exportateur Prometheus des métriques Gold (Membre 3).")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Affiche les métriques au format Prometheus et quitte immédiatement.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    if args.once:
        print(render_metrics_text(cfg))
    else:
        serve_forever(cfg)


if __name__ == "__main__":
    main()
