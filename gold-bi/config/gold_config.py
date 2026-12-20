"""Configuration centralisée du module Gold / BI / Orchestration / Monitoring (Membre 3).

Aligne les chemins d'entrée avec :
- Membre 1 (`data-engineering/lakehouse/silver/`)
- Membre 2 (`machine-learning/lakehouse/ml/` et `machine-learning/artifacts/`)

Et expose les chemins de sortie Gold Delta Lake, PostgreSQL Analytics, MLflow,
Superset et Prometheus/Grafana.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent

# Version Delta Lake alignée avec Membres 1 & 2 (Spark 3.5.3 + Delta 3.2.1)
DELTA_PACKAGE = "io.delta:delta-spark_2.12:3.2.1"

GOLD_TABLE_NAMES: tuple[str, ...] = (
    "gold_sentiment_daily",
    "gold_sentiment_hourly",
    "gold_source_performance",
    "gold_trending_topics",
    "gold_anomaly_alerts",
    "gold_pipeline_health",
)


def _default_warehouse_uri() -> str:
    explicit = os.getenv("WAREHOUSE_SQLALCHEMY_URI")
    if explicit:
        return explicit
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER", "sentiment_admin")
    password = os.getenv("POSTGRES_PASSWORD", "sentiment_pass")
    db = os.getenv("POSTGRES_ANALYTICS_DB", "sentiment_analytics")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


@dataclass(frozen=True)
class GoldConfig:
    """Paramètres runtime du pipeline Gold, Warehouse BI, MLflow et Monitoring."""

    # Spark
    spark_app_name: str = field(
        default_factory=lambda: os.getenv("SPARK_APP_NAME", "social-sentiment-gold-bi")
    )
    spark_master: str = field(
        default_factory=lambda: os.getenv("SPARK_EXECUTION_MASTER", "local[2]")
    )
    spark_log_level: str = field(default_factory=lambda: os.getenv("SPARK_LOG_LEVEL", "WARN"))
    spark_ivy_dir: str = field(default_factory=lambda: os.getenv("SPARK_IVY_DIR", "/tmp/.ivy2"))
    shuffle_partitions: int = field(
        default_factory=lambda: int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "4"))
    )

    # Entrées Silver (Membre 1) — optionnelles pour métriques de santé / quarantaine
    silver_input_path: str = field(
        default_factory=lambda: os.getenv(
            "SILVER_INPUT_PATH",
            str(REPO_ROOT / "data-engineering" / "lakehouse" / "silver" / "social_posts"),
        )
    )
    quarantine_input_path: str = field(
        default_factory=lambda: os.getenv(
            "QUARANTINE_INPUT_PATH",
            str(REPO_ROOT / "data-engineering" / "lakehouse" / "silver" / "social_posts_quarantine"),
        )
    )

    # Entrées ML (Membre 2)
    scored_input_path: str = field(
        default_factory=lambda: os.getenv(
            "SCORED_INPUT_PATH",
            str(REPO_ROOT / "machine-learning" / "lakehouse" / "ml" / "social_posts_scored"),
        )
    )
    trends_input_path: str = field(
        default_factory=lambda: os.getenv(
            "TRENDS_INPUT_PATH",
            str(REPO_ROOT / "machine-learning" / "lakehouse" / "ml" / "trending_keywords"),
        )
    )
    anomalies_input_path: str = field(
        default_factory=lambda: os.getenv(
            "ANOMALIES_INPUT_PATH",
            str(REPO_ROOT / "machine-learning" / "lakehouse" / "ml" / "sentiment_anomalies"),
        )
    )
    ml_reports_dir: str = field(
        default_factory=lambda: os.getenv(
            "ML_REPORTS_DIR",
            str(REPO_ROOT / "machine-learning" / "artifacts" / "reports"),
        )
    )
    ml_models_dir: str = field(
        default_factory=lambda: os.getenv(
            "ML_MODELS_DIR",
            str(REPO_ROOT / "machine-learning" / "artifacts" / "models"),
        )
    )

    # Sorties Gold Delta Lake (Membre 3)
    gold_base_path: str = field(
        default_factory=lambda: os.getenv(
            "GOLD_BASE_PATH",
            str(PROJECT_ROOT / "lakehouse" / "gold"),
        )
    )

    # PostgreSQL Analytics Data Mart (Superset & Grafana)
    warehouse_uri: str = field(default_factory=_default_warehouse_uri)
    analytics_schema: str = field(
        default_factory=lambda: os.getenv("ANALYTICS_SCHEMA", "analytics")
    )

    # MLflow centralisé
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    mlflow_experiment_name: str = field(
        default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "social-sentiment-analysis")
    )
    mlflow_model_registry_name: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_MODEL_REGISTRY_NAME", "social-sentiment-classifier"
        )
    )

    # Monitoring / Prometheus
    metrics_exporter_port: int = field(
        default_factory=lambda: int(os.getenv("METRICS_EXPORTER_PORT", "9108"))
    )
    metrics_refresh_interval: int = field(
        default_factory=lambda: int(os.getenv("METRICS_REFRESH_INTERVAL_SECONDS", "30"))
    )
    metrics_snapshot_path: str = field(
        default_factory=lambda: os.getenv(
            "METRICS_SNAPSHOT_PATH",
            str(PROJECT_ROOT / "monitoring" / "snapshots" / "gold_metrics_snapshot.json"),
        )
    )

    def gold_table_path(self, table_name: str) -> str:
        """Retourne le chemin complet d'une table Gold Delta Lake."""
        return str(Path(self.gold_base_path) / table_name)


def get_config() -> GoldConfig:
    """Instancie la configuration Gold courante depuis l'environnement."""
    return GoldConfig()
