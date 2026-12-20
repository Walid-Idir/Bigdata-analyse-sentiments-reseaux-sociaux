"""Configuration centralisée du module Data Science / Machine Learning (Membre 2).

Aligne les chemins, constantes de labels, hyperparamètres et seuils métier
avec le contrat Silver du Membre 1 (`data-engineering/`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Labels canoniques (ordre fixe : 0=negative, 1=neutral, 2=positive)
SENTIMENT_LABELS: tuple[str, ...] = ("negative", "neutral", "positive")
LABEL_TO_INDEX: dict[str, int] = {label: idx for idx, label in enumerate(SENTIMENT_LABELS)}
INDEX_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(SENTIMENT_LABELS)}
# Score numérique métier (-1 négatif, 0 neutre, +1 positif) pour les agrégations BI
SENTIMENT_POLARITY_SCORE: dict[str, float] = {
    "negative": -1.0,
    "neutral": 0.0,
    "positive": 1.0,
}

# Versions alignées avec `data-engineering/spark/spark_session.py`
DELTA_PACKAGE = "io.delta:delta-spark_2.12:3.2.1"


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MLConfig:
    """Paramètres runtime du pipeline NLP / ML / Tendances / Anomalies."""

    # Spark
    spark_app_name: str = field(
        default_factory=lambda: os.getenv("SPARK_APP_NAME", "social-sentiment-ml")
    )
    spark_master: str = field(
        default_factory=lambda: os.getenv("SPARK_EXECUTION_MASTER", "local[*]")
    )
    spark_log_level: str = field(default_factory=lambda: os.getenv("SPARK_LOG_LEVEL", "WARN"))
    spark_ivy_dir: str = field(default_factory=lambda: os.getenv("SPARK_IVY_DIR", "/tmp/.ivy2"))
    shuffle_partitions: int = field(
        default_factory=lambda: int(os.getenv("SPARK_SHUFFLE_PARTITIONS", "4"))
    )

    # Entrée Silver (Membre 1)
    silver_input_path: str = field(
        default_factory=lambda: os.getenv(
            "SILVER_INPUT_PATH",
            str(PROJECT_ROOT.parent / "data-engineering" / "lakehouse" / "silver" / "social_posts"),
        )
    )

    # Sorties ML / pré-Gold (Membre 3)
    scored_output_path: str = field(
        default_factory=lambda: os.getenv(
            "SCORED_OUTPUT_PATH", str(PROJECT_ROOT / "lakehouse" / "ml" / "social_posts_scored")
        )
    )
    trends_output_path: str = field(
        default_factory=lambda: os.getenv(
            "TRENDS_OUTPUT_PATH", str(PROJECT_ROOT / "lakehouse" / "ml" / "trending_keywords")
        )
    )
    anomalies_output_path: str = field(
        default_factory=lambda: os.getenv(
            "ANOMALIES_OUTPUT_PATH", str(PROJECT_ROOT / "lakehouse" / "ml" / "sentiment_anomalies")
        )
    )

    # Datasets & artefacts
    training_data_path: str = field(
        default_factory=lambda: os.getenv(
            "TRAINING_DATA_PATH",
            str(PROJECT_ROOT / "data" / "training" / "sentiment_train_fr_en.csv"),
        )
    )
    models_dir: str = field(
        default_factory=lambda: os.getenv("MODELS_DIR", str(PROJECT_ROOT / "artifacts" / "models"))
    )
    reports_dir: str = field(
        default_factory=lambda: os.getenv("REPORTS_DIR", str(PROJECT_ROOT / "artifacts" / "reports"))
    )

    # NLP & entraînement
    random_seed: int = field(default_factory=lambda: int(os.getenv("ML_RANDOM_SEED", "42")))
    vocab_size: int = field(default_factory=lambda: int(os.getenv("ML_VOCAB_SIZE", "25000")))
    min_df: float = field(default_factory=lambda: float(os.getenv("ML_MIN_DF", "2")))
    use_bigrams: bool = field(default_factory=lambda: _env_bool("ML_USE_BIGRAMS", True))
    cv_folds: int = field(default_factory=lambda: int(os.getenv("ML_CV_FOLDS", "3")))
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Détection d'anomalies
    anomaly_window: str = field(default_factory=lambda: os.getenv("ANOMALY_WINDOW", "day"))
    anomaly_zscore_warning: float = field(
        default_factory=lambda: float(os.getenv("ANOMALY_ZSCORE_WARNING", "1.8"))
    )
    anomaly_zscore_critical: float = field(
        default_factory=lambda: float(os.getenv("ANOMALY_ZSCORE_CRITICAL", "2.5"))
    )
    anomaly_min_negative_ratio: float = field(
        default_factory=lambda: float(os.getenv("ANOMALY_MIN_NEGATIVE_RATIO", "0.40"))
    )
    anomaly_min_posts_in_window: int = field(
        default_factory=lambda: int(os.getenv("ANOMALY_MIN_POSTS_IN_WINDOW", "5"))
    )

    # MLflow (optionnel)
    mlflow_enabled: bool = field(default_factory=lambda: _env_bool("MLFLOW_ENABLED", True))
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_TRACKING_URI", f"file:{PROJECT_ROOT / 'mlruns'}"
        )
    )
    mlflow_experiment_name: str = field(
        default_factory=lambda: os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "social-sentiment-classification"
        )
    )


def get_config() -> MLConfig:
    """Retourne une instance `MLConfig` initialisée depuis l'environnement."""
    return MLConfig()

