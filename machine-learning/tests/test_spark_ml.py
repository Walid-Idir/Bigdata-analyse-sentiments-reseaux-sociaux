"""Tests d'intégration PySpark MLlib (exécutés automatiquement si PySpark est disponible)."""

from pathlib import Path

import pytest

pyspark = pytest.importorskip("pyspark")

from config.ml_config import MLConfig
from data.sample_data import generate_silver_like_posts, write_sample_training_csv
from models.train_and_evaluate import train_and_compare


def test_spark_mllib_train_and_compare_smoke(tmp_path: Path) -> None:
    train_csv = write_sample_training_csv(tmp_path / "train.csv", per_lang_per_class=25, seed=42)
    cfg = MLConfig(
        spark_master="local[1]",
        training_data_path=str(train_csv),
        models_dir=str(tmp_path / "models"),
        reports_dir=str(tmp_path / "reports"),
        mlflow_enabled=False,
        vocab_size=2000,
        min_df=1.0,
        cv_folds=2,
    )
    metadata = train_and_compare(
        config=cfg,
        training_csv=train_csv,
        fast_mode=True,
        models_filter=["naive_bayes", "logistic_regression"],
    )
    assert metadata["model_name"] in {"naive_bayes", "logistic_regression"}
    assert (tmp_path / "models" / "best_sentiment_model").exists()
    assert (tmp_path / "models" / "metadata.json").exists()
    assert (tmp_path / "reports" / "model_comparison.csv").exists()
    assert metadata["metrics"]["accuracy"] >= 0.5

