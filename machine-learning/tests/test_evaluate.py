"""Tests unitaires du calcul des métriques et de la génération des rapports."""

import json
from pathlib import Path

from models.evaluate import compute_classification_metrics, save_comparison_reports


def test_compute_classification_metrics_perfect_score() -> None:
    y_true = ["negative", "neutral", "positive", "negative", "positive"]
    y_pred = ["negative", "neutral", "positive", "negative", "positive"]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0
    assert metrics["confusion_matrix"]["negative"]["negative"] == 2
    assert metrics["confusion_matrix"]["neutral"]["neutral"] == 1
    assert metrics["confusion_matrix"]["positive"]["positive"] == 2


def test_compute_classification_metrics_with_errors() -> None:
    y_true = ["negative", "negative", "neutral", "positive"]
    y_pred = ["negative", "positive", "neutral", "positive"]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 0.75
    assert metrics["per_class"]["negative"]["recall"] == 0.5
    assert metrics["per_class"]["negative"]["precision"] == 1.0
    assert metrics["per_class"]["positive"]["precision"] == 0.5
    assert metrics["per_class"]["positive"]["recall"] == 1.0
    assert metrics["confusion_matrix"]["negative"]["positive"] == 1


def test_save_comparison_reports_creates_json_csv_and_confusion_matrix(tmp_path: Path) -> None:
    metrics = compute_classification_metrics(
        ["negative", "neutral", "positive"],
        ["negative", "neutral", "positive"],
    )
    results = [
        {
            "model_name": "logistic_regression",
            "split": "test",
            "train_time_s": 1.25,
            "metrics": metrics,
            "is_best": True,
        }
    ]
    json_path, csv_path = save_comparison_reports(results, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()
    cm_path = tmp_path / "confusion_matrix_logistic_regression.json"
    assert cm_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed[0]["is_best"] is True
    assert "logistic_regression" in csv_path.read_text(encoding="utf-8")

