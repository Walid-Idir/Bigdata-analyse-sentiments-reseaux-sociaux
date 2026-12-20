"""Évaluation détaillée des modèles de classification de sentiments (3 classes).

Fournit :
- Calcul exact d'Accuracy, Precision, Recall, F1-score (weighted & macro).
- Métriques détaillées par classe (`negative`, `neutral`, `positive`).
- Matrice de confusion structurée et export JSON/CSV comparatif.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from config.ml_config import SENTIMENT_LABELS


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Calcule l'ensemble des métriques de classification multiclasse en Python pur."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred doivent avoir la même longueur.")
    total = len(y_true)
    if total == 0:
        raise ValueError("Impossible d'évaluer une liste vide de prédictions.")

    label_list = list(labels)
    matrix: dict[str, dict[str, int]] = {
        true_l: {pred_l: 0 for pred_l in label_list} for true_l in label_list
    }
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in matrix and yp in matrix[yt]:
            matrix[yt][yp] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    weighted_p = weighted_r = weighted_f1 = 0.0
    macro_p = macro_r = macro_f1 = 0.0

    for label in label_list:
        tp = matrix[label][label]
        fn = sum(matrix[label][pred_l] for pred_l in label_list) - tp
        fp = sum(matrix[true_l][label] for true_l in label_list) - tp
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        weighted_p += precision * support
        weighted_r += recall * support
        weighted_f1 += f1 * support
        macro_p += precision
        macro_r += recall
        macro_f1 += f1

    n_classes = len(label_list)
    return {
        "total_samples": total,
        "accuracy": round(correct / total, 4),
        "weighted_precision": round(weighted_p / total, 4),
        "weighted_recall": round(weighted_r / total, 4),
        "weighted_f1": round(weighted_f1 / total, 4),
        "macro_precision": round(macro_p / n_classes, 4),
        "macro_recall": round(macro_r / n_classes, 4),
        "macro_f1": round(macro_f1 / n_classes, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def evaluate_predictions_df(
    predictions_df,
    true_col: str = "sentiment",
    pred_col: str = "predicted_sentiment",
    labels: Sequence[str] = SENTIMENT_LABELS,
) -> dict[str, Any]:
    """Évalue un DataFrame Spark de prédictions via la matrice de confusion agrégée côté Spark."""
    rows = (
        predictions_df.select(true_col, pred_col)
        .groupBy(true_col, pred_col)
        .count()
        .collect()
    )

    label_list = list(labels)
    matrix: dict[str, dict[str, int]] = {
        true_l: {pred_l: 0 for pred_l in label_list} for true_l in label_list
    }
    total = 0
    correct = 0

    for row in rows:
        yt = str(row[true_col])
        yp = str(row[pred_col])
        cnt = int(row["count"])
        total += cnt
        if yt == yp:
            correct += cnt
        if yt in matrix and yp in matrix[yt]:
            matrix[yt][yp] += cnt

    if total == 0:
        raise ValueError("DataFrame de prédictions vide.")

    per_class: dict[str, dict[str, float | int]] = {}
    weighted_p = weighted_r = weighted_f1 = 0.0
    macro_p = macro_r = macro_f1 = 0.0

    for label in label_list:
        tp = matrix[label][label]
        fn = sum(matrix[label][p] for p in label_list) - tp
        fp = sum(matrix[t][label] for t in label_list) - tp
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        weighted_p += precision * support
        weighted_r += recall * support
        weighted_f1 += f1 * support
        macro_p += precision
        macro_r += recall
        macro_f1 += f1

    n_classes = len(label_list)
    return {
        "total_samples": total,
        "accuracy": round(correct / total, 4),
        "weighted_precision": round(weighted_p / total, 4),
        "weighted_recall": round(weighted_r / total, 4),
        "weighted_f1": round(weighted_f1 / total, 4),
        "macro_precision": round(macro_p / n_classes, 4),
        "macro_recall": round(macro_r / n_classes, 4),
        "macro_f1": round(macro_f1 / n_classes, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def save_comparison_reports(
    results: list[dict[str, Any]],
    reports_dir: str | Path,
) -> tuple[Path, Path]:
    """Sauvegarde les résultats comparatifs en JSON et CSV (exploitable pour rapport & BI)."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "model_comparison.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = out_dir / "model_comparison.csv"
    fieldnames = [
        "model_name",
        "split",
        "train_time_s",
        "accuracy",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "total_samples",
        "is_best",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in results:
            metrics = entry["metrics"]
            writer.writerow(
                {
                    "model_name": entry["model_name"],
                    "split": entry.get("split", "test"),
                    "train_time_s": entry.get("train_time_s", 0.0),
                    "accuracy": metrics["accuracy"],
                    "weighted_precision": metrics["weighted_precision"],
                    "weighted_recall": metrics["weighted_recall"],
                    "weighted_f1": metrics["weighted_f1"],
                    "macro_precision": metrics["macro_precision"],
                    "macro_recall": metrics["macro_recall"],
                    "macro_f1": metrics["macro_f1"],
                    "total_samples": metrics["total_samples"],
                    "is_best": entry.get("is_best", False),
                }
            )

    for entry in results:
        cm_path = out_dir / f"confusion_matrix_{entry['model_name']}.json"
        cm_path.write_text(
            json.dumps(
                {
                    "model_name": entry["model_name"],
                    "split": entry.get("split", "test"),
                    "confusion_matrix": entry["metrics"]["confusion_matrix"],
                    "per_class": entry["metrics"]["per_class"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return json_path, csv_path

