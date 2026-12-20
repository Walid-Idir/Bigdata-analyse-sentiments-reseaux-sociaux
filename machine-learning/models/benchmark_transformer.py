"""Benchmark bonus : comparaison Spark MLlib (TF-IDF) vs Transformer multilingue (XLM-RoBERTa).

Modèle par défaut : `cardiffnlp/twitter-xlm-roberta-base-sentiment`
(multilingue : français, anglais, espagnol, arabe, etc.).

Mesure sur le même jeu de test (ou un sous-échantillon stratifié via `--max-samples`) :
- Qualité : Accuracy, Precision, Recall, Weighted F1, Macro F1, matrice de confusion.
- Performance Big Data : temps total d'inférence, débit (posts/s), latence moyenne (ms/post).

Produit :
- `artifacts/reports/transformer_benchmark.json`
- `artifacts/reports/confusion_matrix_xlm_roberta.json`
- `artifacts/reports/ml_vs_transformer_comparison.csv`
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.ml_config import MLConfig, SENTIMENT_LABELS, get_config
from models.evaluate import compute_classification_metrics

logger = get_logger(__name__)

DEFAULT_MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

_HF_LABEL_MAP = {
    "negative": "negative",
    "label_0": "negative",
    "neg": "negative",
    "neutral": "neutral",
    "label_1": "neutral",
    "neu": "neutral",
    "positive": "positive",
    "label_2": "positive",
    "pos": "positive",
}


def normalize_transformer_label(raw_label: str) -> str:
    """Uniformise le label renvoyé par un pipeline HuggingFace vers `negative|neutral|positive`.

    Supporte :
    - Labels explicites (`positive`, `neutral`, `negative`, `LABEL_0/1/2`)
    - Notes en étoiles (`1 star`, `2 stars` -> negative ; `3 stars` -> neutral ; `4/5 stars` -> positive)
    - Échelles 5 classes (`very negative`, `very positive`, etc.)
    """
    key = str(raw_label).strip().lower()
    if key in _HF_LABEL_MAP:
        return _HF_LABEL_MAP[key]
    if "star" in key:
        for digit in ("1", "2", "3", "4", "5"):
            if key.startswith(digit):
                if digit in ("1", "2"):
                    return "negative"
                if digit == "3":
                    return "neutral"
                return "positive"
    for target in SENTIMENT_LABELS:
        if target in key:
            return target
    return "neutral"


def load_stratified_sample(
    csv_path: Path,
    max_samples: int | None = None,
    seed: int = 42,
    split_filter: str | None = "test",
) -> list[dict[str, str]]:
    """Charge un échantillon stratifié équilibré par classe depuis le CSV d'entraînement/test."""
    by_class: dict[str, list[dict[str, str]]] = defaultdict(list)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sentiment = str(row.get("sentiment", "")).strip().lower()
            text = str(row.get("text", "")).strip()
            if not text or sentiment not in SENTIMENT_LABELS:
                continue
            if split_filter and row.get("split") and str(row["split"]).strip().lower() != split_filter:
                continue
            by_class[sentiment].append(
                {
                    "text": text,
                    "sentiment": sentiment,
                    "language": str(row.get("language", "unknown")).strip().lower(),
                }
            )

    # Si le CSV n'avait pas de colonne/valeurs `test`, retomber sur toutes les lignes
    if split_filter and not any(by_class.values()):
        return load_stratified_sample(csv_path, max_samples=max_samples, seed=seed, split_filter=None)

    rng = random.Random(seed)
    for rows in by_class.values():
        rng.shuffle(rows)

    if not max_samples:
        combined = [r for rows in by_class.values() for r in rows]
        rng.shuffle(combined)
        return combined

    per_class = max(1, max_samples // len(SENTIMENT_LABELS))
    sampled: list[dict[str, str]] = []
    for label in SENTIMENT_LABELS:
        sampled.extend(by_class[label][:per_class])
    rng.shuffle(sampled)
    return sampled


def _slugify_model_name(model_name: str) -> str:
    return model_name.replace("/", "__").replace("-", "_")


def build_combined_comparison_csv(
    transformer_result: dict[str, Any],
    mllib_csv_path: Path,
    output_csv_path: Path,
) -> Path:
    """Fusionne les métriques Spark MLlib et Transformer dans un tableau comparatif unique.

    Si `output_csv_path` existe déjà, conserve les autres modèles Transformer précédemment
    évalués et met à jour uniquement la ligne du modèle courant.
    """
    fieldnames = [
        "model_name",
        "family",
        "accuracy",
        "weighted_f1",
        "macro_f1",
        "eval_samples",
        "inference_time_s",
        "throughput_posts_per_s",
        "avg_latency_ms_per_post",
    ]
    rows: list[dict[str, Any]] = []
    seen_models: set[str] = set()

    if mllib_csv_path.exists():
        with mllib_csv_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                name = r["model_name"]
                seen_models.add(name)
                rows.append(
                    {
                        "model_name": name,
                        "family": "Spark MLlib (TF-IDF L2)",
                        "accuracy": r["accuracy"],
                        "weighted_f1": r["weighted_f1"],
                        "macro_f1": r["macro_f1"],
                        "eval_samples": r["total_samples"],
                        "inference_time_s": "—",
                        "throughput_posts_per_s": "—",
                        "avg_latency_ms_per_post": "—",
                    }
                )

    current_name = transformer_result["model_name"]
    if output_csv_path.exists():
        with output_csv_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                name = r.get("model_name", "")
                if name and name not in seen_models and name != current_name:
                    seen_models.add(name)
                    rows.append(r)

    m = transformer_result["metrics"]
    perf = transformer_result["performance"]
    rows.append(
        {
            "model_name": current_name,
            "family": "Transformer (HuggingFace)",
            "accuracy": m["accuracy"],
            "weighted_f1": m["weighted_f1"],
            "macro_f1": m["macro_f1"],
            "eval_samples": m["total_samples"],
            "inference_time_s": perf["inference_time_s"],
            "throughput_posts_per_s": perf["throughput_posts_per_s"],
            "avg_latency_ms_per_post": perf["avg_latency_ms_per_post"],
        }
    )

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with output_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output_csv_path


def run_transformer_benchmark(
    config: MLConfig,
    csv_path: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    max_samples: int = 300,
    batch_size: int = 16,
    device: int = -1,
) -> dict[str, Any]:
    """Exécute l'inférence du Transformer multilingue et sauvegarde le benchmark."""
    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Dépendances bonus manquantes (`transformers`, `torch`, `sentencepiece`). "
            "Installez-les avec : pip install -r requirements-bonus.txt"
        ) from exc

    samples = load_stratified_sample(
        csv_path=csv_path,
        max_samples=max_samples,
        seed=config.random_seed,
        split_filter="test",
    )
    if not samples:
        raise ValueError(f"Aucun échantillon exploitable trouvé dans {csv_path}")

    texts = [s["text"] for s in samples]
    y_true = [s["sentiment"] for s in samples]

    logger.info(
        "Chargement du Transformer multilingue",
        extra={"model_name": model_name, "samples": len(samples), "batch_size": batch_size},
    )
    clf = hf_pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        device=device,
        truncation=True,
        max_length=256,
    )

    start_t = time.perf_counter()
    preds_raw = clf(texts, batch_size=batch_size)
    elapsed_s = round(time.perf_counter() - start_t, 2)

    y_pred = [normalize_transformer_label(item["label"]) for item in preds_raw]
    metrics = compute_classification_metrics(y_true, y_pred)

    throughput = round(len(samples) / max(1e-6, elapsed_s), 2)
    avg_latency_ms = round((elapsed_s * 1000.0) / max(1, len(samples)), 2)

    result: dict[str, Any] = {
        "model_name": model_name,
        "split": "test",
        "metrics": metrics,
        "performance": {
            "inference_time_s": elapsed_s,
            "throughput_posts_per_s": throughput,
            "avg_latency_ms_per_post": avg_latency_ms,
            "batch_size": batch_size,
            "device": "gpu" if device >= 0 else "cpu",
        },
    }

    reports_dir = Path(config.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify_model_name(model_name)
    (reports_dir / f"transformer_benchmark_{slug}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / f"confusion_matrix_{slug}.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "confusion_matrix": metrics["confusion_matrix"],
                "per_class": metrics["per_class"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    combined_csv = build_combined_comparison_csv(
        transformer_result=result,
        mllib_csv_path=reports_dir / "model_comparison.csv",
        output_csv_path=reports_dir / "ml_vs_transformer_comparison.csv",
    )

    logger.info(
        "Benchmark Transformer terminé",
        extra={
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "throughput_posts_per_s": throughput,
            "combined_csv": str(combined_csv),
        },
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare un Transformer multilingue (XLM-RoBERTa) aux modèles Spark MLlib."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=Path("data/training/sentiment_train_v2_fr_en.csv"),
        help="Chemin du dataset FR/EN (colonne split=test utilisée automatiquement).",
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-samples", type=int, default=300, help="Nombre d'exemples évalués.")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=int, default=-1, help="-1 pour CPU, 0 pour GPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    result = run_transformer_benchmark(
        config=cfg,
        csv_path=args.csv_path,
        model_name=args.model_name,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

