"""Inférence avec le meilleur modèle pré-entraîné HuggingFace retenu en complément.

Modèle par défaut : `nlptown/bert-base-multilingual-uncased-sentiment`
(meilleur Transformer testé : F1 négatif = 0.7184, F1 positif = 0.7265,
Accuracy = 0.6467, Macro F1 = 0.6275 sur le jeu de test FR/EN).

Conserve le même contrat de sortie que `models/predict.py` (Spark MLlib V2) :
`sentiment`, `sentiment_index`, `sentiment_polarity`, `confidence`,
`model_name`, `model_version`, `scored_at`.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.ml_config import LABEL_TO_INDEX, SENTIMENT_POLARITY_SCORE
from models.benchmark_transformer import normalize_transformer_label

logger = get_logger(__name__)

DEFAULT_PRETRAINED_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"


def predict_texts_pretrained(
    texts: list[str],
    model_name: str = DEFAULT_PRETRAINED_MODEL,
    batch_size: int = 16,
    device: int = -1,
) -> list[dict[str, Any]]:
    """Prédit le sentiment (3 classes) d'une liste de textes via HuggingFace."""
    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise RuntimeError(
            "Installez les dépendances bonus : pip install -r requirements-bonus.txt"
        ) from exc

    clf = hf_pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        device=device,
        truncation=True,
        max_length=256,
    )
    raw_outputs = clf(texts, batch_size=batch_size)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    results: list[dict[str, Any]] = []
    for item in raw_outputs:
        sentiment = normalize_transformer_label(item["label"])
        results.append(
            {
                "raw_label": item["label"],
                "sentiment": sentiment,
                "sentiment_index": LABEL_TO_INDEX[sentiment],
                "sentiment_polarity": SENTIMENT_POLARITY_SCORE[sentiment],
                "confidence": round(float(item["score"]), 4),
                "model_name": model_name,
                "model_version": "hf_pretrained",
                "scored_at": now_iso,
            }
        )
    return results


def score_csv_pretrained(
    input_csv: Path,
    output_csv: Path,
    text_col: str = "text",
    model_name: str = DEFAULT_PRETRAINED_MODEL,
    batch_size: int = 16,
    device: int = -1,
) -> dict[str, Any]:
    """Enrichit un CSV de publications avec les prédictions du modèle pré-entraîné."""
    with input_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Aucune ligne trouvée dans {input_csv}")

    texts = [str(r.get(text_col, "")) for r in rows]
    preds = predict_texts_pretrained(
        texts=texts,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )

    merged: list[dict[str, Any]] = []
    for row, pred in zip(rows, preds):
        merged.append({**row, **pred})

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(merged[0].keys())
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(merged)

    summary = {
        "scored_rows": len(merged),
        "model_name": model_name,
        "output_csv": str(output_csv),
    }
    logger.info("Inférence pré-entraînée terminée", extra=summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inférence avec le modèle pré-entraîné HuggingFace (`nlptown`)."
    )
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--model-name", type=str, default=DEFAULT_PRETRAINED_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = score_csv_pretrained(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        text_col=args.text_col,
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

