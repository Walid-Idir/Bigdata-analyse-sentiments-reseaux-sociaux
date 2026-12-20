"""Orchestrateur bout en bout du module Machine Learning (Membre 2).

Enchaîne :
1. Préparation / téléchargement du dataset annoté FR/EN (si absent ou `--refresh-data`).
2. Entraînement, validation croisée et comparaison (Naive Bayes, Logistic Regression, Random Forest).
3. Inférence sur la table Silver du Membre 1 -> `social_posts_scored`.
4. Extraction des tendances -> `trending_keywords`.
5. Détection des pics négatifs -> `sentiment_anomalies`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from anomaly.detector import detect_anomalies_spark
from config.logging_config import get_logger
from config.ml_config import get_config
from data.download_dataset import build_dataset
from models.predict import score_silver_posts
from models.train_and_evaluate import train_and_compare
from nlp.trends import extract_trends_spark

logger = get_logger(__name__)


def run_pipeline(
    refresh_data: bool = False,
    sample_only: bool = False,
    fast_mode: bool = False,
    skip_train: bool = False,
    skip_inference: bool = False,
    input_path: str | None = None,
    input_format: str = "delta",
    output_format: str = "delta",
    max_en_rows: int = 3000,
    max_fr_rows: int = 2000,
) -> dict[str, Any]:
    """Exécute tout ou partie du pipeline ML/NLP et retourne le résumé consolidé."""
    cfg = get_config()
    summary: dict[str, Any] = {}

    training_path = Path(cfg.training_data_path)
    if refresh_data or not training_path.exists():
        logger.info("Étape 1/5 — Préparation du dataset d'entraînement")
        summary["dataset"] = build_dataset(
            output_path=training_path,
            max_en_rows=max_en_rows,
            max_fr_rows=max_fr_rows,
            sample_only=sample_only,
        )
    else:
        logger.info("Étape 1/5 — Dataset existant réutilisé", extra={"path": str(training_path)})

    if not skip_train:
        logger.info("Étape 2/5 — Entraînement & comparaison des modèles Spark MLlib")
        summary["training"] = train_and_compare(
            config=cfg,
            training_csv=training_path,
            fast_mode=fast_mode,
        )

    if not skip_inference:
        logger.info("Étape 3/5 — Inférence des sentiments sur la couche Silver")
        summary["inference"] = score_silver_posts(
            config=cfg,
            input_path=input_path,
            input_format=input_format,
            output_format=output_format,
        )

        logger.info("Étape 4/5 — Extraction des tendances (hashtags / mots-clés / bigrammes)")
        summary["trends"] = extract_trends_spark(
            config=cfg,
            scored_path=cfg.scored_output_path,
            input_format=output_format,
            output_format=output_format,
        )

        logger.info("Étape 5/5 — Détection d'anomalies (pics de commentaires négatifs)")
        summary["anomalies"] = detect_anomalies_spark(
            config=cfg,
            scored_path=cfg.scored_output_path,
            input_format=output_format,
            output_format=output_format,
        )

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécute le pipeline complet Membre 2 (ML / NLP).")
    parser.add_argument("--refresh-data", action="store_true", help="Re-télécharge le dataset.")
    parser.add_argument("--sample-only", action="store_true", help="Utilise le jeu synthétique.")
    parser.add_argument("--fast", action="store_true", help="Mode entraînement rapide sans CV.")
    parser.add_argument("--skip-train", action="store_true", help="Réutilise le modèle existant.")
    parser.add_argument("--skip-inference", action="store_true", help="Entraînement seul.")
    parser.add_argument("--input-path", type=str, default=None, help="Chemin Silver personnalisé.")
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--max-en-rows", type=int, default=3000)
    parser.add_argument("--max-fr-rows", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_pipeline(
        refresh_data=args.refresh_data,
        sample_only=args.sample_only,
        fast_mode=args.fast,
        skip_train=args.skip_train,
        skip_inference=args.skip_inference,
        input_path=args.input_path,
        input_format=args.input_format,
        output_format=args.output_format,
        max_en_rows=args.max_en_rows,
        max_fr_rows=args.max_fr_rows,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

