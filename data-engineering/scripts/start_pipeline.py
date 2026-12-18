"""Orchestrateur de bout en bout du pipeline Data Engineering (Membre 1).

Enchaîne dans l'ordre :
1. Vérification / création idempotente des topics Kafka (`social_posts`, `social_posts_dlq`).
2. Ingestion vers Kafka depuis la source choisie (`simulator`, `csv`, `reddit`, `youtube`).
3. Traitement Spark Structured Streaming : Kafka -> Delta Lake Bronze (+ routage DLQ).
4. (Optionnel) Chargement batch CSV historique -> Delta Lake Bronze.
5. Transformations PySpark : Delta Lake Bronze -> Delta Lake Silver (+ quarantaine).
6. Contrôles qualité globaux (`quality/validation.py`).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ingestion.collectors.dataset_collector import DatasetCollector
from ingestion.collectors.reddit_collector import RedditCollector
from ingestion.collectors.youtube_collector import YouTubeCollector
from ingestion.producer import SocialPostProducer
from kafka.create_topics import ensure_topics_exist
from monitoring.logging_config import get_logger
from scripts.generate_data import generate_csv_dataset, stream_simulated_posts

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run_spark_container_script(script_in_container: str, extra_args: list[str] | None = None) -> None:
    """Exécute un script PySpark dans le conteneur `de-spark-master` et vérifie le code retour."""
    cmd = ["docker", "exec", "de-spark-master", "python3", script_in_container]
    if extra_args:
        cmd.extend(extra_args)

    logger.info("Exécution dans le conteneur Spark", extra={"command": " ".join(cmd)})
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Échec de la commande Spark (code {completed.returncode}) : {' '.join(cmd)}"
        )


def run_end_to_end_pipeline(
    source: str = "simulator",
    count: int = 25,
    invalid_ratio: float = 0.08,
    csv_path: str = "data/raw/sample_social_posts.csv",
    include_batch: bool = False,
    subreddits: list[str] | None = None,
    video_ids: list[str] | None = None,
) -> None:
    """Exécute le pipeline complet Kafka -> Spark -> Bronze -> Silver -> Validation."""
    logger.info(
        "Démarrage du pipeline Data Engineering complet",
        extra={"source": source, "count": count, "include_batch": include_batch},
    )

    # Étape 1 : Topics Kafka
    topics = ensure_topics_exist()
    logger.info("Topics prêts", extra={"topics": topics})

    # Étape 2 : Collecte & Publication Kafka
    csv_full_path = PROJECT_ROOT / csv_path
    if source == "csv" and not csv_full_path.exists():
        generate_csv_dataset(output_path=csv_full_path, count=count)

    with SocialPostProducer() as producer:
        if source == "simulator":
            stream = stream_simulated_posts(
                count=count, delay_seconds=0.0, invalid_ratio=invalid_ratio
            )
            producer.publish_batch(stream)
        elif source == "csv":
            result = DatasetCollector(csv_full_path).collect()
            producer.publish_collection_result(result)
        elif source == "reddit":
            result = RedditCollector(subreddits=subreddits).collect(limit_per_subreddit=count)
            producer.publish_collection_result(result)
        elif source == "youtube":
            result = YouTubeCollector().collect(
                video_ids=video_ids or [], max_results_per_video=count
            )
            producer.publish_collection_result(result)

    # Étape 3 : Spark Structured Streaming (Kafka -> Delta Lake Bronze)
    _run_spark_container_script(
        "/app/spark/streaming/kafka_to_bronze.py",
        extra_args=["--trigger-mode", "availableNow"],
    )

    # Étape 4 (Optionnelle) : Batch historique CSV -> Delta Lake Bronze
    if include_batch:
        if not csv_full_path.exists():
            generate_csv_dataset(output_path=csv_full_path, count=max(count, 50))
        container_csv = f"/app/{csv_path.replace(chr(92), '/')}"
        _run_spark_container_script(
            "/app/spark/batch/historical_ingestion.py",
            extra_args=["--csv-path", container_csv],
        )

    # Étape 5 : Transformations Delta Lake Bronze -> Silver
    _run_spark_container_script("/app/spark/transformations/bronze_to_silver.py")

    # Étape 6 : Contrôles qualité finaux
    _run_spark_container_script("/app/quality/validation.py")

    logger.info("Pipeline Data Engineering exécuté et validé avec succès")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lance de bout en bout le pipeline Data Engineering (Kafka -> Bronze -> Silver -> Qualité)."
    )
    parser.add_argument(
        "--source",
        choices=["simulator", "csv", "reddit", "youtube"],
        default="simulator",
        help="Source à publier dans Kafka",
    )
    parser.add_argument("--count", type=int, default=20, help="Nombre de publications à ingérer")
    parser.add_argument(
        "--invalid-ratio",
        type=float,
        default=0.1,
        help="Proportion d'anomalies simulées (uniquement pour --source simulator)",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="data/raw/sample_social_posts.csv",
        help="Chemin relatif du fichier CSV historique",
    )
    parser.add_argument(
        "--include-batch",
        action="store_true",
        help="Inclure le chargement batch historique CSV vers Bronze",
    )
    parser.add_argument("--subreddits", type=str, default="", help="Subreddits séparés par des virgules")
    parser.add_argument("--video-ids", type=str, default="", help="IDs vidéos YouTube séparés par des virgules")
    args = parser.parse_args()

    try:
        run_end_to_end_pipeline(
            source=args.source,
            count=args.count,
            invalid_ratio=args.invalid_ratio,
            csv_path=args.csv_path,
            include_batch=args.include_batch,
            subreddits=[s.strip() for s in args.subreddits.split(",") if s.strip()] or None,
            video_ids=[v.strip() for v in args.video_ids.split(",") if v.strip()] or None,
        )
    except Exception as exc:
        logger.error("Échec du pipeline Data Engineering", extra={"error": str(exc)})
        sys.exit(1)


if __name__ == "__main__":
    main()
