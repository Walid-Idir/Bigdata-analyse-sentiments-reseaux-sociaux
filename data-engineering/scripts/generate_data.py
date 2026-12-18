"""Générateur Python de publications sociales simulées (batch CSV et streaming).

Permet de :
1. Générer un jeu de données CSV historique réaliste (multilingue, multi-sources)
   avec option d'injection de doublons et d'anomalies contrôlées pour tester la DLQ et Silver.
2. Fournir un flux continu de publications conformes au schéma `SocialPost` pour tester Kafka.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from ingestion.schemas.post_schema import SocialPost, utc_now_iso
from monitoring.logging_config import get_logger

logger = get_logger(__name__)

_SAMPLE_TEXTS: dict[str, list[str]] = {
    "en": [
        "This new smartphone battery lasts two full days, really impressed!",
        "Customer support kept me waiting for 45 minutes with no resolution.",
        "Just tried the latest update — the UI feels cleaner and faster.",
        "Way too expensive for what it offers, definitely returning it.",
        "Honestly surprised by the build quality at this price point.",
        "Anyone else having crashes right after installing version 2.4?",
        "Fast shipping and solid packaging, works out of the box.",
        "The documentation is unclear, took hours to configure properly.",
    ],
    "fr": [
        "Ce produit est incroyable, la qualité audio dépasse mes attentes !",
        "Livraison en retard de cinq jours et service client injoignable.",
        "La nouvelle mise à jour est fluide et corrige enfin les bugs.",
        "Rapport qualité-prix correct sans être révolutionnaire.",
        "Très déçu par la batterie qui tient à peine une demi-journée.",
        "Installation super simple, je recommande vraiment cet outil.",
    ],
    "es": [
        "Excelente servicio, llegó antes de lo previsto y funciona perfecto.",
        "La aplicación se cierra sola cada vez que intento exportar datos.",
        "Buena relación calidad precio, cumple con lo prometido.",
    ],
}

_SOURCES = ("reddit", "youtube", "simulator")
_TOPICS = ("tech", "mobile", "cloud", "ai", "gaming", "ecommerce")


def generate_valid_post(
    seed_random: random.Random | None = None,
    source: str | None = None,
    max_age_hours: int = 72,
) -> SocialPost:
    """Génère une publication valide conforme au contrat `SocialPost`."""
    rng = seed_random or random
    lang = rng.choices(["en", "fr", "es"], weights=[0.55, 0.35, 0.10], k=1)[0]
    chosen_source = source or rng.choice(_SOURCES)
    topic = rng.choice(_TOPICS)
    base_text = rng.choice(_SAMPLE_TEXTS[lang])
    text = f"{base_text} #{topic}"

    created_dt = datetime.now(timezone.utc) - timedelta(
        seconds=rng.randint(0, max(1, max_age_hours * 3600))
    )
    post_id = f"{chosen_source}_{uuid.uuid4().hex[:12]}"
    author_id = f"user_{rng.randint(1, 500):03d}"

    return SocialPost(
        post_id=post_id,
        source=chosen_source,
        author_id=author_id,
        text=text,
        created_at=created_dt,
        collected_at=utc_now_iso(),
        language=lang,
        likes_count=rng.randint(0, 500),
        comments_count=rng.randint(0, 120),
        metadata={"topic": topic, "simulated": True},
    )


def generate_raw_invalid_record(seed_random: random.Random | None = None) -> dict[str, Any]:
    """Génère volontairement un enregistrement invalide pour tester la validation et la DLQ."""
    rng = seed_random or random
    anomaly_type = rng.choice(["empty_text", "bad_date", "negative_likes", "missing_id"])

    record = {
        "post_id": f"bad_{uuid.uuid4().hex[:8]}",
        "source": "simulator",
        "author_id": "user_999",
        "text": "Valid text placeholder",
        "created_at": utc_now_iso(),
        "collected_at": utc_now_iso(),
        "language": "en",
        "likes_count": 5,
        "comments_count": 1,
        "metadata": json.dumps({"anomaly_type": anomaly_type}),
    }

    if anomaly_type == "empty_text":
        record["text"] = "   "
    elif anomaly_type == "bad_date":
        record["created_at"] = "invalid-date-format"
    elif anomaly_type == "negative_likes":
        record["likes_count"] = -42
    elif anomaly_type == "missing_id":
        record["post_id"] = ""

    return record


def generate_csv_dataset(
    output_path: str | Path,
    count: int = 100,
    duplicate_ratio: float = 0.05,
    invalid_ratio: float = 0.05,
    seed: int = 42,
) -> Path:
    """Crée un fichier CSV historique réaliste (avec doublons/anomalies contrôlés en option)."""
    rng = random.Random(seed)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "post_id",
        "source",
        "author_id",
        "text",
        "created_at",
        "collected_at",
        "language",
        "likes_count",
        "comments_count",
        "metadata",
    ]

    valid_rows: list[dict[str, Any]] = []
    for _ in range(count):
        post = generate_valid_post(seed_random=rng)
        row = post.to_dict()
        row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
        valid_rows.append(row)

    rows = list(valid_rows)

    # Injection contrôlée de doublons (pour tester la déduplication)
    num_dups = int(count * duplicate_ratio)
    if num_dups > 0 and valid_rows:
        rows.extend(rng.choices(valid_rows, k=num_dups))

    # Injection contrôlée de lignes invalides (pour tester les rejets / DLQ)
    num_invalid = int(count * invalid_ratio)
    for _ in range(num_invalid):
        rows.append(generate_raw_invalid_record(seed_random=rng))

    rng.shuffle(rows)

    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info(
        "Dataset CSV généré",
        extra={
            "output_path": str(target),
            "valid_generated": count,
            "duplicates_injected": num_dups,
            "invalid_injected": num_invalid,
            "total_rows": len(rows),
        },
    )
    return target


def stream_simulated_posts(
    count: int = 20,
    delay_seconds: float = 0.2,
    invalid_ratio: float = 0.0,
) -> Iterator[dict[str, Any]]:
    """Produit un flux d'événements simulés (valides et éventuellement invalides)."""
    for _ in range(count):
        if invalid_ratio > 0 and random.random() < invalid_ratio:
            yield generate_raw_invalid_record()
        else:
            yield generate_valid_post().to_dict()
        if delay_seconds > 0:
            time.sleep(delay_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Génère un dataset CSV simulé de publications sur les réseaux sociaux."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/sample_social_posts.csv",
        help="Chemin du fichier CSV de sortie",
    )
    parser.add_argument("--count", type=int, default=100, help="Nombre de publications valides")
    parser.add_argument(
        "--duplicate-ratio",
        type=float,
        default=0.05,
        help="Proportion de doublons injectés (ex: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--invalid-ratio",
        type=float,
        default=0.05,
        help="Proportion de lignes invalides injectées (ex: 0.05 = 5%%)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Graine aléatoire pour reproductibilité")
    args = parser.parse_args()

    generate_csv_dataset(
        output_path=args.output,
        count=args.count,
        duplicate_ratio=args.duplicate_ratio,
        invalid_ratio=args.invalid_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
