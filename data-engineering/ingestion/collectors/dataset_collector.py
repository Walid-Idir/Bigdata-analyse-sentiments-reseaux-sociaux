"""Collecteur de datasets historiques au format CSV (Kaggle ou exports locaux).

Fonctionnalités :
- Détection flexible des noms de colonnes courants (ex. Kaggle / Sentiment140 / schéma natif).
- Validation stricte via `SocialPost`.
- Déduplication en mémoire par `post_id`.
- Séparation des enregistrements valides et invalides avec statistiques détaillées.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ingestion.schemas.post_schema import (
    SocialPost,
    generate_deterministic_post_id,
    utc_now_iso,
)
from monitoring.logging_config import get_logger

logger = get_logger(__name__)

# Correspondances de colonnes acceptées pour les datasets CSV hétérogènes
_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "post_id": ("post_id", "id", "tweet_id", "comment_id", "item_id"),
    "source": ("source", "platform", "channel"),
    "author_id": ("author_id", "author", "user_id", "user", "username"),
    "text": ("text", "content", "body", "comment", "message", "tweet"),
    "created_at": ("created_at", "date", "timestamp", "published_at", "created_utc"),
    "collected_at": ("collected_at", "ingested_at"),
    "language": ("language", "lang"),
    "likes_count": ("likes_count", "likes", "score", "upvotes", "favorite_count"),
    "comments_count": ("comments_count", "comments", "replies", "num_comments", "reply_count"),
    "metadata": ("metadata", "extra", "meta"),
}


@dataclass
class CollectionStats:
    """Compteurs de suivi pour une session de collecte."""

    source_name: str
    total_received: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    duplicate_count: int = 0


@dataclass
class CollectionResult:
    """Résultat complet d'une collecte : posts valides, rejets et métriques."""

    valid_posts: list[SocialPost] = field(default_factory=list)
    invalid_records: list[dict[str, Any]] = field(default_factory=list)
    stats: CollectionStats = field(default_factory=lambda: CollectionStats(source_name="csv"))


def _pick_field(row: dict[str, Any], field_name: str) -> Any:
    """Récupère la première colonne disponible correspondant aux alias du champ."""
    lowered_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for alias in _COLUMN_ALIASES[field_name]:
        if alias in lowered_map and lowered_map[alias] is not None:
            val = lowered_map[alias]
            if str(val).strip() != "":
                return val
    return None


class DatasetCollector:
    """Lit un fichier CSV historique et normalise chaque ligne vers `SocialPost`."""

    def __init__(self, csv_path: str | Path, default_source: str = "csv") -> None:
        self.csv_path = Path(csv_path)
        self.default_source = default_source

    def collect(self, limit: int | None = None) -> CollectionResult:
        """Collecte et valide les lignes du fichier CSV.

        Args:
            limit: Nombre maximal de lignes brutes à lire (`None` = tout le fichier).

        Returns:
            `CollectionResult` contenant les posts valides, les lignes rejetées et les métriques.
        """
        stats = CollectionStats(source_name=f"csv:{self.csv_path.name}")
        result = CollectionResult(stats=stats)

        if not self.csv_path.exists():
            logger.error("Fichier CSV introuvable", extra={"csv_path": str(self.csv_path)})
            raise FileNotFoundError(f"Fichier CSV introuvable : {self.csv_path}")

        seen_ids: set[str] = set()
        collected_at_default = utc_now_iso()

        try:
            with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                if not reader.fieldnames:
                    logger.warning("Fichier CSV vide ou sans en-tête", extra={"csv_path": str(self.csv_path)})
                    return result

                normalized_headers = {h.strip().lower() for h in reader.fieldnames if h}
                has_id_column = any(alias in normalized_headers for alias in _COLUMN_ALIASES["post_id"])

                for line_number, row in enumerate(reader, start=2):
                    if limit is not None and stats.total_received >= limit:
                        break
                    stats.total_received += 1

                    raw_source = _pick_field(row, "source") or self.default_source
                    raw_text = _pick_field(row, "text")
                    raw_created = _pick_field(row, "created_at")
                    raw_post_id = _pick_field(row, "post_id")

                    # Générer un ID déterministe uniquement si le CSV ne possède pas de colonne ID
                    if not has_id_column and not raw_post_id and raw_text and raw_created:
                        raw_post_id = generate_deterministic_post_id(
                            str(raw_source), str(raw_text), str(raw_created)
                        )

                    raw_meta = _pick_field(row, "metadata")
                    parsed_meta: dict[str, Any] = {}
                    if isinstance(raw_meta, str) and raw_meta.strip():
                        try:
                            loaded = json.loads(raw_meta)
                            if isinstance(loaded, dict):
                                parsed_meta = loaded
                        except json.JSONDecodeError:
                            parsed_meta = {"raw_metadata_parse_error": True}
                    parsed_meta.setdefault("csv_file", self.csv_path.name)

                    payload = {
                        "post_id": raw_post_id,
                        "source": raw_source,
                        "author_id": _pick_field(row, "author_id"),
                        "text": raw_text,
                        "created_at": raw_created,
                        "collected_at": _pick_field(row, "collected_at") or collected_at_default,
                        "language": _pick_field(row, "language"),
                        "likes_count": _pick_field(row, "likes_count"),
                        "comments_count": _pick_field(row, "comments_count"),
                        "metadata": parsed_meta,
                    }

                    try:
                        post = SocialPost(**payload)
                    except ValidationError as exc:
                        stats.invalid_count += 1
                        result.invalid_records.append(
                            {
                                "line_number": line_number,
                                "raw_record": row,
                                "error": exc.errors(include_url=False),
                                "failed_at": utc_now_iso(),
                            }
                        )
                        continue

                    if post.post_id in seen_ids:
                        stats.duplicate_count += 1
                        continue

                    seen_ids.add(post.post_id)
                    result.valid_posts.append(post)
                    stats.valid_count += 1

        except UnicodeDecodeError as exc:
            logger.error(
                "Erreur d'encodage lors de la lecture CSV",
                extra={"csv_path": str(self.csv_path), "error": str(exc)},
            )
            raise

        logger.info(
            "Collecte CSV terminée",
            extra={
                "csv_path": str(self.csv_path),
                "total_received": stats.total_received,
                "valid_count": stats.valid_count,
                "invalid_count": stats.invalid_count,
                "duplicate_count": stats.duplicate_count,
            },
        )
        return result
