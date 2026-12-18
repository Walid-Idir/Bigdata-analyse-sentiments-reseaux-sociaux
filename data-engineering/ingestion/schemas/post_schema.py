"""Schéma canonique des publications sociales (`SocialPost`).

Point de vérité unique partagé entre :
- Les collecteurs (CSV, Reddit, YouTube, simulateur)
- Le Kafka Producer
- Le pipeline Spark Structured Streaming (via `get_spark_post_schema()`)
- Les contrôles qualité
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_SOURCES = frozenset(
    {"reddit", "youtube", "csv", "simulator", "bluesky", "mastodon"}
)

# Clés considérées comme données personnelles (PII) à ne jamais conserver dans metadata
PII_KEYS = frozenset(
    {
        "email",
        "e-mail",
        "mail",
        "phone",
        "phone_number",
        "mobile",
        "ip",
        "ip_address",
        "real_name",
        "full_name",
        "first_name",
        "last_name",
        "address",
        "street",
        "ssn",
        "password",
        "token",
        "access_token",
    }
)

_ALREADY_PSEUDONYMIZED_RE = re.compile(r"^(user_[a-zA-Z0-9_-]{3,}|anonymous)$")

_COMMON_DATE_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d",
    "%d/%m/%Y %H:%M:%S",
    "%d/%m/%Y",
    "%a %b %d %H:%M:%S %z %Y",  # Format Twitter / Sentiment140
    "%a %b %d %H:%M:%S PDT %Y",
    "%a %b %d %H:%M:%S UTC %Y",
)


def utc_now_iso() -> str:
    """Retourne l'horodatage UTC courant au format ISO-8601 terminé par 'Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_timestamp(value: Any) -> str:
    """Uniformise une date (ISO, timestamp Unix, formats CSV courants) en ISO-8601 UTC (`...Z`).

    Raises:
        ValueError: si la date est vide ou non parseable.
    """
    if value is None:
        raise ValueError("Timestamp manquant.")

    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if isinstance(value, (int, float)):
        # Gestion automatique des timestamps en millisecondes vs secondes
        ts = float(value)
        if ts > 1e12:
            ts = ts / 1000.0
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    raw = str(value).strip()
    if not raw:
        raise ValueError("Timestamp vide.")

    # Cas d'un timestamp numérique passé sous forme de chaîne
    if re.fullmatch(r"\d+(\.\d+)?", raw):
        return normalize_timestamp(float(raw))

    # Tentative ISO-8601 native (avec gestion du suffixe 'Z')
    try:
        iso_candidate = raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        pass

    # Tentative sur les formats courants CSV / réseaux sociaux
    for fmt in _COMMON_DATE_FORMATS:
        try:
            dt = datetime.strptime(raw, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue

    raise ValueError(f"Format de date non reconnu : {value!r}")


def anonymize_author_id(raw_author: Any) -> str:
    """Pseudonymise un identifiant auteur pour éviter de stocker des données personnelles.

    - Valeur manquante / vide / `[deleted]` -> `"anonymous"`
    - Déjà pseudonymisé (`user_001`, `user_a1b2c3...`) -> conservé tel quel
    - Nom d'utilisateur brut -> `"user_<sha256[:12]>"` déterministe
    """
    if raw_author is None:
        return "anonymous"

    cleaned = str(raw_author).strip()
    if not cleaned or cleaned.lower() in {"none", "null", "nan", "[deleted]", "[removed]", "unknown"}:
        return "anonymous"

    if _ALREADY_PSEUDONYMIZED_RE.match(cleaned):
        return cleaned

    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:12]
    return f"user_{digest}"


def sanitize_metadata(raw_metadata: Any) -> dict[str, Any]:
    """Nettoie le dictionnaire `metadata` en supprimant toute clé PII et valeurs non sérialisables."""
    if raw_metadata is None or raw_metadata == "":
        return {}

    if isinstance(raw_metadata, str):
        try:
            parsed = json.loads(raw_metadata)
            if isinstance(parsed, dict):
                raw_metadata = parsed
            else:
                return {}
        except json.JSONDecodeError:
            return {}

    if not isinstance(raw_metadata, dict):
        return {}

    sanitized: dict[str, Any] = {}
    for key, val in raw_metadata.items():
        key_str = str(key).strip()
        if not key_str or key_str.lower() in PII_KEYS:
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            sanitized[key_str] = val
        elif isinstance(val, dict):
            sanitized[key_str] = sanitize_metadata(val)
        elif isinstance(val, (list, tuple)):
            sanitized[key_str] = [
                item if isinstance(item, (str, int, float, bool)) or item is None else str(item)
                for item in val
            ]
        else:
            sanitized[key_str] = str(val)
    return sanitized


def generate_deterministic_post_id(source: str, text: str, created_at: str) -> str:
    """Génère un `post_id` stable si la source ne fournit pas d'identifiant natif."""
    seed = f"{source.strip().lower()}|{created_at.strip()}|{text.strip()}"
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return f"{source.strip().lower()}_{digest}"


class SocialPost(BaseModel):
    """Contrat de données commun pour toutes les publications ingérées."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    post_id: str = Field(..., min_length=1, description="Identifiant unique de la publication")
    source: str = Field(..., min_length=1, description="Plateforme ou source d'origine")
    author_id: str = Field(default="anonymous", description="Identifiant auteur pseudonymisé")
    text: str = Field(..., min_length=1, description="Contenu textuel brut de la publication")
    created_at: str = Field(..., description="Date de création UTC ISO-8601 (suffixe Z)")
    collected_at: str = Field(
        default_factory=utc_now_iso,
        description="Date de collecte UTC ISO-8601 (suffixe Z)",
    )
    language: str = Field(default="unknown", description="Code langue ISO-639-1 en minuscules")
    likes_count: int = Field(default=0, ge=0, description="Nombre de mentions j'aime / upvotes")
    comments_count: int = Field(default=0, ge=0, description="Nombre de commentaires / réponses")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Métadonnées contextuelles non-PII propres à la source",
    )

    @field_validator("post_id", mode="before")
    @classmethod
    def validate_post_id(cls, value: Any) -> str:
        if value is None:
            raise ValueError("post_id est obligatoire.")
        cleaned = str(value).strip()
        if not cleaned or cleaned.lower() in {"none", "null", "nan"}:
            raise ValueError("post_id ne peut pas être vide.")
        return cleaned

    @field_validator("source", mode="before")
    @classmethod
    def validate_source(cls, value: Any) -> str:
        if value is None:
            raise ValueError("source est obligatoire.")
        cleaned = str(value).strip().lower()
        if cleaned not in ALLOWED_SOURCES:
            raise ValueError(
                f"Source non supportée : {cleaned!r}. Sources autorisées : {sorted(ALLOWED_SOURCES)}"
            )
        return cleaned

    @field_validator("author_id", mode="before")
    @classmethod
    def validate_author_id(cls, value: Any) -> str:
        return anonymize_author_id(value)

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: Any) -> str:
        if value is None:
            raise ValueError("text est obligatoire.")
        cleaned = str(value).strip()
        if not cleaned or cleaned.lower() in {"nan", "null", "none"}:
            raise ValueError("text ne peut pas être vide.")
        return cleaned

    @field_validator("created_at", mode="before")
    @classmethod
    def validate_created_at(cls, value: Any) -> str:
        return normalize_timestamp(value)

    @field_validator("collected_at", mode="before")
    @classmethod
    def validate_collected_at(cls, value: Any) -> str:
        if value is None or str(value).strip() == "":
            return utc_now_iso()
        return normalize_timestamp(value)

    @field_validator("language", mode="before")
    @classmethod
    def validate_language(cls, value: Any) -> str:
        if value is None:
            return "unknown"
        cleaned = str(value).strip().lower()
        if not cleaned or cleaned in {"none", "null", "nan", "und"}:
            return "unknown"
        # Normaliser ex. "en-US" ou "fr_FR" -> "en", "fr"
        base_lang = re.split(r"[-_]", cleaned)[0]
        if len(base_lang) < 2 or len(base_lang) > 10 or not base_lang.isalpha():
            return "unknown"
        return base_lang

    @field_validator("likes_count", "comments_count", mode="before")
    @classmethod
    def validate_non_negative_int(cls, value: Any) -> int:
        if value is None or str(value).strip() in {"", "none", "null", "nan", "None", "NaN"}:
            return 0
        try:
            # Gère les floats venant de CSV comme "25.0"
            numeric = int(float(value))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Valeur entière invalide : {value!r}") from exc
        if numeric < 0:
            raise ValueError(f"Un compteur ne peut pas être négatif : {numeric}")
        return numeric

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_metadata(cls, value: Any) -> dict[str, Any]:
        return sanitize_metadata(value)

    def to_dict(self) -> dict[str, Any]:
        """Retourne le dictionnaire JSON-ready exact du schéma."""
        return self.model_dump()

    def to_json(self) -> str:
        """Sérialise la publication en chaîne JSON UTF-8 compacte."""
        return json.dumps(self.model_dump(), ensure_ascii=False)


def get_spark_post_schema():
    """Retourne le `StructType` PySpark correspondant au contrat JSON `SocialPost`.

    L'import PySpark est paresseux afin de ne pas alourdir les scripts d'ingestion légers.
    `metadata` est stocké en chaîne JSON brute côté Bronze pour préserver 100 % des
    attributs hétérogènes propres à chaque réseau social.
    """
    from pyspark.sql.types import IntegerType, StringType, StructField, StructType

    return StructType(
        [
            StructField("post_id", StringType(), nullable=True),
            StructField("source", StringType(), nullable=True),
            StructField("author_id", StringType(), nullable=True),
            StructField("text", StringType(), nullable=True),
            StructField("created_at", StringType(), nullable=True),
            StructField("collected_at", StringType(), nullable=True),
            StructField("language", StringType(), nullable=True),
            StructField("likes_count", IntegerType(), nullable=True),
            StructField("comments_count", IntegerType(), nullable=True),
            StructField("metadata", StringType(), nullable=True),
        ]
    )
