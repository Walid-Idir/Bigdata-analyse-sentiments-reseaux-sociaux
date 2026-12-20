"""Téléchargement automatique et normalisation de datasets annotés (3 classes, FR / EN).

Sources publiques gratuites (aucune clé API ni compte Kaggle requis) :
- Français : `clapAI/MultiLingualSentiment` (avis produits/services, filtré `language='fr'`, équilibré 3 classes)
- Anglais  : `clapAI/MultiLingualSentiment` (avis produits/services, filtré `language='en'`, équilibré 3 classes)
- Optionnel (`--include-tweets`) : `cardiffnlp/tweet_eval` (`sentiment`)

Supporte aussi :
- Import d'un CSV Kaggle externe via `--extra-csv` (normalisation automatique des labels).
- Génération d'un jeu synthétique hors ligne via `--fallback-sample` ou `--sample-only`.

Sortie normalisée : `id,text,sentiment,language,source,split`
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests

from config.logging_config import get_logger
from config.ml_config import PROJECT_ROOT
from data.sample_data import generate_training_records

logger = get_logger(__name__)

HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_FILTER_API = "https://datasets-server.huggingface.co/filter"

# Correspondance officielle des labels pour les datasets CardiffNLP
_CARDIFF_LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

# Correspondance souple pour importer des CSV externes (Kaggle, Sentiment140, etc.)
_GENERIC_LABEL_MAP = {
    "0": "negative",
    "-1": "negative",
    "neg": "negative",
    "negative": "negative",
    "négatif": "negative",
    "negatif": "negative",
    "1": "neutral",
    "neu": "neutral",
    "neutral": "neutral",
    "neutre": "neutral",
    "2": "positive",
    "4": "positive",  # Convention Sentiment140
    "pos": "positive",
    "positive": "positive",
    "positif": "positive",
}

_CONTROL_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def clean_raw_text(text: str) -> str:
    """Nettoyage léger harmonisé avec la couche Silver du Membre 1."""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def normalize_label(raw_label: Any) -> str | None:
    """Convertit un label brut vers `negative` | `neutral` | `positive`."""
    if raw_label is None:
        return None
    key = str(raw_label).strip().lower()
    return _GENERIC_LABEL_MAP.get(key)


def _fetch_hf_split(
    dataset: str,
    config: str,
    split: str,
    language: str,
    max_rows: int,
    source_tag: str,
    where_clause: str | None = None,
    page_size: int = 100,
    timeout: int = 20,
    max_retries: int = 3,
) -> list[dict[str, str]]:
    """Récupère un split public depuis l'API REST HuggingFace Datasets Server."""
    rows: list[dict[str, str]] = []
    offset = 0
    session = requests.Session()
    endpoint = HF_FILTER_API if where_clause else HF_ROWS_API

    while offset < max_rows:
        length = min(page_size, max_rows - offset)
        params: dict[str, Any] = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
        if where_clause:
            params["where"] = where_clause

        payload = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = session.get(endpoint, params=params, timeout=timeout)
                if resp.status_code == 429:
                    wait = 2**attempt
                    logger.warning(
                        "Rate-limit HuggingFace, nouvel essai",
                        extra={"dataset": dataset, "wait_s": wait, "attempt": attempt},
                    )
                    time.sleep(wait)
                    continue
                if resp.status_code >= 400:
                    logger.warning(
                        "Erreur HTTP HuggingFace",
                        extra={"dataset": dataset, "split": split, "status": resp.status_code},
                    )
                    return rows
                payload = resp.json()
                break
            except requests.RequestException as exc:
                if attempt == max_retries:
                    logger.warning(
                        "Échec requête HuggingFace",
                        extra={"dataset": dataset, "split": split, "error": str(exc)},
                    )
                    return rows
                time.sleep(1.5 * attempt)

        if not payload:
            break

        batch = payload.get("rows", [])
        if not batch:
            break

        for item in batch:
            data = item.get("row", {})
            raw_text = data.get("text", "")
            raw_label = data.get("label")
            sentiment = _CARDIFF_LABEL_MAP.get(raw_label) if isinstance(raw_label, int) else normalize_label(raw_label)
            text = clean_raw_text(str(raw_text))
            if not text or not sentiment:
                continue
            row_idx = item.get("row_idx", len(rows))
            rows.append(
                {
                    "id": f"{source_tag}_{split}_{row_idx}",
                    "text": text,
                    "sentiment": sentiment,
                    "language": language,
                    "source": source_tag,
                    "split": "validation" if split == "validation" else split,
                }
            )

        offset += len(batch)
        if len(batch) < length:
            break

    logger.info(
        "Split téléchargé",
        extra={"dataset": dataset, "config": config, "split": split, "rows": len(rows)},
    )
    return rows


def load_external_csv(
    csv_path: Path,
    text_col: str,
    label_col: str,
    language: str,
    source_tag: str = "kaggle_csv",
    max_rows: int | None = None,
) -> list[dict[str, str]]:
    """Charge et normalise un CSV Kaggle/externe au format canonique."""
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for idx, rec in enumerate(reader):
            if max_rows and len(rows) >= max_rows:
                break
            text = clean_raw_text(str(rec.get(text_col, "")))
            sentiment = normalize_label(rec.get(label_col))
            if not text or not sentiment:
                continue
            rows.append(
                {
                    "id": f"{source_tag}_{idx}",
                    "text": text,
                    "sentiment": sentiment,
                    "language": language.lower(),
                    "source": source_tag,
                    "split": "train",
                }
            )
    logger.info(
        "CSV externe chargé",
        extra={"path": str(csv_path), "rows": len(rows), "language": language},
    )
    return rows


def deduplicate_records(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Déduplique les exemples sur `(language, texte normalisé en minuscules)`."""
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for rec in records:
        key = (rec["language"], rec["text"].lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    return unique


def save_dataset(records: list[dict[str, str]], output_path: Path) -> dict[str, Any]:
    """Sauvegarde le dataset normalisé en CSV et produit un résumé JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "text", "sentiment", "language", "source", "split"]

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "output_path": str(output_path),
        "total_rows": len(records),
        "by_sentiment": dict(Counter(r["sentiment"] for r in records)),
        "by_language": dict(Counter(r["language"] for r in records)),
        "by_source": dict(Counter(r["source"] for r in records)),
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Dataset d'entraînement sauvegardé", extra=summary)
    return summary


def _fetch_balanced_multilingual(
    language: str,
    max_rows: int,
    source_tag: str,
) -> list[dict[str, str]]:
    """Télécharge un échantillon strictement équilibré (negative/neutral/positive) pour une langue."""
    rows: list[dict[str, str]] = []
    per_class = max(1, max_rows // 3)
    train_per_class = max(1, int(per_class * 0.85))
    test_per_class = max(1, per_class - train_per_class)

    for sentiment in ("negative", "neutral", "positive"):
        where = f"\"language\"='{language}' AND \"label\"='{sentiment}'"
        rows.extend(
            _fetch_hf_split(
                dataset="clapAI/MultiLingualSentiment",
                config="default",
                split="train",
                language=language,
                max_rows=train_per_class,
                source_tag=source_tag,
                where_clause=where,
                timeout=30,
                max_retries=5,
            )
        )
        rows.extend(
            _fetch_hf_split(
                dataset="clapAI/MultiLingualSentiment",
                config="default",
                split="test",
                language=language,
                max_rows=test_per_class,
                source_tag=source_tag,
                where_clause=where,
                timeout=30,
                max_retries=5,
            )
        )
    return rows


def build_dataset(
    output_path: Path,
    max_en_rows: int = 4500,
    max_fr_rows: int = 4500,
    include_tweets: bool = False,
    extra_csv: Path | None = None,
    extra_text_col: str = "text",
    extra_label_col: str = "sentiment",
    extra_lang: str = "fr",
    sample_only: bool = False,
    fallback_sample: bool = True,
) -> dict[str, Any]:
    """Assemble le jeu de données FR/EN annoté à 3 classes (équilibré et aligné produit/marque)."""
    records: list[dict[str, str]] = []

    if sample_only:
        logger.info("Génération du jeu de données synthétique FR/EN (mode hors ligne)")
        records = generate_training_records(per_lang_per_class=80)
        return save_dataset(deduplicate_records(records), output_path)

    if max_en_rows > 0:
        records.extend(
            _fetch_balanced_multilingual(
                language="en",
                max_rows=max_en_rows,
                source_tag="multilingual_sentiment_en",
            )
        )
        if include_tweets:
            tweet_cap = max(300, max_en_rows // 4)
            records.extend(
                _fetch_hf_split(
                    dataset="cardiffnlp/tweet_eval",
                    config="sentiment",
                    split="train",
                    language="en",
                    max_rows=tweet_cap,
                    source_tag="tweet_eval_en",
                )
            )

    if max_fr_rows > 0:
        records.extend(
            _fetch_balanced_multilingual(
                language="fr",
                max_rows=max_fr_rows,
                source_tag="multilingual_sentiment_fr",
            )
        )

    if extra_csv:
        records.extend(
            load_external_csv(
                csv_path=extra_csv,
                text_col=extra_text_col,
                label_col=extra_label_col,
                language=extra_lang,
            )
        )

    if not records and fallback_sample:
        logger.warning(
            "Aucun jeu public téléchargé ; bascule vers le dataset synthétique FR/EN de secours."
        )
        records = generate_training_records(per_lang_per_class=80)

    if not records:
        raise RuntimeError("Aucune donnée d'entraînement collectée.")

    return save_dataset(deduplicate_records(records), output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Télécharge et normalise des datasets de sentiments 3 classes (FR/EN)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "training" / "sentiment_train_fr_en.csv",
        help="Chemin du CSV normalisé en sortie.",
    )
    parser.add_argument("--max-en-rows", type=int, default=4500, help="Nombre max de posts EN.")
    parser.add_argument("--max-fr-rows", type=int, default=4500, help="Nombre max de posts FR.")
    parser.add_argument(
        "--include-tweets",
        action="store_true",
        help="Ajoute aussi un échantillon de tweets anglais (`cardiffnlp/tweet_eval`).",
    )
    parser.add_argument("--extra-csv", type=Path, default=None, help="CSV Kaggle additionnel.")
    parser.add_argument("--extra-text-col", type=str, default="text")
    parser.add_argument("--extra-label-col", type=str, default="sentiment")
    parser.add_argument("--extra-lang", type=str, default="fr")
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Génère uniquement le jeu synthétique hors ligne.",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Échoue si le téléchargement en ligne ne retourne aucune ligne.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_dataset(
        output_path=args.output,
        max_en_rows=args.max_en_rows,
        max_fr_rows=args.max_fr_rows,
        include_tweets=args.include_tweets,
        extra_csv=args.extra_csv,
        extra_text_col=args.extra_text_col,
        extra_label_col=args.extra_label_col,
        extra_lang=args.extra_lang,
        sample_only=args.sample_only,
        fallback_sample=not args.no_fallback,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
