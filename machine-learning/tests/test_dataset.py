"""Tests unitaires de préparation et normalisation des datasets d'entraînement."""

from pathlib import Path

from data.download_dataset import (
    clean_raw_text,
    deduplicate_records,
    load_external_csv,
    normalize_label,
    save_dataset,
)
from data.sample_data import generate_silver_like_posts, generate_training_records


def test_normalize_label_supports_multiple_conventions() -> None:
    assert normalize_label(0) == "negative"
    assert normalize_label("-1") == "negative"
    assert normalize_label("Négatif") == "negative"
    assert normalize_label("1") == "neutral"
    assert normalize_label("neutre") == "neutral"
    assert normalize_label("2") == "positive"
    assert normalize_label("4") == "positive"  # Sentiment140
    assert normalize_label("POS") == "positive"
    assert normalize_label("unknown_label") is None


def test_clean_raw_text_removes_noise() -> None:
    raw = "  <p>Hello world!</p> https://t.co/abc\t\nAwesome  "
    assert clean_raw_text(raw) == "Hello world! Awesome"


def test_deduplicate_records_is_case_insensitive_per_language() -> None:
    records = [
        {"id": "1", "text": "Great product", "sentiment": "positive", "language": "en", "source": "a", "split": "train"},
        {"id": "2", "text": "great product", "sentiment": "positive", "language": "en", "source": "b", "split": "train"},
        {"id": "3", "text": "Great product", "sentiment": "positive", "language": "fr", "source": "a", "split": "train"},
    ]
    unique = deduplicate_records(records)
    assert len(unique) == 2


def test_load_external_csv_and_save_dataset(tmp_path: Path) -> None:
    raw_csv = tmp_path / "kaggle_mock.csv"
    raw_csv.write_text(
        "comment,polarity\n"
        "\"Super produit, bravo!\",positive\n"
        "\"Service catastrophique\",0\n"
        "\"\",neutral\n"
        "\"Disponible demain\",neutre\n",
        encoding="utf-8",
    )
    loaded = load_external_csv(raw_csv, text_col="comment", label_col="polarity", language="fr")
    assert len(loaded) == 3
    assert {r["sentiment"] for r in loaded} == {"positive", "negative", "neutral"}

    out_csv = tmp_path / "normalized.csv"
    summary = save_dataset(loaded, out_csv)
    assert out_csv.exists()
    assert out_csv.with_suffix(".summary.json").exists()
    assert summary["total_rows"] == 3


def test_sample_generators_cover_all_classes_and_languages() -> None:
    train_rows = generate_training_records(per_lang_per_class=10, seed=7)
    assert len(train_rows) == 60
    assert {r["sentiment"] for r in train_rows} == {"negative", "neutral", "positive"}
    assert {r["language"] for r in train_rows} == {"fr", "en"}

    silver_rows = generate_silver_like_posts(days=6, posts_per_day=10, seed=7)
    assert len(silver_rows) > 60
    required_silver_cols = {"post_id", "source", "author_id", "text", "created_at", "created_date", "language"}
    assert required_silver_cols.issubset(silver_rows[0].keys())

