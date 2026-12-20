"""Tests unitaires des utilitaires du benchmark bonus Transformer (XLM-RoBERTa)."""

import csv
from pathlib import Path

from models.benchmark_transformer import (
    build_combined_comparison_csv,
    load_stratified_sample,
    normalize_transformer_label,
)


def test_normalize_transformer_label_handles_cardiffnlp_formats() -> None:
    assert normalize_transformer_label("negative") == "negative"
    assert normalize_transformer_label("LABEL_0") == "negative"
    assert normalize_transformer_label("Neutral") == "neutral"
    assert normalize_transformer_label("LABEL_1") == "neutral"
    assert normalize_transformer_label("POSITIVE") == "positive"
    assert normalize_transformer_label("LABEL_2") == "positive"
    assert normalize_transformer_label("1 star") == "negative"
    assert normalize_transformer_label("2 stars") == "negative"
    assert normalize_transformer_label("3 stars") == "neutral"
    assert normalize_transformer_label("4 stars") == "positive"
    assert normalize_transformer_label("5 stars") == "positive"


def test_load_stratified_sample_balances_classes_on_test_split(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "sentiment", "language", "split"])
        w.writeheader()
        for sentiment in ("negative", "neutral", "positive"):
            for i in range(10):
                w.writerow(
                    {
                        "id": f"{sentiment}_{i}",
                        "text": f"Example {sentiment} {i}",
                        "sentiment": sentiment,
                        "language": "fr" if i % 2 == 0 else "en",
                        "split": "test" if i < 6 else "train",
                    }
                )

    sampled = load_stratified_sample(csv_file, max_samples=9, seed=42, split_filter="test")
    assert len(sampled) == 9
    for label in ("negative", "neutral", "positive"):
        assert sum(1 for r in sampled if r["sentiment"] == label) == 3


def test_build_combined_comparison_csv_merges_mllib_and_transformer(tmp_path: Path) -> None:
    mllib_csv = tmp_path / "model_comparison.csv"
    mllib_csv.write_text(
        "model_name,split,train_time_s,accuracy,weighted_precision,weighted_recall,"
        "weighted_f1,macro_precision,macro_recall,macro_f1,total_samples,is_best\n"
        "logistic_regression,test,238.0,0.6556,0.6574,0.6556,0.6562,0.6567,0.6553,0.6557,1321,True\n",
        encoding="utf-8",
    )
    tr_result = {
        "model_name": "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        "metrics": {
            "accuracy": 0.78,
            "weighted_f1": 0.779,
            "macro_f1": 0.778,
            "total_samples": 300,
        },
        "performance": {
            "inference_time_s": 24.5,
            "throughput_posts_per_s": 12.24,
            "avg_latency_ms_per_post": 81.67,
        },
    }
    out_csv = build_combined_comparison_csv(
        transformer_result=tr_result,
        mllib_csv_path=mllib_csv,
        output_csv_path=tmp_path / "ml_vs_transformer_comparison.csv",
    )
    content = out_csv.read_text(encoding="utf-8")
    assert "logistic_regression" in content
    assert "twitter-xlm-roberta-base-sentiment" in content
    assert "12.24" in content

