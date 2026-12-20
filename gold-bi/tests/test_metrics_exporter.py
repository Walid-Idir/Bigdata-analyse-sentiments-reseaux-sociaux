"""Tests unitaires de l'exportateur Prometheus (Membre 3)."""

from __future__ import annotations

import pandas as pd
from prometheus_client import generate_latest

from config.gold_config import GoldConfig
from gold.aggregations import build_all_gold_datasets_in_memory, save_metrics_snapshot
from gold.export_to_warehouse import export_dataframes_to_warehouse
from monitoring.metrics_exporter import (
    build_prometheus_registry,
    load_metrics_from_warehouse,
    render_metrics_text,
)


def test_prometheus_registry_and_snapshot_fallback(tmp_path):
    datasets = build_all_gold_datasets_in_memory(
        scored_rows=[
            {
                "post_id": "1",
                "source": "reddit",
                "author_id": "a1",
                "language": "fr",
                "created_date": "2026-05-01",
                "sentiment": "negative",
                "sentiment_polarity": -1.0,
                "confidence": 0.9,
            },
            {
                "post_id": "2",
                "source": "reddit",
                "author_id": "a2",
                "language": "fr",
                "created_date": "2026-05-01",
                "sentiment": "positive",
                "sentiment_polarity": 1.0,
                "confidence": 0.8,
            },
        ],
        anomaly_rows=[
            {
                "window_key": "2026-05-01",
                "window_granularity": "day",
                "total_posts": 10,
                "negative_count": 8,
                "neutral_count": 1,
                "positive_count": 1,
                "negative_ratio": 0.8,
                "baseline_mean": 0.2,
                "baseline_std": 0.1,
                "z_score": 3.0,
                "is_anomaly": True,
                "severity": "critical",
            }
        ],
        silver_count=2,
        quarantine_count=0,
    )

    snapshot_file = save_metrics_snapshot(datasets, tmp_path / "gold_metrics_snapshot.json")
    cfg = GoldConfig(
        warehouse_uri="sqlite:///nonexistent/path/that/fails.db",
        metrics_snapshot_path=str(snapshot_file),
    )

    text_output = render_metrics_text(cfg)
    assert 'sentiment_posts_total{sentiment="negative",source="reddit"} 1.0' in text_output
    assert 'sentiment_anomalies_active{severity="critical"} 1.0' in text_output
    assert "sentiment_pipeline_status_code 2.0" in text_output
    assert "sentiment_avg_confidence 0.85" in text_output


def test_load_metrics_from_sqlite_warehouse(tmp_path):
    db_file = tmp_path / "metrics.sqlite"
    uri = f"sqlite:///{db_file.as_posix()}"

    datasets = build_all_gold_datasets_in_memory(
        scored_rows=[
            {
                "post_id": "1",
                "source": "youtube",
                "author_id": "u1",
                "language": "en",
                "created_date": "2026-05-03",
                "sentiment": "positive",
                "sentiment_polarity": 1.0,
                "confidence": 0.95,
            }
        ],
        silver_count=1,
        quarantine_count=0,
    )
    dfs = {k: pd.DataFrame(v) for k, v in datasets.items()}
    export_dataframes_to_warehouse(dfs, warehouse_uri=uri, create_views=True)

    payload = load_metrics_from_warehouse(uri)
    registry = build_prometheus_registry(payload)
    rendered = generate_latest(registry).decode("utf-8")
    assert 'sentiment_net_score{source="youtube"} 100.0' in rendered
    assert "sentiment_pipeline_status_code 0.0" in rendered
