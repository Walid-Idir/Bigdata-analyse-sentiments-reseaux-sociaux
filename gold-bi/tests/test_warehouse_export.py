"""Tests unitaires de l'export Data Mart SQL (SQLAlchemy + vues BI)."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text

from gold.aggregations import build_all_gold_datasets_in_memory
from gold.export_to_warehouse import export_dataframes_to_warehouse


def test_export_gold_to_sqlite_warehouse_and_views(tmp_path):
    db_file = tmp_path / "analytics_test.sqlite"
    uri = f"sqlite:///{db_file.as_posix()}"

    scored = [
        {
            "post_id": "p1",
            "source": "reddit",
            "author_id": "u1",
            "language": "fr",
            "created_date": "2026-05-01",
            "created_at": "2026-05-01T12:00:00Z",
            "text_length": 25,
            "likes_count": 5,
            "comments_count": 2,
            "sentiment": "positive",
            "sentiment_polarity": 1.0,
            "confidence": 0.9,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
        {
            "post_id": "p2",
            "source": "youtube",
            "author_id": "u2",
            "language": "en",
            "created_date": "2026-05-01",
            "created_at": "2026-05-01T13:00:00Z",
            "text_length": 40,
            "likes_count": 1,
            "comments_count": 0,
            "sentiment": "negative",
            "sentiment_polarity": -1.0,
            "confidence": 0.85,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
    ]
    trends = [
        {
            "created_date": "2026-05-01",
            "source": "reddit",
            "language": "fr",
            "term_type": "hashtag",
            "term": "ia",
            "mention_count": 12,
            "positive_count": 9,
            "neutral_count": 2,
            "negative_count": 1,
            "avg_sentiment_score": 0.67,
            "rank": 1,
        }
    ]
    anomalies = [
        {
            "window_key": "2026-05-01",
            "window_granularity": "day",
            "total_posts": 20,
            "negative_count": 15,
            "neutral_count": 3,
            "positive_count": 2,
            "negative_ratio": 0.75,
            "baseline_mean": 0.25,
            "baseline_std": 0.1,
            "z_score": 5.0,
            "is_anomaly": True,
            "severity": "critical",
            "top_negative_terms": "panne, bug",
        }
    ]

    datasets = build_all_gold_datasets_in_memory(
        scored_rows=scored,
        trends_rows=trends,
        anomaly_rows=anomalies,
        silver_count=2,
        quarantine_count=0,
    )
    dfs = {name: pd.DataFrame(rows) for name, rows in datasets.items()}

    counts = export_dataframes_to_warehouse(dfs, warehouse_uri=uri, create_views=True)
    assert counts["gold_source_performance"] == 2
    assert counts["gold_anomaly_alerts"] == 1

    # Rechargement idempotent (2e passe)
    counts_second = export_dataframes_to_warehouse(dfs, warehouse_uri=uri, create_views=True)
    assert counts_second == counts

    engine = create_engine(uri, future=True)
    with engine.connect() as conn:
        kpi = conn.execute(text("SELECT * FROM v_executive_kpis")).mappings().first()
        assert kpi["total_posts"] == 2
        assert kpi["positive_posts"] == 1
        assert kpi["negative_posts"] == 1
        assert float(kpi["net_sentiment_score"]) == 0.0

        alerts = conn.execute(text("SELECT * FROM v_active_anomaly_alerts")).mappings().all()
        assert len(alerts) == 1
        assert alerts[0]["severity"] == "critical"

        hashtags = conn.execute(text("SELECT * FROM v_top_hashtags_sentiment")).mappings().all()
        assert len(hashtags) == 1
        assert hashtags[0]["hashtag"] == "ia"
        assert hashtags[0]["total_mentions"] == 12
    engine.dispose()
