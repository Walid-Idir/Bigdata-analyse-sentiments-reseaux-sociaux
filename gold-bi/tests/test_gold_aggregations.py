"""Tests unitaires des 6 agrégations Gold (couche analytique Membre 3)."""

from __future__ import annotations

import json

from gold.aggregations import (
    build_all_gold_datasets_in_memory,
    compute_daily_sentiment,
    compute_hourly_sentiment,
    compute_pipeline_health,
    compute_source_performance,
    enrich_anomaly_alerts,
    enrich_trending_topics,
    save_metrics_snapshot,
)


def _sample_scored_rows() -> list[dict]:
    return [
        {
            "post_id": "p1",
            "source": "reddit",
            "author_id": "user_a",
            "language": "fr",
            "created_date": "2026-05-01",
            "created_at": "2026-05-01T10:15:00Z",
            "text_length": 42,
            "likes_count": 10,
            "comments_count": 4,
            "sentiment": "positive",
            "sentiment_polarity": 1.0,
            "confidence": 0.88,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
        {
            "post_id": "p2",
            "source": "reddit",
            "author_id": "user_b",
            "language": "fr",
            "created_date": "2026-05-01",
            "created_at": "2026-05-01T10:45:00Z",
            "text_length": 58,
            "likes_count": 2,
            "comments_count": 6,
            "sentiment": "negative",
            "sentiment_polarity": -1.0,
            "confidence": 0.92,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
        {
            "post_id": "p3",
            "source": "youtube",
            "author_id": "user_c",
            "language": "en",
            "created_date": "2026-05-02",
            "created_at": "2026-05-02T14:05:00Z",
            "text_length": 30,
            "likes_count": 20,
            "comments_count": 5,
            "sentiment": "positive",
            "sentiment_polarity": 1.0,
            "confidence": 0.80,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
        {
            "post_id": "p4",
            "source": "youtube",
            "author_id": "user_c",
            "language": "en",
            "created_date": "2026-05-02",
            "created_at": "2026-05-02T14:50:00Z",
            "text_length": 50,
            "likes_count": 4,
            "comments_count": 1,
            "sentiment": "neutral",
            "sentiment_polarity": 0.0,
            "confidence": 0.60,
            "model_name": "logistic_regression",
            "model_version": "v2",
        },
    ]


def test_compute_daily_and_hourly_sentiment():
    rows = _sample_scored_rows()
    daily = compute_daily_sentiment(rows, computed_at="2026-05-02T16:00:00Z")
    assert len(daily) == 2

    reddit_day = next(r for r in daily if r["source"] == "reddit")
    assert reddit_day["total_posts"] == 2
    assert reddit_day["positive_count"] == 1
    assert reddit_day["negative_count"] == 1
    assert reddit_day["net_sentiment_score"] == 0.0
    assert reddit_day["avg_engagement"] == 11.0  # (10+4+2+6)/2

    yt_day = next(r for r in daily if r["source"] == "youtube")
    assert yt_day["net_sentiment_score"] == 50.0  # (1 - 0)/2 * 100
    assert yt_day["avg_confidence"] == 0.7

    hourly = compute_hourly_sentiment(rows, computed_at="2026-05-02T16:00:00Z")
    assert len(hourly) == 2
    assert hourly[0]["event_hour"] == "2026-05-01 10:00:00"
    assert hourly[0]["negative_ratio"] == 0.5


def test_compute_source_performance():
    rows = _sample_scored_rows()
    perf = compute_source_performance(rows, computed_at="2026-05-02T16:00:00Z")
    assert len(perf) == 2

    by_source = {p["source"]: p for p in perf}
    assert by_source["reddit"]["unique_authors"] == 2
    assert by_source["youtube"]["unique_authors"] == 1
    assert by_source["youtube"]["avg_text_length"] == 40.0
    assert by_source["reddit"]["total_likes"] == 12


def test_enrich_trending_topics_and_anomaly_alerts():
    topics = enrich_trending_topics(
        [
            {
                "created_date": "2026-05-02",
                "source": "reddit",
                "language": "fr",
                "term_type": "hashtag",
                "term": "panne",
                "mention_count": 10,
                "positive_count": 1,
                "neutral_count": 1,
                "negative_count": 8,
                "avg_sentiment_score": -0.7,
                "rank": 1,
            },
            {
                "created_date": "2026-05-02",
                "source": "youtube",
                "language": "en",
                "term_type": "hashtag",
                "term": "launch",
                "mention_count": 8,
                "positive_count": 7,
                "neutral_count": 1,
                "negative_count": 0,
                "avg_sentiment_score": 0.875,
                "rank": 1,
            },
        ]
    )
    by_term = {t["term"]: t for t in topics}
    assert by_term["panne"]["dominant_sentiment"] == "negative"
    assert by_term["panne"]["negative_ratio"] == 0.8
    assert by_term["launch"]["dominant_sentiment"] == "positive"

    alerts = enrich_anomaly_alerts(
        [
            {
                "window_key": "2026-05-02",
                "window_granularity": "day",
                "total_posts": 50,
                "negative_count": 35,
                "neutral_count": 10,
                "positive_count": 5,
                "negative_ratio": 0.70,
                "baseline_mean": 0.20,
                "baseline_std": 0.10,
                "z_score": 5.0,
                "is_anomaly": True,
                "severity": "critical",
                "top_negative_terms": "panne, bug, lenteur",
            }
        ]
    )
    assert len(alerts) == 1
    assert alerts[0]["alert_id"].startswith("alert_")
    assert "Escalade immédiate" in alerts[0]["recommended_action"]


def test_pipeline_health_and_snapshot(tmp_path):
    rows = _sample_scored_rows()
    alerts = enrich_anomaly_alerts(
        [
            {
                "window_key": "2026-05-02",
                "window_granularity": "day",
                "total_posts": 10,
                "negative_count": 8,
                "neutral_count": 1,
                "positive_count": 1,
                "negative_ratio": 0.8,
                "baseline_mean": 0.2,
                "baseline_std": 0.1,
                "z_score": 3.2,
                "is_anomaly": True,
                "severity": "critical",
                "top_negative_terms": "crash",
            }
        ]
    )
    health = compute_pipeline_health(
        scored_rows=rows,
        anomaly_alerts=alerts,
        silver_count=4,
        quarantine_count=1,
    )
    assert health[0]["pipeline_status"] == "degraded"
    assert health[0]["quarantine_ratio"] == 0.2
    assert health[0]["ml_coverage_ratio"] == 1.0
    assert health[0]["active_model_name"] == "logistic_regression"

    all_gold = build_all_gold_datasets_in_memory(
        scored_rows=rows,
        trends_rows=[],
        anomaly_rows=alerts,
        silver_count=4,
        quarantine_count=1,
    )
    assert set(all_gold.keys()) == {
        "gold_sentiment_daily",
        "gold_sentiment_hourly",
        "gold_source_performance",
        "gold_trending_topics",
        "gold_anomaly_alerts",
        "gold_pipeline_health",
    }

    snap = save_metrics_snapshot(all_gold, tmp_path / "snapshot.json")
    loaded = json.loads(snap.read_text(encoding="utf-8"))
    assert loaded["pipeline_health"]["scored_posts_count"] == 4
    assert len(loaded["source_performance"]) == 2
