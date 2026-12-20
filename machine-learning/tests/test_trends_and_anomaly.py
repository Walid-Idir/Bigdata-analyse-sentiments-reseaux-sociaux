"""Tests unitaires de l'analyse des tendances et de la détection d'anomalies."""

from anomaly.detector import detect_anomalies_from_posts
from data.sample_data import generate_silver_like_posts
from nlp.trends import compute_trends_python


def test_compute_trends_ranks_hashtags_and_computes_polarity() -> None:
    rows = [
        {"created_date": "2026-01-10", "sentiment": "negative", "text": "Grosse panne application #Bug #Panne"},
        {"created_date": "2026-01-10", "sentiment": "negative", "text": "Encore un crash après mise à jour #bug"},
        {"created_date": "2026-01-10", "sentiment": "positive", "text": "Super interface rapide #ux"},
    ]
    trends = compute_trends_python(rows, top_n=5)
    hashtags = [t for t in trends if t["term_type"] == "hashtag"]
    assert hashtags[0]["term"] == "bug"
    assert hashtags[0]["mention_count"] == 2
    assert hashtags[0]["negative_count"] == 2
    assert hashtags[0]["avg_sentiment_score"] == -1.0
    assert hashtags[0]["rank"] == 1


def test_detect_anomalies_flags_injected_negative_spike() -> None:
    posts = generate_silver_like_posts(days=10, posts_per_day=15, spike_day_offset=2, seed=42)
    # Assigner le sentiment attendu d'après le texte pour isoler le test du détecteur
    scored = []
    for p in posts:
        txt = p["text"].lower()
        if any(w in txt for w in ("plante", "mauvaise", "crashing", "outage", "déçu", "terrible", "frustrating", "poor", "refund", "late", "disappointed", "would not", "impossible", "beaucoup trop", "qualité décevante", "ne recommande", "endommagé", "lente")):
            sentiment = "negative"
        elif any(w in txt for w in ("excellent", "satisfait", "rapide", "super", "adore", "impressionné", "parfaite", "bonne surprise", "amazing", "great", "love", "best", "exceeded", "reliable", "clean", "impressed")):
            sentiment = "positive"
        else:
            sentiment = "neutral"
        scored.append({**p, "sentiment": sentiment})

    anomalies = detect_anomalies_from_posts(
        scored_rows=scored,
        window="day",
        zscore_warning=1.8,
        zscore_critical=2.5,
        min_negative_ratio=0.40,
        min_posts=5,
    )
    assert len(anomalies) == 10
    flagged = [a for a in anomalies if a["is_anomaly"]]
    assert len(flagged) >= 1
    peak = max(anomalies, key=lambda a: a["negative_ratio"])
    assert peak["is_anomaly"] is True
    assert peak["severity"] in {"warning", "critical"}
    assert peak["top_negative_terms"] != ""


def test_detect_anomalies_ignores_tiny_windows() -> None:
    rows = [
        {"created_date": f"2026-01-0{i}", "sentiment": "positive", "text": "great"} for i in range(1, 6)
    ] + [{"created_date": "2026-01-06", "sentiment": "negative", "text": "bad"}]
    anomalies = detect_anomalies_from_posts(rows, min_posts=5)
    assert all(not a["is_anomaly"] for a in anomalies)

