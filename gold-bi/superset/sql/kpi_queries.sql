-- =============================================================================
-- Requêtes SQL prêtes pour Apache Superset (SQL Lab & Charts)
-- Source : Sentiment Gold Warehouse (schéma `analytics`)
-- =============================================================================

-- 1. KPIs exécutifs globaux (Big Number Cards)
SELECT
    total_posts,
    positive_posts,
    neutral_posts,
    negative_posts,
    net_sentiment_score,
    negative_pct,
    avg_model_confidence,
    total_likes,
    total_comments
FROM analytics.v_executive_kpis;

-- 2. Évolution journalière des sentiments & Net Sentiment Score (Time Series)
SELECT
    created_date,
    SUM(positive_count) AS positive_posts,
    SUM(neutral_count) AS neutral_posts,
    SUM(negative_count) AS negative_posts,
    ROUND(AVG(net_sentiment_score)::numeric, 2) AS avg_net_sentiment_score,
    ROUND(AVG(avg_confidence)::numeric, 4) AS avg_confidence
FROM analytics.gold_sentiment_daily
GROUP BY created_date
ORDER BY created_date;

-- 3. Comparatif par plateforme sociale (Bar Chart / Table)
SELECT
    source,
    total_posts,
    unique_authors,
    positive_pct,
    neutral_pct,
    negative_pct,
    net_sentiment_score,
    avg_confidence,
    total_likes,
    total_comments
FROM analytics.gold_source_performance
ORDER BY total_posts DESC;

-- 4. Répartition des sentiments par langue (Stacked Bar Chart)
SELECT
    language,
    SUM(positive_count) AS positive_posts,
    SUM(neutral_count) AS neutral_posts,
    SUM(negative_count) AS negative_posts,
    SUM(total_posts) AS total_posts
FROM analytics.gold_sentiment_daily
GROUP BY language
ORDER BY total_posts DESC;

-- 5. Top 15 hashtags & mots-clés tendances avec tonalité (Word Cloud / Horizontal Bar)
SELECT
    term_type,
    term,
    SUM(mention_count) AS total_mentions,
    ROUND(AVG(avg_sentiment_score)::numeric, 4) AS avg_sentiment_score,
    MAX(dominant_sentiment) AS dominant_sentiment
FROM analytics.gold_trending_topics
GROUP BY term_type, term
ORDER BY total_mentions DESC
LIMIT 15;

-- 6. Alertes et pics d'anomalies négatives détectées (Alert Table)
SELECT
    alert_id,
    window_key,
    window_granularity,
    severity,
    z_score,
    ROUND((negative_ratio * 100)::numeric, 2) AS negative_pct,
    total_posts,
    negative_count,
    top_negative_terms,
    recommended_action,
    detected_at
FROM analytics.gold_anomaly_alerts
WHERE is_anomaly = TRUE
ORDER BY
    CASE severity WHEN 'critical' THEN 1 WHEN 'warning' THEN 2 ELSE 3 END,
    z_score DESC;

-- 7. Santé du pipeline Lakehouse & couverture ML
SELECT
    snapshot_id,
    pipeline_status,
    silver_posts_count,
    quarantine_posts_count,
    quarantine_ratio,
    scored_posts_count,
    ml_coverage_ratio,
    critical_anomalies_count,
    warning_anomalies_count,
    active_model_name,
    active_model_version,
    latest_post_date
FROM analytics.gold_pipeline_health
ORDER BY computed_at DESC
LIMIT 10;
