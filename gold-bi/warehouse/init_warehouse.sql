-- =============================================================================
-- Initialisation PostgreSQL — Stack Unifiée BI / MLOps / Orchestration (Membre 3)
-- Crée les bases séparées pour MLflow, Superset, Airflow ainsi que le schéma
-- analytique `analytics` dans la base par défaut `sentiment_analytics`.
-- =============================================================================

SELECT 'CREATE DATABASE mlflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'mlflow')\gexec

SELECT 'CREATE DATABASE superset'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'superset')\gexec

SELECT 'CREATE DATABASE airflow'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'airflow')\gexec

-- Schéma analytique dédié aux tables Gold dans `sentiment_analytics`
CREATE SCHEMA IF NOT EXISTS analytics;

-- Table factuelle curatée des posts scorés (optionnellement alimentée par export_to_warehouse.py)
CREATE TABLE IF NOT EXISTS analytics.fact_social_posts_scored (
    post_id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    language TEXT,
    author_id TEXT,
    text TEXT,
    created_date DATE,
    created_at TIMESTAMP,
    likes_count INTEGER DEFAULT 0,
    comments_count INTEGER DEFAULT 0,
    sentiment TEXT NOT NULL,
    sentiment_index INTEGER,
    sentiment_polarity DOUBLE PRECISION,
    confidence DOUBLE PRECISION,
    prob_negative DOUBLE PRECISION,
    prob_neutral DOUBLE PRECISION,
    prob_positive DOUBLE PRECISION,
    model_name TEXT,
    model_version TEXT,
    scored_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS analytics.gold_sentiment_daily (
    created_date TEXT NOT NULL,
    source TEXT NOT NULL,
    language TEXT NOT NULL,
    total_posts INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    neutral_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    positive_pct DOUBLE PRECISION NOT NULL,
    neutral_pct DOUBLE PRECISION NOT NULL,
    negative_pct DOUBLE PRECISION NOT NULL,
    net_sentiment_score DOUBLE PRECISION NOT NULL,
    avg_polarity DOUBLE PRECISION NOT NULL,
    avg_confidence DOUBLE PRECISION NOT NULL,
    total_likes INTEGER NOT NULL,
    total_comments INTEGER NOT NULL,
    avg_engagement DOUBLE PRECISION NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.gold_sentiment_hourly (
    event_hour TEXT NOT NULL,
    created_date TEXT NOT NULL,
    source TEXT NOT NULL,
    total_posts INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    neutral_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    negative_ratio DOUBLE PRECISION NOT NULL,
    avg_polarity DOUBLE PRECISION NOT NULL,
    avg_confidence DOUBLE PRECISION NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.gold_source_performance (
    source TEXT PRIMARY KEY,
    total_posts INTEGER NOT NULL,
    unique_authors INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    neutral_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    positive_pct DOUBLE PRECISION NOT NULL,
    neutral_pct DOUBLE PRECISION NOT NULL,
    negative_pct DOUBLE PRECISION NOT NULL,
    net_sentiment_score DOUBLE PRECISION NOT NULL,
    avg_polarity DOUBLE PRECISION NOT NULL,
    avg_confidence DOUBLE PRECISION NOT NULL,
    total_likes INTEGER NOT NULL,
    total_comments INTEGER NOT NULL,
    avg_text_length DOUBLE PRECISION NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.gold_trending_topics (
    created_date TEXT NOT NULL,
    source TEXT NOT NULL,
    language TEXT NOT NULL,
    term_type TEXT NOT NULL,
    term TEXT NOT NULL,
    mention_count INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    neutral_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    positive_ratio DOUBLE PRECISION NOT NULL,
    negative_ratio DOUBLE PRECISION NOT NULL,
    avg_sentiment_score DOUBLE PRECISION NOT NULL,
    dominant_sentiment TEXT NOT NULL,
    rank INTEGER NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.gold_anomaly_alerts (
    alert_id TEXT PRIMARY KEY,
    window_key TEXT NOT NULL,
    window_granularity TEXT NOT NULL,
    total_posts INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    neutral_count INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    negative_ratio DOUBLE PRECISION NOT NULL,
    baseline_mean DOUBLE PRECISION NOT NULL,
    baseline_std DOUBLE PRECISION NOT NULL,
    z_score DOUBLE PRECISION NOT NULL,
    is_anomaly BOOLEAN NOT NULL,
    severity TEXT NOT NULL,
    top_negative_terms TEXT,
    recommended_action TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    computed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS analytics.gold_pipeline_health (
    snapshot_id TEXT PRIMARY KEY,
    pipeline_status TEXT NOT NULL,
    silver_posts_count INTEGER NOT NULL,
    quarantine_posts_count INTEGER NOT NULL,
    quarantine_ratio DOUBLE PRECISION NOT NULL,
    scored_posts_count INTEGER NOT NULL,
    ml_coverage_ratio DOUBLE PRECISION NOT NULL,
    positive_posts_count INTEGER NOT NULL,
    neutral_posts_count INTEGER NOT NULL,
    negative_posts_count INTEGER NOT NULL,
    global_net_sentiment_score DOUBLE PRECISION NOT NULL,
    global_avg_confidence DOUBLE PRECISION NOT NULL,
    critical_anomalies_count INTEGER NOT NULL,
    warning_anomalies_count INTEGER NOT NULL,
    active_model_name TEXT NOT NULL,
    active_model_version TEXT NOT NULL,
    latest_post_date TEXT NOT NULL,
    computed_at TEXT NOT NULL
);

-- Index analytiques pour Superset & Grafana
CREATE INDEX IF NOT EXISTS idx_gold_daily_date_source ON analytics.gold_sentiment_daily (created_date, source);
CREATE INDEX IF NOT EXISTS idx_gold_hourly_hour ON analytics.gold_sentiment_hourly (event_hour);
CREATE INDEX IF NOT EXISTS idx_gold_topics_type_rank ON analytics.gold_trending_topics (term_type, rank);
CREATE INDEX IF NOT EXISTS idx_gold_alerts_severity ON analytics.gold_anomaly_alerts (severity, is_anomaly);

-- Vues SQL prêtes à l'emploi pour Apache Superset et Grafana
CREATE OR REPLACE VIEW analytics.v_executive_kpis AS
SELECT
    COALESCE(SUM(total_posts), 0) AS total_posts,
    COALESCE(SUM(positive_count), 0) AS positive_posts,
    COALESCE(SUM(neutral_count), 0) AS neutral_posts,
    COALESCE(SUM(negative_count), 0) AS negative_posts,
    CASE
        WHEN COALESCE(SUM(total_posts), 0) > 0
        THEN ROUND((100.0 * (SUM(positive_count) - SUM(negative_count)) / SUM(total_posts))::numeric, 2)
        ELSE 0
    END AS net_sentiment_score,
    CASE
        WHEN COALESCE(SUM(total_posts), 0) > 0
        THEN ROUND((100.0 * SUM(negative_count) / SUM(total_posts))::numeric, 2)
        ELSE 0
    END AS negative_pct,
    CASE
        WHEN COALESCE(SUM(total_posts), 0) > 0
        THEN ROUND((SUM(avg_confidence * total_posts) / SUM(total_posts))::numeric, 4)
        ELSE 0
    END AS avg_model_confidence,
    COALESCE(SUM(total_likes), 0) AS total_likes,
    COALESCE(SUM(total_comments), 0) AS total_comments
FROM analytics.gold_source_performance;

CREATE OR REPLACE VIEW analytics.v_active_anomaly_alerts AS
SELECT
    alert_id,
    window_key,
    window_granularity,
    severity,
    z_score,
    negative_ratio,
    baseline_mean,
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

CREATE OR REPLACE VIEW analytics.v_top_hashtags_sentiment AS
SELECT
    term AS hashtag,
    SUM(mention_count) AS total_mentions,
    SUM(positive_count) AS positive_mentions,
    SUM(neutral_count) AS neutral_mentions,
    SUM(negative_count) AS negative_mentions,
    ROUND(AVG(avg_sentiment_score)::numeric, 4) AS avg_sentiment_score
FROM analytics.gold_trending_topics
WHERE term_type = 'hashtag'
GROUP BY term
ORDER BY total_mentions DESC;
