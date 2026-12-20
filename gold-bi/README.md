# Plateforme Big Data d'Analyse des Sentiments — Module Gold / BI / Orchestration / Monitoring (Membre 3)

Ce dossier implémente le périmètre **Membre 3 – Analytics Engineer / BI & MLOps** :
- **Couche Gold (Delta Lake)** : construction de **6 tables analytiques** à partir des sorties ML du Membre 2 (`social_posts_scored`, `trending_keywords`, `sentiment_anomalies`) et des compteurs qualité Silver du Membre 1.
- **Data Mart PostgreSQL (`analytics`)** : chargement SQL idempotent + vues analytiques prêtes pour la BI.
- **Orchestration Apache Airflow** : 2 DAGs prêts à l'emploi (`sentiment_platform_end_to_end` horaire et `sentiment_ml_retraining_mlflow` hebdomadaire).
- **MLOps MLflow centralisé** : serveur Tracking sur PostgreSQL + synchronisation automatique des rapports d'évaluation du Membre 2 (`mlflow_ops/sync_experiments.py`).
- **Business Intelligence Apache Superset** : connexion PostgreSQL et datasets Gold pré-enregistrés automatiquement (`bootstrap_superset.py`) + requêtes SQL Lab (`superset/sql/kpi_queries.sql`).
- **Monitoring & Alerting Prometheus + Grafana** : exportateur HTTP de métriques Gold (`:9108/metrics`), règles d'alerte PromQL (`alert_rules.yml`) et dashboard Grafana pré-provisionné (`sentiment_platform_overview.json`).

---

## 1. Architecture du module

```text
Sorties ML (Membre 2) : social_posts_scored | trending_keywords | sentiment_anomalies
Sorties Silver (Membre 1) : social_posts | social_posts_quarantine
        │
        ▼
[gold/aggregations.py] PySpark + Delta Lake 3.2.1
        ├──► lakehouse/gold/ (6 tables Gold Delta Lake)
        ├──► monitoring/snapshots/gold_metrics_snapshot.json
        │
        ▼
[gold/export_to_warehouse.py] ──► PostgreSQL (`sentiment_analytics`, schéma `analytics`)
        │                               ├──► Apache Superset (:8088) — Dashboards BI & SQL Lab
        │                               └──► Grafana (:3000) — Panneaux SQL analytiques
        │
        ├──► [monitoring/metrics_exporter.py] (:9108) ──► Prometheus (:9090 + alert_rules) ──► Grafana (:3000)
        ├──► [mlflow_ops/sync_experiments.py] ──► Serveur MLflow (:5000)
        └──► Apache Airflow (:8085) — Orchestration bout-en-bout & réentraînement ML
```

---

## 2. Tables Gold & Vues BI produites

| Table / Vue | Granularité | Colonnes clés | Consommateur |
|---|---|---|---|
| `gold_sentiment_daily` | Jour × Source × Langue | `total_posts`, `positive/neutral/negative_pct`, `net_sentiment_score`, `avg_polarity`, `avg_confidence`, `avg_engagement` | Superset / Grafana |
| `gold_sentiment_hourly` | Heure × Source | `event_hour`, `total_posts`, `negative_ratio`, `avg_polarity`, `avg_confidence` | Superset / Grafana |
| `gold_source_performance` | Source (`reddit`, `youtube`, `csv`, `simulator`) | `total_posts`, `unique_authors`, `net_sentiment_score`, `total_likes`, `total_comments`, `avg_text_length` | Superset / Prometheus |
| `gold_trending_topics` | Jour × Type (`hashtag`/`keyword`/`bigram`) × Terme | `mention_count`, `positive_ratio`, `negative_ratio`, `avg_sentiment_score`, `dominant_sentiment`, `rank` | Superset / Grafana |
| `gold_anomaly_alerts` | Fenêtre temporelle | `alert_id`, `severity`, `z_score`, `negative_ratio`, `top_negative_terms`, `recommended_action`, `is_anomaly` | Grafana / Prometheus / Superset |
| `gold_pipeline_health` | Snapshot d'exécution | `pipeline_status`, `silver_posts_count`, `quarantine_ratio`, `ml_coverage_ratio`, `critical_anomalies_count`, `active_model_name` | Prometheus / Grafana |
| `fact_social_posts_scored` | Post (`post_id`) | Fait curaté (texte, sentiment, probabilités, modèle) pour drill-down SQL Lab | Superset |
| `v_executive_kpis` | Vue globale | KPIs consolidés (volume, NSS, % négatif, confiance moyenne, engagement) | Superset |
| `v_active_anomaly_alerts` | Vue filtrée | Alertes actives triées par sévérité (`critical` puis `warning`) et Z-score | Superset / Grafana |
| `v_top_hashtags_sentiment` | Vue agrégée | Top hashtags avec volumes par polarité et score moyen | Superset |

---

## 3. Démarrage rapide

### Option A — Stack complète unifiée (recommandé, depuis la racine du dépôt)

```powershell
# Lance Membres 1 + 2 + 3 et exécute tout le pipeline bout-en-bout
.\run_project.ps1 -Source simulator -Count 40
```

### Option B — Exécution autonome du module Membre 3

```powershell
cd gold-bi
Copy-Item .env.example .env

# Construire et démarrer les services BI / Orchestration / Monitoring
docker compose up -d --build

# Exécuter le pipeline Gold -> PostgreSQL -> MLflow
docker exec gold-bi-runner python3 -m scripts.run_gold_pipeline --input-format delta --output-format delta
```

---

## 4. Interfaces Web & Identifiants par défaut

| Service | URL | Identifiants par défaut | Rôle |
|---|---|---|---|
| **MLflow UI** | http://localhost:5000 | — | Suivi des expériences NLP, métriques et artefacts |
| **Apache Airflow** | http://localhost:8085 | `admin` / `admin` | Orchestration des DAGs (`sentiment_platform_end_to_end`, `sentiment_ml_retraining_mlflow`) |
| **Apache Superset** | http://localhost:8088 | `admin` / `admin` | Tableaux de bord BI exécutifs & SQL Lab (`Sentiment Gold Warehouse`) |
| **Prometheus** | http://localhost:9090 | — | Métriques temps réel & règles d'alerting (`alert_rules.yml`) |
| **Gold Metrics Exporter** | http://localhost:9108/metrics | — | Endpoint Prometheus exposé à partir de la couche Gold |
| **Grafana** | http://localhost:3000 | `admin` / `admin` | Dashboard pré-provisionné *Plateforme Big Data — Analyse des Sentiments & Alerting* |

---

## 5. Règles d'alerting Prometheus configurées

Définies dans [`monitoring/prometheus/alert_rules.yml`](monitoring/prometheus/alert_rules.yml) :
- `CriticalNegativeSentimentAnomaly` : déclenchée dès qu'au moins 1 anomalie critique (`Z-score >= 2.5`) est active.
- `WarningNegativeSentimentAnomaly` : pic modéré de sentiments négatifs (`Z-score >= 1.8`).
- `HighNegativeSentimentRatioBySource` : ratio négatif > 45 % sur une plateforme donnée pendant 5 min.
- `HighDataQuarantineRatio` : taux de rejet Bronze → Silver > 20 %.
- `GoldPipelineDegraded` : statut global du pipeline en état dégradé (`status_code >= 2`).
- `GoldMetricsExporterDown` : indisponibilité de l'exportateur Prometheus.

---

## 6. Tests Pytest

```powershell
cd gold-bi
$env:PYTHONPATH = "."
pytest -v tests
```

Les tests unitaires (agrégations Gold, export SQL/SQLite, exportateur Prometheus, synchronisation MLflow, validation syntaxique/structurelle des DAGs Airflow, validation JSON/YAML Grafana/Prometheus/Compose) s'exécutent localement sans Spark ni Docker. Le test d'intégration `tests/test_gold_spark.py` s'active automatiquement dans un environnement PySpark (ou via `docker exec gold-bi-runner pytest -v /gold/tests`).
