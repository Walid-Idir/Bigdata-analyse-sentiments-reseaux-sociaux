# Plateforme Big Data d'Analyse des Sentiments sur les Réseaux Sociaux

Ce dépôt regroupe dans **un seul projet unifié** :
- **Partie 1 — Data Engineering (Membre 1)** : [`data-engineering/`](data-engineering/) — collecte multi-sources, Apache Kafka (KRaft), Spark Structured Streaming & Batch, Delta Lake **Bronze & Silver**, contrôles qualité.
- **Partie 2 — Data Science / Machine Learning (Membre 2)** : [`machine-learning/`](machine-learning/) — NLP multilingue (FR/EN), comparaison Spark MLlib (`Naive Bayes`, `Logistic Regression`, `LinearSVC`, `Random Forest`) + benchmark Transformers HuggingFace (`nlptown`, `XLM-RoBERTa`, `DistilBERT`), inférence sur **Silver**, analyse des tendances et détection d'anomalies.
- **Partie 3 — BI / Gold (Membre 3)** *(à brancher)* : consomme les tables Delta `social_posts_scored`, `trending_keywords` et `sentiment_anomalies` pour Airflow, MLflow, Superset et Grafana.

---

## Architecture unifiée

```text
Sources (Simulateur / CSV / Reddit / YouTube)
        │
        ▼  [Partie 1 — Membre 1 : data-engineering/]
Kafka (`social_posts` + `social_posts_dlq`)
        │
        ▼
Spark Structured Streaming / Batch ──► Delta Lake Bronze
        │
        ▼
PySpark (`bronze_to_silver.py`)    ──► Delta Lake Silver (`data-engineering/lakehouse/silver/social_posts`)
        │
        ▼  [Partie 2 — Membre 2 : machine-learning/]  (volume partagé read-only)
Inférence Spark MLlib V2 (`models/predict.py`) ──► Delta Lake `machine-learning/lakehouse/ml/social_posts_scored`
        ├──► `nlp/trends.py`                   ──► Delta Lake `machine-learning/lakehouse/ml/trending_keywords`
        └──► `anomaly/detector.py`             ──► Delta Lake `machine-learning/lakehouse/ml/sentiment_anomalies`
```

---

## Démarrage en une commande (Windows PowerShell)

```powershell
# Démarrer toute la stack (Kafka + Spark + ML) et exécuter Partie 1 -> Partie 2
.\run_project.ps1 -Source simulator -Count 40
```

Interfaces Web :
- **Spark Master UI** : http://localhost:8080
- **Spark Worker UI** : http://localhost:8081

---

## Modèles retenus (Partie 2)

| Rôle | Modèle | Accuracy | **Macro F1** | F1 `negative` | F1 `positive` |
|---|---|---|---|---|---|
| **Principal (Spark MLlib, streaming)** | `Logistic Regression V2` (TF-IDF L2, 9 000 avis FR/EN) | **0.6556** | **0.6557** | 0.6738 | 0.6777 |
| **Complémentaire (pré-entraîné HF)** | `nlptown/bert-base-multilingual-uncased-sentiment` | 0.6467 | 0.6275 | **0.7184** | **0.7265** |

Détails techniques complets :
- [data-engineering/README.md](data-engineering/README.md)
- [machine-learning/README.md](machine-learning/README.md)

