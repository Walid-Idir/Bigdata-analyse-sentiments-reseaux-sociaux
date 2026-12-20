# Plateforme Big Data d'Analyse des Sentiments sur les Réseaux Sociaux

Plateforme décisionnelle **Big Data & Machine Learning** permettant de collecter en continu des publications issues des réseaux sociaux, de les nettoyer dans un **Lakehouse Delta Lake (Bronze / Silver)**, de classifier automatiquement les opinions en **3 sentiments (`negative`, `neutral`, `positive`)**, d'identifier les **tendances** et de détecter les **pics anormaux de commentaires négatifs** pour la prise de décision métier.

---

## 1. Organisation du projet (Trinôme)

| Module | Rôle | Dossier | Statut |
|---|---|---|---|
| **Partie 1 — Data Engineering** | Collecte multi-sources, Kafka (KRaft), Spark Structured Streaming & Batch, Delta Lake **Bronze & Silver**, qualité & DLQ | [`data-engineering/`](data-engineering/) | Implémenté & validé |
| **Partie 2 — Data Science / ML** | NLP multilingue (FR/EN), Spark MLlib (4 modèles), benchmark Transformers (3 modèles), inférence Silver, tendances & détection d'anomalies | [`machine-learning/`](machine-learning/) | Implémenté & validé |
| **Partie 3 — BI / Gold & Gouvernance** | Couche Gold, orchestration Airflow, suivi MLflow, dashboards Superset & monitoring Grafana | *(consomme les tables Delta ML)* | Prêt à brancher |

---

## 2. Architecture globale (Kappa + Medallion)

```mermaid
flowchart TB
    subgraph SRC["1. Sources de donnees"]
        S1["Simulateur Python"]
        S2["Datasets CSV / Kaggle"]
        S3["Reddit API"]
        S4["YouTube Data API v3"]
    end

    subgraph M1["2. Partie 1 — Data Engineering (Membre 1 : data-engineering/)"]
        P["Collecte & Validation Pydantic\n(SocialPost + anonymisation PII)"]
        K1[("Kafka Topic\nsocial_posts (3 partitions)")]
        K2[("Kafka DLQ\nsocial_posts_dlq")]
        SS["Spark Structured Streaming\n(kafka_to_bronze.py)"]
        SB["Spark Batch Historique\n(historical_ingestion.py)"]
        BR[("Delta Lake Bronze\nlakehouse/bronze/social_posts")]
        B2S["PySpark Nettoyage & Deduplication\n(bronze_to_silver.py — Delta MERGE)"]
        QR[("Delta Quarantaine\nsocial_posts_quarantine")]
        SI[("Delta Lake Silver\nlakehouse/silver/social_posts")]
    end

    subgraph M2["3. Partie 2 — Machine Learning & NLP (Membre 2 : machine-learning/)"]
        INF["Inference Spark MLlib V2\n(models/predict.py — Delta MERGE)"]
        SC[("Delta Lake ML\nsocial_posts_scored")]
        TR["Analyse des Tendances\n(nlp/trends.py)"]
        TK[("Delta Lake ML\ntrending_keywords")]
        AN["Detection d'Anomalies\n(anomaly/detector.py — Z-score)"]
        SA[("Delta Lake ML\nsentiment_anomalies")]
    end

    subgraph M3["4. Partie 3 — BI & Decision (Membre 3)"]
        GLD["Couche Gold & Orchestration\n(Airflow + MLflow)"]
        BI["Dashboards & Alertes\n(Apache Superset + Grafana)"]
    end

    S1 & S2 & S3 & S4 --> P
    P -- "Valides" --> K1
    P -- "Invalides" --> K2
    K1 --> SS
    SS -- "Valides" --> BR
    SS -- "Corrompus" --> K2
    S2 --> SB --> BR
    BR --> B2S
    B2S -- "Propres" --> SI
    B2S -- "Rejetees" --> QR

    SI -- "Volume partage (ro)" --> INF --> SC
    SC --> TR --> TK
    SC --> AN --> SA

    SC & TK & SA --> GLD --> BI
```

---

## 3. Pipeline NLP & Machine Learning (Partie 2)

```mermaid
flowchart LR
    A["Delta Silver\n(text, language, created_date)"] --> B["Extraction pre-nettoyage\nHashtags + Signaux expressifs\n(!, ?, MAJUSCULES, longueur)"]
    B --> C["Nettoyage NLP\nMinuscules, accents FR conserves,\nmentions/URLs supprimees"]
    C --> D["RegexTokenizer\n+ StopWords FR/EN\n(negations conservees : pas, ne, not, never)"]
    D --> E["Unigrammes + Bigrammes\nNGram(n=2)"]
    E --> F["TF-IDF + Normalisation L2\nCountVectorizer (25k) + IDF + Normalizer"]
    F --> G["VectorAssembler\n(TF-IDF L2 + signaux expressifs)"]
    G --> H{"Classification\n(3 classes + class_weight)"}
    H --> I["Modele principal\nSpark MLlib Logistic Regression V2\n(streaming & batch distribue)"]
    H -. "Complement haute precision" .-> J["Modele pre-entraine HF\nnlptown mBERT 1-5 etoiles\n(predict_pretrained.py)"]
    I --> K[("Delta social_posts_scored\n(sentiment, polarity, confidence, probs)")]
```

---

## 4. Flux d'exécution bout en bout (`run_project.ps1`)

```mermaid
sequenceDiagram
    autonumber
    participant User as Script run_project.ps1
    participant Kafka as Apache Kafka (KRaft)
    participant SparkM1 as Spark Master (Membre 1)
    participant Silver as Delta Lake Silver
    participant ML as Spark MLlib Runner (Membre 2)
    participant MLOut as Delta Lake ML (Scored / Trends / Anomalies)

    User->>Kafka: Creation idempotente des topics (social_posts, social_posts_dlq)
    User->>SparkM1: Producer (simulator / csv / reddit / youtube)
    SparkM1->>Kafka: Envoi valides -> social_posts | invalides -> social_posts_dlq
    User->>SparkM1: kafka_to_bronze.py (Structured Streaming availableNow)
    Kafka->>SparkM1: Consommation micro-batch avec checkpoints
    SparkM1->>Silver: bronze_to_silver.py (Nettoyage + Delta MERGE post_id)
    User->>ML: run_ml_pipeline.py --skip-train
    Silver->>ML: Lecture directe Delta Lake Silver (volume monte read-only)
    ML->>MLOut: Delta MERGE -> social_posts_scored
    ML->>MLOut: Extraction Top 10 -> trending_keywords
    ML->>MLOut: Detection pics negatifs (Z-score) -> sentiment_anomalies
```

---

## 5. Stack technique

| Domaine | Technologies |
|---|---|
| **Ingestion & Streaming** | Python 3.12, Pydantic 2.10, `confluent-kafka 2.6.1`, Apache Kafka `3.9.0` (KRaft) |
| **Traitement distribué & Lakehouse** | Apache Spark `3.5.3` (Java 17 / Scala 2.12), Delta Lake `3.2.1` |
| **NLP & Machine Learning** | Spark MLlib (TF-IDF L2, `LogisticRegression`, `NaiveBayes`, `LinearSVC`, `RandomForest`), HuggingFace `transformers` (`nlptown`, `XLM-RoBERTa`, `DistilBERT`) |
| **Orchestration & Conteneurs** | Docker Compose unifié (`de-kafka`, `de-spark-master`, `de-spark-worker`, `ml-sentiment-runner`), MLflow (optionnel) |
| **Tests & Qualité** | Pytest (`test_collector`, `test_producer`, `test_transformations`, `test_preprocessing`, `test_evaluate`, `test_trends_and_anomaly`, `test_spark_ml`) |

---

## 6. Résultats expérimentaux (Benchmark réel FR / EN)

Comparaison sur **9 000 avis réels FR/EN équilibrés** (`4 500 FR` + `4 500 EN`, `3 000` par classe via `clapAI/MultiLingualSentiment`) :

| Modèle | Famille | Accuracy | **Macro F1** | F1 `negative` | F1 `neutral` | F1 `positive` | Rôle |
|---|---|---|---|---|---|---|---|
| **Logistic Regression V2** | Spark MLlib (TF-IDF L2) | **0.6556** | **0.6557** | 0.6738 | **0.6156** | 0.6777 | **Principal (production Spark)** |
| **`nlptown/bert-base-multilingual-uncased-sentiment`** | Transformer (mBERT 1–5★) | 0.6467 | 0.6275 | **0.7184** | 0.4375 | **0.7265** | **Complémentaire pré-entraîné** |
| Naive Bayes V2 | Spark MLlib (TF-IDF L2) | 0.6450 | 0.6446 | — | — | — | Baseline rapide (`38.6 s` CV=3) |
| LinearSVC V2 (`OneVsRest`) | Spark MLlib (TF-IDF L2) | 0.6389 | 0.6381 | — | — | — | Comparaison |
| `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Transformer (XLM-R) | 0.6033 | 0.5511 | 0.6957 | 0.2698 | 0.6878 | Benchmark zero-shot |
| Random Forest V2 | Spark MLlib (TF-IDF L2) | 0.5723 | 0.5733 | — | — | — | Comparaison |
| `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | Transformer (DistilBERT) | 0.5133 | 0.4381 | 0.6055 | 0.0870 | 0.6217 | Benchmark léger |

> **Progression V1 → V2 (Spark MLlib `Logistic Regression`)** : Accuracy `0.5472 → 0.6556` (**+10.8 pts**), Macro F1 `0.5339 → 0.6557` (**+12.2 pts**), rappel `negative` `0.3704 → 0.6628` (**+29.2 pts**).

---

## 7. Démarrage rapide (Windows PowerShell)

### Prérequis
- Docker Desktop démarré
- Python 3.12+ (optionnel pour les scripts locaux)

### Exécution complète en une commande

```powershell
# 1. Démarrer la stack unifiée (Kafka + Spark + ML) et exécuter Partie 1 -> Partie 2
.\run_project.ps1 -Source simulator -Count 50

# 2. Arrêter les conteneurs
docker compose down
```

### Interfaces Web
- **Spark Master UI** : http://localhost:8080
- **Spark Worker UI** : http://localhost:8081

---

## 8. Contrats de données Delta Lake (vers Membre 3 — Gold / BI)

| Table Delta Lake | Producteur | Clé / Partition | Colonnes clés |
|---|---|---|---|
| `data-engineering/lakehouse/silver/social_posts` | Membre 1 | `post_id` / `created_date` | `text`, `language`, `source`, `created_at`, `likes_count`, `comments_count`, `metadata` |
| `machine-learning/lakehouse/ml/social_posts_scored` | Membre 2 | `post_id` / `created_date` | Colonnes Silver + `sentiment`, `sentiment_polarity` (`-1/0/+1`), `confidence`, `prob_*`, `hashtags`, `model_version` |
| `machine-learning/lakehouse/ml/trending_keywords` | Membre 2 | `created_date` | `term_type` (`hashtag`/`keyword`/`bigram`), `term`, `mention_count`, `positive/neutral/negative_count`, `avg_sentiment_score`, `rank` |
| `machine-learning/lakehouse/ml/sentiment_anomalies` | Membre 2 | `window_key` | `total_posts`, `negative_count`, `negative_ratio`, `baseline_mean`, `z_score`, `is_anomaly`, `severity`, `top_negative_terms` |

---

## 9. Structure du dépôt & Documentation détaillée

```text
.
├── docker-compose.yml          # Stack unifiée (Kafka + Spark Master/Worker + ML Runner)
├── run_project.ps1             # Orchestrateur bout en bout (Partie 1 -> Partie 2)
├── README.md                   # Documentation globale (ce fichier)
├── data-engineering/           # Module Membre 1 — Data Engineer
│   └── README.md
└── machine-learning/           # Module Membre 2 — Data Scientist
    └── README.md
```

- Documentation complète **Data Engineering** : [`data-engineering/README.md`](data-engineering/README.md)
- Documentation complète **Machine Learning / NLP** : [`machine-learning/README.md`](machine-learning/README.md)
