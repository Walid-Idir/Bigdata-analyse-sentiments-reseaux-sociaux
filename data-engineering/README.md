# Plateforme Big Data d'Analyse des Sentiments — Module Data Engineering (Membre 1)

Ce dépôt implémente exclusivement le périmètre **Membre 1 – Data Engineer** : collecte multi-sources (dont APIs gratuites), transport via Apache Kafka, traitement temps réel et batch via Apache Spark, stockage Medallion **Delta Lake (Bronze & Silver)**, contrôles qualité, monitoring et tests Pytest.

> **Périmètre strict :** aucune classification des sentiments, aucun modèle ML et aucun dashboard BI ne sont exécutés ici. La couche **Silver** constitue le livrable propre et prêt à être consommé par le membre responsable du Machine Learning.

---

## 1. Architecture du pipeline

```text
Sources (CSV / Simulateur / Reddit API / YouTube API)
        │
        ▼
Collecte & Normalisation Python (`SocialPost`, anonymisation PII)
        │
        ├── Valides ──► Kafka Producer (clé = `post_id`, JSON UTF-8, idempotent)
        │                     │
        │                     ▼
        │             Kafka Topic `social_posts` (3 partitions)
        │                     │
        │                     ▼
        │       Spark Structured Streaming (`kafka_to_bronze.py` + checkpoints)
        │                     │
        │                     ├── Valides ──► Delta Lake Bronze (`lakehouse/bronze/social_posts`)
        │                     └── Corrompus ─┐
        │                                    ▼
        └── Invalides ─────────────► Kafka Topic `social_posts_dlq` (1 partition, rétention 14j)

CSV Historique ──► Spark Batch (`historical_ingestion.py`) ──► Delta Lake Bronze

Delta Lake Bronze ──► PySpark (`bronze_to_silver.py`)
                          ├── Propres & dédupliquées (Delta MERGE) ──► Delta Lake Silver (`lakehouse/silver/social_posts`)
                          └── Rejetées (dates / bornes / texte vide) ──► Quarantaine (`lakehouse/silver/social_posts_quarantine`)
```

---

## 2. Compatibilité des versions

| Composant | Version | Détails |
|---|---|---|
| **Python (local)** | `3.12+` | Environnement virtuel `.venv` |
| **Apache Kafka** | `3.9.0` | Image `apache/kafka:3.9.0` en mode **KRaft** (sans ZooKeeper) |
| **Apache Spark** | `3.5.3` | Image `apache/spark:3.5.3-java17-python3` (Java 17, Scala 2.12) |
| **Delta Lake** | `3.2.1` | `io.delta:delta-spark_2.12:3.2.1` & `delta-spark==3.2.1` |
| **Connecteur Spark-Kafka** | `3.5.3` | `org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3` |
| **Client Python Kafka** | `2.6.1` | `confluent-kafka` (évite tout conflit d'import avec le dossier `kafka/`) |
| **Tests** | `8.3.4` | `pytest` + `pytest-cov` |

---

## 3. Démarrage rapide

### Prérequis
- Docker Desktop démarré
- Python 3.12+

### Installation initiale (PowerShell)

```powershell
cd "c:\Users\user\Projet Big data\data-engineering"

# 1. Configurer les variables d'environnement locales (sans secrets dans Git)
Copy-Item .env.example .env

# 2. Créer l'environnement virtuel Python local
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Construire et démarrer Kafka + Spark Master + Spark Worker
docker compose up -d --build
docker compose ps
```

Interfaces Web disponibles :
- **Spark Master UI** : http://localhost:8080
- **Spark Worker UI** : http://localhost:8081

---

## 4. Exécution du pipeline

### Option A — Pipeline complet en une seule commande

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe scripts/start_pipeline.py --source simulator --count 25 --invalid-ratio 0.1
```

Pour inclure également le chargement batch historique CSV :
```powershell
.\.venv\Scripts\python.exe scripts/start_pipeline.py --source csv --include-batch
```

### Option B — Exécution étape par étape

```powershell
$env:PYTHONPATH = "."

# 1. Créer les topics Kafka (idempotent)
.\.venv\Scripts\python.exe kafka/create_topics.py

# 2. Générer un jeu CSV simulé (avec doublons et anomalies contrôlés)
.\.venv\Scripts\python.exe scripts/generate_data.py --output data/raw/sample_social_posts.csv --count 100

# 3. Publier vers Kafka (simulator | csv | reddit | youtube)
.\.venv\Scripts\python.exe ingestion/producer.py --source simulator --count 20 --invalid-ratio 0.1

# 4. Lancer Spark Structured Streaming vers Delta Lake Bronze
#    - Mode micro-batch ponctuel (`availableNow`) :
docker exec de-spark-master python3 /app/spark/streaming/kafka_to_bronze.py --trigger-mode availableNow
#    - Mode streaming continu (Ctrl+C pour arrêter) :
docker exec de-spark-master python3 /app/spark/streaming/kafka_to_bronze.py --trigger-mode continuous --interval "10 seconds"

# 5. Lancer l'ingestion batch historique CSV vers Bronze
docker exec de-spark-master python3 /app/spark/batch/historical_ingestion.py --csv-path /app/data/raw/sample_social_posts.csv

# 6. Transformer Bronze vers Silver (Delta MERGE idempotent)
docker exec de-spark-master python3 /app/spark/transformations/bronze_to_silver.py

# 7. Exécuter le rapport de contrôle qualité
docker exec de-spark-master python3 /app/quality/validation.py
```

---

## 5. Sources gratuites configurables (`.env`)

1. **Simulateur & CSV/Kaggle** : disponibles immédiatement sans aucune clé.
2. **Reddit API (gratuit)** : créer une application de type *script* sur https://www.reddit.com/prefs/apps et renseigner `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` et `REDDIT_USER_AGENT` dans `.env`.
3. **YouTube Data API v3 (gratuit, 10 000 unités/jour)** : activer *YouTube Data API v3* dans Google Cloud Console et renseigner `YOUTUBE_API_KEY` dans `.env`.

---

## 6. Contrat de données Silver pour le Membre Machine Learning

La table Delta Lake prête à l'emploi se trouve dans :
`lakehouse/silver/social_posts` (partitionnée par `created_date`).

| Colonne | Type Spark | Description |
|---|---|---|
| `post_id` | `string` | Identifiant unique garanti sans doublon |
| `source` | `string` | Source normalisée (`reddit`, `youtube`, `csv`, `simulator`, …) |
| `author_id` | `string` | Identifiant auteur pseudonymisé (`user_<hash>` ou `anonymous`) |
| `text` | `string` | Texte nettoyé (sans HTML, URLs ni caractères de contrôle) prêt pour le NLP |
| `text_raw` | `string` | Texte d'origine conservé pour audit |
| `text_length` | `int` | Longueur du texte nettoyé |
| `created_at` | `timestamp` | Date de publication normalisée en UTC |
| `collected_at` | `timestamp` | Date de collecte normalisée en UTC |
| `created_date` | `date` | Clé de partition journalière |
| `language` | `string` | Code langue ISO-639-1 en minuscules (ou `unknown`) |
| `likes_count` | `int` | Compteur >= 0 |
| `comments_count` | `int` | Compteur >= 0 |
| `metadata` | `string` | JSON des métadonnées non-PII |
| `ingestion_mode` | `string` | `streaming` ou `batch_csv` |
| `ingested_at` | `timestamp` | Horodatage d'ingestion Bronze |
| `silver_processed_at` | `timestamp` | Horodatage de traitement Silver |

Exemple de lecture par le membre ML :
```python
silver_df = spark.read.format("delta").load("/app/lakehouse/silver/social_posts")
```

---

## 7. Tests unitaires et tests Spark (Pytest)

```powershell
# Tests locaux rapides (collecteurs, schéma, producer)
.\.venv\Scripts\pytest.exe -v tests/test_collector.py tests/test_producer.py

# Suite complète incluant les tests PySpark + Delta Lake dans Docker
docker exec de-spark-master pytest -v /app/tests
```

---

## 8. Documentation des erreurs et dépannage

| Code / Symptôme | Cause probable | Comportement du pipeline & Résolution |
|---|---|---|
| `validation_error` dans `social_posts_dlq` | Champ obligatoire manquant (`post_id`, `source`, `text`, `created_at`), date invalide ou compteur négatif détecté par `SocialPost`. | Message encapsulé avec `error_reason` et envoyé dans `social_posts_dlq` ; le pipeline continue sans interruption. |
| `invalid_json_or_schema` / `missing_text` dans `social_posts_dlq` | Message JSON malformé ou incomplet arrivé directement dans `social_posts`. | Détecté par Spark Structured Streaming (`kafka_to_bronze.py`) et routé vers `social_posts_dlq`. |
| Ligne dans `lakehouse/silver/social_posts_quarantine` | Date non parseable (`invalid_created_at`), compteur négatif (`negative_likes_count`), source inconnue (`invalid_source`) ou texte vide après nettoyage d'URL (`empty_clean_text`). | Isolée en quarantaine avec `_rejection_reason` afin de préserver la qualité de Silver. |
| `HTTP 403` sur Reddit | Accès anonyme bloqué par Reddit sans OAuth2. | Renseigner `REDDIT_CLIENT_ID` et `REDDIT_CLIENT_SECRET` dans `.env` ; le collecteur ne plante pas et logue un `WARNING`. |
| `HTTP 429` sur Reddit | Rate-limit atteint. | Backoff exponentiel automatique (jusqu'à 3 tentatives). |
| `HTTP 403` ou clé absente sur YouTube | `YOUTUBE_API_KEY` absente ou quota journalier dépassé. | Log `WARNING`/`ERROR` clair sans faire échouer le reste du pipeline. |
| `BufferError` sur Kafka Producer | Tampon mémoire `librdkafka` saturé lors d'un pic d'envoi. | `poll()` + backoff + retry automatique (`max_retries=3`). |
| Aucun nouveau message lu par Spark Streaming | Les offsets ont déjà été consommés et enregistrés dans `lakehouse/checkpoints/kafka_to_bronze`. | Comportement normal (idempotence / tolérance aux pannes). Pour tout rejouer depuis zéro en dev, supprimer le dossier checkpoint et réinitialiser Bronze. |
| Erreur de connexion Kafka `localhost:9092` vs `kafka:29092` | Mauvais bootstrap server selon l'environnement. | Utiliser `localhost:9092` depuis Windows (`.venv`) et `kafka:29092` depuis les conteneurs Docker Spark. |
