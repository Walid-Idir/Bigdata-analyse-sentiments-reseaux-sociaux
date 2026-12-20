# Plateforme Big Data d'Analyse des Sentiments — Module Machine Learning / NLP (Membre 2)

Ce dossier implémente le périmètre **Membre 2 – Data Scientist** :
- Préparation et téléchargement automatique de datasets annotés **3 classes** (`negative`, `neutral`, `positive`) en **français et anglais** (sans téléchargement Kaggle obligatoire).
- Pipeline **NLP multilingue** sous **Spark MLlib** (`RegexTokenizer`, stop-words FR/EN **préservant les négations**, bigrammes, `CountVectorizer` + `IDF`).
- Entraînement, validation croisée et comparaison expérimentale de **3 modèles Spark MLlib** : `Naive Bayes`, `Logistic Regression`, `Random Forest`.
- Inférence batch **et** streaming sur la couche **Silver** du Membre 1 (`data-engineering/lakehouse/silver/social_posts`).
- **Analyse des tendances** (hashtags, mots-clés, bigrammes) et **détection d'anomalies** (pics de commentaires négatifs par Z-score).
- Suivi **MLflow** optionnel + rapports d'évaluation (Accuracy, Precision, Recall, Weighted & Macro F1, matrice de confusion, top mots prédictifs).

---

## 1. Architecture du module

```text
Couche Silver (Membre 1) : data-engineering/lakehouse/silver/social_posts
        │
        ▼
[models/predict.py] Inférence Spark MLlib (modèle sauvegardé + metadata)
        │
        ▼
lakehouse/ml/social_posts_scored (Delta Lake, partitionné par `created_date`, MERGE `post_id`)
        ├──► [nlp/trends.py]        ──► lakehouse/ml/trending_keywords
        └──► [anomaly/detector.py]  ──► lakehouse/ml/sentiment_anomalies
```

---

## 2. Installation rapide

Réutilise exactement les mêmes versions que le Membre 1 (**Python 3.12**, **Spark 3.5.3**, **Delta Lake 3.2.1**).

### Option A — Conteneur Docker dédié ML (`de-spark-ml`, recommandé)

Ce module fournit [Dockerfile.ml](Dockerfile.ml), qui étend l'image `de-spark:3.5.3-delta3.2.1` du Membre 1 en ajoutant `numpy==1.26.4` et `pandas==2.2.3` (requis par `pyspark.ml`) :

```powershell
# 1. Construire l'image du Membre 1 (si ce n'est pas déjà fait)
cd ..\data-engineering
docker build -f Dockerfile.spark -t de-spark:3.5.3-delta3.2.1 .

# 2. Construire l'image ML du Membre 2
cd ..\machine-learning
docker build -f Dockerfile.ml -t de-spark-ml:3.5.3-delta3.2.1 .

# 3. Lancer la suite complète de tests (incluant PySpark MLlib)
docker run --rm -v "${PWD}:/ml" -w /ml -e PYTHONPATH=/ml de-spark-ml:3.5.3-delta3.2.1 pytest -v tests
```

### Option B — Environnement virtuel local

```powershell
cd machine-learning
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 3. Télécharger le dataset d'entraînement (automatique, sans compte)

Le script `data/download_dataset.py` récupère automatiquement des datasets académiques publics 3 classes via l'API HuggingFace Datasets Server :
- **Anglais** : `cardiffnlp/tweet_eval` (`sentiment`)
- **Français** : `clapAI/MultiLingualSentiment` (`language='fr'`, échantillonné de façon équilibrée sur les 3 classes)

```powershell
$env:PYTHONPATH = "."
python -m data.download_dataset --max-en-rows 3000 --max-fr-rows 2000
```

Vous pouvez aussi fusionner un CSV Kaggle si vous en téléchargez un plus tard :
```powershell
python -m data.download_dataset --extra-csv chemin/vers/kaggle.csv --extra-text-col text --extra-label-col sentiment --extra-lang fr
```

Pour tester hors ligne sans connexion Internet :
```powershell
python -m data.download_dataset --sample-only
```

---

## 4. Exécution du pipeline ML

### Pipeline complet en une commande

```powershell
$env:PYTHONPATH = "."
python -m scripts.run_ml_pipeline --fast
```

### Étape par étape

```powershell
$env:PYTHONPATH = "."

# 1. Entraîner et comparer Naive Bayes, Logistic Regression et Random Forest
python -m models.train_and_evaluate

# 2. Inférence batch sur la couche Silver (Delta MERGE idempotent)
python -m models.predict --mode batch --input-format delta --output-format delta

#    (ou inférence Structured Streaming)
python -m models.predict --mode streaming --trigger-mode availableNow

# 3. Extraction des tendances (Top 10 hashtags / mots-clés / bigrammes)
python -m nlp.trends --top-n 10

# 4. Détection des pics inhabituels de commentaires négatifs (Z-score)
python -m anomaly.detector --window day
```

### Rapports générés (`artifacts/`)
- `artifacts/models/best_sentiment_model/` — Meilleur `PipelineModel` Spark MLlib
- `artifacts/models/metadata.json` — Version, hyperparamètres, métriques, top mots prédictifs
- `artifacts/reports/model_comparison.csv` & `.json` — Tableau comparatif des 3 modèles
- `artifacts/reports/confusion_matrix_<model>.json` — Matrice de confusion et métriques par classe
- `artifacts/reports/top_predictive_terms.json` — Mots/bigrammes les plus influents (Logistic Regression)

### Résultats expérimentaux observés : comparaison V1 vs V2 (Docker / Spark MLlib `3.5.3`)

- **V1 (baseline initiale)** : 3 800 lignes déséquilibrées (`2 000 EN` tweets `tweet_eval` + `1 800 FR` avis produits), TF-IDF brut + bigrammes, `vocab_size=15 000`, sans pondération ni normalisation L2.
- **V2 (optimisée & alignée métier)** : **9 000 avis produits/services réels FR/EN** parfaitement équilibrés (`4 500 FR` + `4 500 EN`, `3 000` par classe via `clapAI/MultiLingualSentiment`), **normalisation L2**, **4 signaux expressifs** (`!`, `?`, ratio MAJUSCULES, longueur log), `class_weight`, `vocab_size=25 000`, et ajout du 4ᵉ modèle **`LinearSVC` (`OneVsRest`)**.

| Modèle (Spark MLlib) | V1 Accuracy | **V2 Accuracy** | V1 Macro F1 | **V2 Macro F1** | Gain Macro F1 | Temps V2 (CV=3) | Statut |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** (`regParam=0.1, elasticNet=0.1`) | 0.5472 | **0.6556** | 0.5339 | **0.6557** | **+12.18 pts** | 238.0 s | Sélectionné |
| Naive Bayes (`multinomial`) | 0.5283 | 0.6450 | 0.5290 | 0.6446 | **+11.56 pts** | **38.55 s** | Baseline rapide |
| LinearSVC (`OneVsRest`) | — | 0.6389 | — | 0.6381 | Nouveau | 727.5 s | Comparaison |
| Random Forest | 0.4962 | 0.5723 | 0.3997 | 0.5733 | **+17.36 pts** | 324.9 s | Comparaison |

**Détail par classe du meilleur modèle V2 (`Logistic Regression`, test = `1 321` avis) :**

| Classe | Precision | Recall | F1-score | Support | Rappel V1 → V2 |
|---|---|---|---|---|---|
| `negative` | **0.6851** | **0.6628** | **0.6738** | 430 | `0.3704` → **`0.6628` (+29.2 pts)** |
| `neutral` | 0.5974 | 0.6349 | 0.6156 | 430 | `0.6338` → `0.6349` |
| `positive` | **0.6875** | **0.6681** | **0.6777** | 461 | `0.5769` → **`0.6681` (+9.1 pts)** |

**Impact direct sur la détection d'anomalies (jeu Silver simulé de 165 posts sur 10 jours) :**
- **V1** : `0` anomalie détectée (modèle trop biaisé vers `neutral`).
- **V2** : **pic négatif injecté (`2026-12-18`) bien détecté** (`negative_ratio = 0.60`, `baseline_mean = 0.3185`, `z_score = 2.0669`, `severity = warning`, termes explicatifs : `bug, installing, app, outage, update`).

**Enseignements clés pour le rapport :**
- L'alignement de domaine (avis produits FR/EN au lieu de tweets politiques) + l'équilibrage strict + la normalisation L2 apportent le gain le plus important (**+12.2 pts de Macro F1** et **+29.2 pts de rappel négatif**).
- **Logistic Regression** offre le meilleur équilibre précision/rappel sur les 3 classes, et **Naive Bayes** reste ~6× plus rapide (`38.6 s`) pour seulement `1.1 pt` de moins.
- **Piste bonus (Deep Learning)** : comparer ce modèle Spark MLlib avec un Transformer multilingue pré-entraîné (`cardiffnlp/twitter-xlm-roberta-base-sentiment`, FR/EN/Arabe) sur le même jeu de test.

---

## 5. Contrats de données vers le Membre 3 (Gold / BI / Superset)

### 1. `lakehouse/ml/social_posts_scored`
Conserve toutes les colonnes Silver du Membre 1 et ajoute :

| Colonne | Type | Description |
|---|---|---|
| `hashtags` | `array<string>` | Hashtags extraits en minuscules |
| `sentiment` | `string` | `negative` \| `neutral` \| `positive` |
| `sentiment_index` | `int` | `0` (négatif), `1` (neutre), `2` (positif) |
| `sentiment_polarity` | `double` | `-1.0`, `0.0`, `+1.0` (moyenne facile en SQL/Superset) |
| `confidence` | `double` | Probabilité maximale prédite |
| `prob_negative` / `prob_neutral` / `prob_positive` | `double` | Probabilités par classe |
| `model_name` / `model_version` | `string` | Traçabilité du modèle utilisé |
| `scored_at` | `timestamp` | Horodatage d'inférence |

### 2. `lakehouse/ml/trending_keywords`
`created_date`, `source`, `language`, `term_type` (`hashtag` \| `keyword` \| `bigram`), `term`, `mention_count`, `positive_count`, `neutral_count`, `negative_count`, `avg_sentiment_score`, `rank`, `computed_at`.

### 3. `lakehouse/ml/sentiment_anomalies`
`window_key`, `window_granularity` (`day` \| `hour`), `total_posts`, `negative_count`, `neutral_count`, `positive_count`, `negative_ratio`, `baseline_mean`, `baseline_std`, `z_score`, `is_anomaly`, `severity` (`normal` \| `warning` \| `critical`), `top_negative_terms`, `detected_at`.

---

## 6. Tests Pytest

```powershell
$env:PYTHONPATH = "."
pytest -v tests
```

Les tests unitaires (prétraitement NLP, dataset, métriques, tendances, détection d'anomalies) s'exécutent sans Spark. Le test d'intégration `tests/test_spark_ml.py` s'active automatiquement dès que PySpark est présent (en local `.venv` ou dans Docker).

---

## 7. Extension bonus : Benchmark Transformer multilingue (`XLM-RoBERTa`)

Le script [models/benchmark_transformer.py](models/benchmark_transformer.py) permet de comparer directement les modèles **Spark MLlib (TF-IDF L2)** à un Transformer multilingue pré-entraîné (**`cardiffnlp/twitter-xlm-roberta-base-sentiment`**, natif FR / EN / ES / Arabe) sur le **même jeu de test** (`sentiment_train_v2_fr_en.csv`, `split=test`), en mesurant à la fois la qualité (**Accuracy, Macro F1**) et le coût Big Data (**débit en posts/s, latence ms/post**).

Installation optionnelle (dans un environnement dédié pour garder l'image Docker Spark légère) :
```powershell
pip install -r requirements-bonus.txt
$env:PYTHONPATH = "."
python -m models.benchmark_transformer --csv-path data/training/sentiment_train_v2_fr_en.csv --max-samples 300 --batch-size 16
```

Sorties générées :
- `artifacts/reports/transformer_benchmark.json`
- `artifacts/reports/confusion_matrix_xlm_roberta.json`
- `artifacts/reports/ml_vs_transformer_comparison.csv` (tableau consolidé **Spark MLlib V2 vs XLM-RoBERTa**)

### Résultats réels observés : Spark MLlib V2 vs 3 Transformers pré-entraînés (300 avis stratifiés `test`)

| Modèle | Famille | Accuracy | **Macro F1** | F1 `negative` | F1 `neutral` | F1 `positive` | Débit CPU | Latence |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression V2** *(retenu maison)* | Spark MLlib (TF-IDF L2) | **0.6556** | **0.6557** | 0.6738 | **0.6156** | 0.6777 | Distribué | Faible |
| **`nlptown/bert-base-multilingual-uncased-sentiment`** *(retenu pré-entraîné)* | Transformer (mBERT 1–5★) | 0.6467 | 0.6275 | **0.7184** | 0.4375 | **0.7265** | 5.64 posts/s | 177.2 ms/post |
| Naive Bayes V2 | Spark MLlib (TF-IDF L2) | 0.6450 | 0.6446 | — | — | — | Très rapide | Très faible |
| LinearSVC V2 (`OneVsRest`) | Spark MLlib (TF-IDF L2) | 0.6389 | 0.6381 | — | — | — | Rapide | Faible |
| `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Transformer (XLM-R) | 0.6033 | 0.5511 | 0.6957 | 0.2698 | 0.6878 | 3.27 posts/s | 305.8 ms/post |
| Random Forest V2 | Spark MLlib (TF-IDF L2) | 0.5723 | 0.5733 | — | — | — | Moyen | Faible |
| `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | Transformer (DistilBERT) | 0.5133 | 0.4381 | 0.6055 | 0.0870 | 0.6217 | 11.72 posts/s | 85.3 ms/post |

**Stratégie duale retenue :**
1. **Modèle maison Spark MLlib** (`artifacts/models/best_sentiment_model/` — `Logistic Regression V2`) : **meilleur équilibre global 3 classes (`Accuracy 0.6556`, `Macro F1 0.6557`)** et exécution distribuée pour le streaming Kafka/Spark.
2. **Modèle pré-entraîné complémentaire** ([models/predict_pretrained.py](models/predict_pretrained.py) — `nlptown/bert-base-multilingual-uncased-sentiment`) : **meilleur sur les opinions polarisées (`negative` F1 `0.7184`, `positive` F1 `0.7265`)**, prêt pour l'analyse de haute précision en complément.

Utilisation du modèle pré-entraîné complémentaire :
```powershell
$env:PYTHONPATH = "."
python -m models.predict_pretrained --input-csv mon_fichier.csv --output-csv mon_fichier_scored.csv
```
