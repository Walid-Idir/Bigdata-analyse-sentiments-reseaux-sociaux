# ==============================================================================
# Lanceur unifié bout en bout (Membre 1 -> Membre 2 -> Membre 3)
# Usage :
#   .\run_project.ps1
#   .\run_project.ps1 -Count 50 -Source simulator
#   .\run_project.ps1 -IncludeTrain -SkipBiUI
# ==============================================================================
param(
    [ValidateSet("simulator", "csv", "reddit", "youtube")]
    [string]$Source = "simulator",
    [int]$Count = 40,
    [double]$InvalidRatio = 0.1,
    [switch]$IncludeTrain,
    [switch]$SkipBiUI
)

$ErrorActionPreference = "Stop"

Write-Host "=== [1/8] Construction de l'image de base Spark et démarrage de la stack Docker unifiée ===" -ForegroundColor Cyan
docker compose build spark-master
if ($SkipBiUI) {
    docker compose up -d --build kafka spark-master spark-worker ml-runner postgres-bi gold-runner
} else {
    docker compose up -d --build
}

Write-Host "=== [2/8] Création des topics Kafka (idempotent) ===" -ForegroundColor Cyan
docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 de-spark-master python3 /app/kafka/create_topics.py

Write-Host "=== [3/8] Ingestion vers Kafka ($Source, count=$Count) ===" -ForegroundColor Cyan
docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 de-spark-master python3 /app/ingestion/producer.py `
    --source $Source --count $Count --invalid-ratio $InvalidRatio

Write-Host "=== [4/8] Spark Structured Streaming (Kafka -> Bronze) ===" -ForegroundColor Cyan
docker exec de-spark-master python3 /app/spark/streaming/kafka_to_bronze.py --trigger-mode availableNow

Write-Host "=== [5/8] Transformation Bronze -> Silver (Delta Lake MERGE) ===" -ForegroundColor Cyan
docker exec de-spark-master python3 /app/spark/transformations/bronze_to_silver.py

Write-Host "=== [6/8] Pipeline ML/NLP (Silver -> Scored -> Trends -> Anomalies) ===" -ForegroundColor Cyan
$modelExists = Test-Path ".\machine-learning\artifacts\models\best_sentiment_model"
if ($IncludeTrain -or -not $modelExists) {
    Write-Host "  -> Entraînement du modèle Spark MLlib (processus dédié)..." -ForegroundColor Yellow
    docker exec ml-sentiment-runner python3 -m scripts.run_ml_pipeline --fast --sample-only --skip-inference
}
Write-Host "  -> Inférence sur Silver + Tendances + Détection d'anomalies (Delta Lake)..." -ForegroundColor Yellow
docker exec ml-sentiment-runner python3 -m scripts.run_ml_pipeline --skip-train `
    --input-path /data-engineering/lakehouse/silver/social_posts `
    --input-format delta `
    --output-format delta

Write-Host "=== [7/8] Couche Gold + Export PostgreSQL BI + Sync MLflow (Membre 3) ===" -ForegroundColor Cyan
docker exec gold-bi-runner python3 -m scripts.run_gold_pipeline `
    --input-format delta `
    --output-format delta

Write-Host "=== [8/8] Vérification de l'exportateur Prometheus ===" -ForegroundColor Cyan
docker exec gold-bi-runner python3 -m monitoring.metrics_exporter --once | Select-Object -First 15

Write-Host "`nPipeline unifié (Membres 1 + 2 + 3) terminé !" -ForegroundColor Green
Write-Host "  - Silver        : data-engineering/lakehouse/silver/social_posts"
Write-Host "  - Scored ML     : machine-learning/lakehouse/ml/social_posts_scored"
Write-Host "  - Tendances     : machine-learning/lakehouse/ml/trending_keywords"
Write-Host "  - Anomalies     : machine-learning/lakehouse/ml/sentiment_anomalies"
Write-Host "  - Couche Gold   : gold-bi/lakehouse/gold/"
Write-Host "  - Spark UI      : http://localhost:8080 (Worker :8081)"
Write-Host "  - MLflow UI     : http://localhost:5000"
Write-Host "  - Airflow UI    : http://localhost:8085 (admin / admin)"
Write-Host "  - Superset BI   : http://localhost:8088 (admin / admin)"
Write-Host "  - Prometheus    : http://localhost:9090 (Exporter :9108/metrics)"
Write-Host "  - Grafana       : http://localhost:3000 (admin / admin)"
