# ==============================================================================
# Lanceur unifié bout en bout (Membre 1 : Data Engineering -> Membre 2 : ML/NLP)
# Usage :
#   .\run_project.ps1
#   .\run_project.ps1 -Count 50 -Source simulator
# ==============================================================================
param(
    [ValidateSet("simulator", "csv", "reddit", "youtube")]
    [string]$Source = "simulator",
    [int]$Count = 40,
    [double]$InvalidRatio = 0.1,
    [switch]$IncludeTrain
)

$ErrorActionPreference = "Stop"

Write-Host "=== [1/6] Démarrage de la stack Docker unifiée (Kafka + Spark + ML) ===" -ForegroundColor Cyan
docker compose up -d

Write-Host "=== [2/6] Création des topics Kafka (idempotent) ===" -ForegroundColor Cyan
docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 de-spark-master python3 /app/kafka/create_topics.py

Write-Host "=== [3/6] Ingestion vers Kafka ($Source, count=$Count) ===" -ForegroundColor Cyan
docker exec -e KAFKA_BOOTSTRAP_SERVERS=kafka:29092 de-spark-master python3 /app/ingestion/producer.py `
    --source $Source --count $Count --invalid-ratio $InvalidRatio

Write-Host "=== [4/6] Spark Structured Streaming (Kafka -> Bronze) ===" -ForegroundColor Cyan
docker exec de-spark-master python3 /app/spark/streaming/kafka_to_bronze.py --trigger-mode availableNow

Write-Host "=== [5/6] Transformation Bronze -> Silver (Delta Lake MERGE) ===" -ForegroundColor Cyan
docker exec de-spark-master python3 /app/spark/transformations/bronze_to_silver.py

Write-Host "=== [6/6] Pipeline ML/NLP (Silver -> Scored -> Trends -> Anomalies) ===" -ForegroundColor Cyan
$skipTrainFlag = if ($IncludeTrain) { "" } else { "--skip-train" }
docker exec ml-sentiment-runner python3 -m scripts.run_ml_pipeline $skipTrainFlag `
    --input-path /data-engineering/lakehouse/silver/social_posts `
    --input-format delta `
    --output-format delta

Write-Host "`nPipeline unifié terminé !" -ForegroundColor Green
Write-Host "  - Silver    : data-engineering/lakehouse/silver/social_posts"
Write-Host "  - Scored ML : machine-learning/lakehouse/ml/social_posts_scored"
Write-Host "  - Tendances : machine-learning/lakehouse/ml/trending_keywords"
Write-Host "  - Anomalies : machine-learning/lakehouse/ml/sentiment_anomalies"

