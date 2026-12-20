"""Inférence batch (et streaming) des sentiments sur la couche Silver du Membre 1.

Lit : `data-engineering/lakehouse/silver/social_posts` (Delta Lake)
Écrit : `lakehouse/ml/social_posts_scored` (Delta Lake, partitionné par `created_date`,
        idempotent via Delta `MERGE` sur `post_id`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.ml_config import MLConfig, get_config
from config.spark_session import create_spark_session
from nlp.preprocessing import prepare_text_dataframe

logger = get_logger(__name__)


def _load_model_metadata(models_dir: Path) -> dict[str, Any]:
    metadata_path = models_dir / "metadata.json"
    if not metadata_path.exists():
        return {"model_name": "unknown", "model_version": "unknown"}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _format_scored_output(raw_preds, model_name: str, model_version: str):
    """Formate les prédictions MLlib selon le contrat de sortie vers Membre 3 (Gold/BI).

    Supporte aussi bien les modèles probabilistes (`NaiveBayes`, `LogisticRegression`,
    `RandomForest`) que les modèles à marges (`OneVsRest(LinearSVC)` via softmax).
    """
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F

    if "probability" in raw_preds.columns:
        df = raw_preds.withColumn("prob_array", vector_to_array(F.col("probability")))
    else:
        # Softmax numérique sur `rawPrediction` (marges LinearSVC / OneVsRest)
        df = raw_preds.withColumn("raw_arr", vector_to_array(F.col("rawPrediction")))
        df = df.withColumn(
            "max_raw", F.greatest(F.col("raw_arr")[0], F.col("raw_arr")[1], F.col("raw_arr")[2])
        )
        df = df.withColumn(
            "exp_sum",
            F.exp(F.col("raw_arr")[0] - F.col("max_raw"))
            + F.exp(F.col("raw_arr")[1] - F.col("max_raw"))
            + F.exp(F.col("raw_arr")[2] - F.col("max_raw")),
        )
        df = df.withColumn(
            "prob_array",
            F.array(
                F.exp(F.col("raw_arr")[0] - F.col("max_raw")) / F.col("exp_sum"),
                F.exp(F.col("raw_arr")[1] - F.col("max_raw")) / F.col("exp_sum"),
                F.exp(F.col("raw_arr")[2] - F.col("max_raw")) / F.col("exp_sum"),
            ),
        ).drop("raw_arr", "max_raw", "exp_sum")

    return (
        df.withColumn("prob_negative", F.round(F.col("prob_array")[0], 4))
        .withColumn("prob_neutral", F.round(F.col("prob_array")[1], 4))
        .withColumn("prob_positive", F.round(F.col("prob_array")[2], 4))
        .withColumn("confidence", F.round(F.greatest(F.col("prob_array")[0], F.col("prob_array")[1], F.col("prob_array")[2]), 4))
        .withColumn("sentiment_index", F.col("prediction").cast("int"))
        .withColumn(
            "sentiment",
            F.when(F.col("sentiment_index") == 0, F.lit("negative"))
            .when(F.col("sentiment_index") == 1, F.lit("neutral"))
            .otherwise(F.lit("positive")),
        )
        .withColumn(
            "sentiment_polarity",
            F.when(F.col("sentiment_index") == 0, F.lit(-1.0))
            .when(F.col("sentiment_index") == 1, F.lit(0.0))
            .otherwise(F.lit(1.0)),
        )
        .withColumn("model_name", F.lit(model_name))
        .withColumn("model_version", F.lit(model_version))
        .withColumn("scored_at", F.current_timestamp())
        .drop(
            "nlp_text",
            "feat_excl",
            "feat_quest",
            "feat_upper_ratio",
            "feat_log_len",
            "raw_tokens",
            "clean_tokens",
            "bigrams",
            "all_terms",
            "tf_features",
            "tfidf_raw",
            "tfidf_norm",
            "features",
            "rawPrediction",
            "probability",
            "prob_array",
            "prediction",
        )
    )


def _upsert_delta(spark, df, output_path: str, partition_col: str = "created_date") -> None:
    """Écriture idempotente en Delta Lake via `MERGE` sur `post_id`."""
    from delta.tables import DeltaTable

    target_path = Path(output_path)
    if DeltaTable.isDeltaTable(spark, str(target_path)):
        delta_table = DeltaTable.forPath(spark, str(target_path))
        (
            delta_table.alias("target")
            .merge(df.alias("src"), "target.post_id = src.post_id")
            .whenMatchedUpdateAll()
            .whenNotMatchedInsertAll()
            .execute()
        )
        logger.info("Delta MERGE effectué", extra={"output_path": output_path})
    else:
        target_path.mkdir(parents=True, exist_ok=True)
        writer = df.write.format("delta").mode("overwrite")
        if partition_col in df.columns:
            writer = writer.partitionBy(partition_col)
        writer.save(str(target_path))
        logger.info("Table Delta créée", extra={"output_path": output_path})


def score_silver_posts(
    config: MLConfig,
    input_path: str | None = None,
    output_path: str | None = None,
    input_format: str = "delta",
    output_format: str = "delta",
    model_path: str | None = None,
) -> dict[str, Any]:
    """Exécute l'inférence batch sur la couche Silver et sauvegarde `social_posts_scored`."""
    from pyspark.ml import PipelineModel
    from pyspark.sql import functions as F

    use_delta = input_format == "delta" or output_format == "delta"
    spark = create_spark_session(config=config, enable_delta=use_delta)

    resolved_input = input_path or config.silver_input_path
    resolved_output = output_path or config.scored_output_path
    models_dir = Path(config.models_dir)
    resolved_model_path = model_path or str(models_dir / "best_sentiment_model")
    meta = _load_model_metadata(models_dir)

    logger.info(
        "Chargement du modèle et des publications Silver",
        extra={
            "model_path": resolved_model_path,
            "model_name": meta.get("model_name"),
            "input_path": resolved_input,
            "input_format": input_format,
        },
    )
    model = PipelineModel.load(resolved_model_path)

    if input_format == "delta":
        silver_df = spark.read.format("delta").load(resolved_input)
    elif input_format == "parquet":
        silver_df = spark.read.parquet(resolved_input)
    else:
        silver_df = spark.read.option("header", "true").csv(resolved_input)

    prepared_df = prepare_text_dataframe(silver_df, input_col="text", output_col="nlp_text")
    raw_preds = model.transform(prepared_df)
    scored_df = _format_scored_output(
        raw_preds,
        model_name=str(meta.get("model_name", "unknown")),
        model_version=str(meta.get("model_version", "unknown")),
    )

    if "created_date" not in scored_df.columns and "created_at" in scored_df.columns:
        scored_df = scored_df.withColumn("created_date", F.to_date(F.col("created_at")))

    scored_df.cache()
    total_scored = scored_df.count()
    dist = {
        r["sentiment"]: int(r["count"])
        for r in scored_df.groupBy("sentiment").count().collect()
    }

    if output_format == "delta":
        _upsert_delta(spark, scored_df, resolved_output)
    elif output_format == "parquet":
        writer = scored_df.write.mode("overwrite")
        if "created_date" in scored_df.columns:
            writer = writer.partitionBy("created_date")
        writer.parquet(resolved_output)
    else:
        scored_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(resolved_output)

    summary = {
        "scored_rows": total_scored,
        "sentiment_distribution": dist,
        "model_name": meta.get("model_name"),
        "model_version": meta.get("model_version"),
        "output_path": resolved_output,
        "output_format": output_format,
    }
    logger.info("Inférence terminée", extra=summary)
    return summary


def score_stream(
    config: MLConfig,
    input_path: str | None = None,
    output_path: str | None = None,
    checkpoint_path: str | None = None,
    model_path: str | None = None,
    trigger_mode: str = "availableNow",
) -> None:
    """Inférence Structured Streaming sur Delta Silver -> Delta `social_posts_scored`."""
    from pyspark.ml import PipelineModel

    spark = create_spark_session(config=config, enable_delta=True)
    resolved_input = input_path or config.silver_input_path
    resolved_output = output_path or config.scored_output_path
    resolved_ckpt = checkpoint_path or str(Path(resolved_output).parent / "checkpoints" / "scoring")
    models_dir = Path(config.models_dir)
    resolved_model_path = model_path or str(models_dir / "best_sentiment_model")
    meta = _load_model_metadata(models_dir)

    model = PipelineModel.load(resolved_model_path)
    stream_df = spark.readStream.format("delta").load(resolved_input)
    prepared_df = prepare_text_dataframe(stream_df, input_col="text", output_col="nlp_text")
    scored_df = _format_scored_output(
        model.transform(prepared_df),
        model_name=str(meta.get("model_name", "unknown")),
        model_version=str(meta.get("model_version", "unknown")),
    )

    writer = (
        scored_df.writeStream.format("delta")
        .outputMode("append")
        .option("checkpointLocation", resolved_ckpt)
        .partitionBy("created_date")
    )
    query = (
        writer.trigger(availableNow=True).start(resolved_output)
        if trigger_mode == "availableNow"
        else writer.trigger(processingTime="15 seconds").start(resolved_output)
    )
    query.awaitTermination()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exécute la prédiction des sentiments sur Silver.")
    parser.add_argument("--mode", choices=["batch", "streaming"], default="batch")
    parser.add_argument("--input-path", type=str, default=None)
    parser.add_argument("--output-path", type=str, default=None)
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--trigger-mode", choices=["availableNow", "continuous"], default="availableNow")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    if args.mode == "streaming":
        score_stream(
            config=cfg,
            input_path=args.input_path,
            output_path=args.output_path,
            model_path=args.model_path,
            trigger_mode=args.trigger_mode,
        )
    else:
        summary = score_silver_posts(
            config=cfg,
            input_path=args.input_path,
            output_path=args.output_path,
            input_format=args.input_format,
            output_format=args.output_format,
            model_path=args.model_path,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

