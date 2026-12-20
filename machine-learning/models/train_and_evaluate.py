"""Entraînement, validation croisée et comparaison de modèles Spark MLlib.

Compare 4 familles de modèles sur le même pipeline NLP multilingue (TF-IDF L2 + bigrammes + signaux expressifs) :
1. `naive_bayes`         — Baseline rapide et classique pour le texte.
2. `logistic_regression` — Modèle linéaire multinomial avec pondération de classes.
3. `linear_svc`          — SVM linéaire (`OneVsRest`) souvent très performant sur TF-IDF normalisé L2.
4. `random_forest`       — Modèle d'ensemble pour comparaison expérimentale.

Sélectionne le meilleur modèle selon le **Macro F1-score**, sauvegarde le `PipelineModel`
et ses métadonnées, génère les rapports JSON/CSV + matrices de confusion et journalise
optionnellement l'expérience dans **MLflow**.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.logging_config import get_logger
from config.ml_config import (
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    MLConfig,
    SENTIMENT_LABELS,
    get_config,
)
from config.spark_session import create_spark_session
from models.evaluate import evaluate_predictions_df, save_comparison_reports
from nlp.preprocessing import build_feature_stages, prepare_text_dataframe

logger = get_logger(__name__)


def _try_import_mlflow(config: MLConfig):
    """Importe MLflow si installé et activé (dégradation gracieuse sinon)."""
    if not config.mlflow_enabled:
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow.set_experiment(config.mlflow_experiment_name)
        return mlflow
    except Exception as exc:  # pragma: no cover - dépend de l'environnement
        logger.warning("MLflow indisponible, suivi désactivé", extra={"error": str(exc)})
        return None


def _stratified_split(df, train_ratio: float, val_ratio: float, seed: int):
    """Découpe stratifiée par `sentiment` garantissant la représentation des 3 classes."""
    from pyspark.sql import functions as F

    train_fractions = {label: train_ratio for label in SENTIMENT_LABELS}
    train_df = df.sampleBy("sentiment", fractions=train_fractions, seed=seed)

    remaining_df = df.subtract(train_df)
    if val_ratio <= 0:
        return train_df, None, remaining_df

    rel_val = val_ratio / max(1e-6, 1.0 - train_ratio)
    val_fractions = {label: min(1.0, rel_val) for label in SENTIMENT_LABELS}
    val_df = remaining_df.sampleBy("sentiment", fractions=val_fractions, seed=seed + 1)
    test_df = remaining_df.subtract(val_df)

    # Fallback de sécurité si un tout petit dataset laisse un split vide
    if test_df.rdd.isEmpty():
        train_df, test_df = df.randomSplit([0.8, 0.2], seed=seed)
        val_df = None
    if train_df.rdd.isEmpty():
        train_df, test_df = df.randomSplit([0.8, 0.2], seed=seed)
        val_df = None

    return train_df.cache(), (val_df.cache() if val_df is not None else None), test_df.cache()


def _extract_top_terms_from_logreg(pipeline_model, top_n: int = 15) -> dict[str, list[dict[str, float]]]:
    """Extrait les mots/bigrammes les plus prédictifs par classe depuis LogisticRegression."""
    try:
        from pyspark.ml.classification import LogisticRegressionModel
        from pyspark.ml.feature import CountVectorizerModel

        cv_model = next(s for s in pipeline_model.stages if isinstance(s, CountVectorizerModel))
        lr_model = next(s for s in pipeline_model.stages if isinstance(s, LogisticRegressionModel))
        vocab = cv_model.vocabulary
        vocab_len = len(vocab)
        coeff_matrix = lr_model.coefficientMatrix.toArray()

        top_terms: dict[str, list[dict[str, float]]] = {}
        for class_idx, label in INDEX_TO_LABEL.items():
            # Ne classer que les indices correspondant au vocabulaire TF-IDF (hors features expressives finales)
            weights = coeff_matrix[class_idx][:vocab_len]
            ranked = sorted(enumerate(weights), key=lambda x: x[1], reverse=True)[:top_n]
            top_terms[label] = [
                {"term": vocab[idx], "weight": round(float(score), 4)} for idx, score in ranked
            ]
        return top_terms
    except Exception as exc:
        logger.warning("Extraction des top termes impossible", extra={"error": str(exc)})
        return {}


def _build_model_specs(fast_mode: bool, seed: int) -> list[tuple[str, Any, Any]]:
    """Construit les 4 estimateurs Spark MLlib et leurs grilles d'hyperparamètres."""
    from pyspark.ml.classification import (
        LinearSVC,
        LogisticRegression,
        NaiveBayes,
        OneVsRest,
        RandomForestClassifier,
    )
    from pyspark.ml.tuning import ParamGridBuilder

    nb = NaiveBayes(
        featuresCol="features",
        labelCol="label",
        weightCol="class_weight",
        modelType="multinomial",
    )
    nb_grid = (
        ParamGridBuilder().addGrid(nb.smoothing, [1.0] if fast_mode else [0.3, 0.7, 1.0]).build()
    )

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        weightCol="class_weight",
        family="multinomial",
        maxIter=60 if fast_mode else 120,
    )
    lr_grid = (
        ParamGridBuilder()
        .addGrid(lr.regParam, [0.05] if fast_mode else [0.01, 0.05, 0.1, 0.2])
        .addGrid(lr.elasticNetParam, [0.0] if fast_mode else [0.0, 0.1])
        .build()
    )

    svc_base = LinearSVC(
        featuresCol="features",
        labelCol="label",
        weightCol="class_weight",
        maxIter=50 if fast_mode else 100,
    )
    svc = OneVsRest(classifier=svc_base, featuresCol="features", labelCol="label", weightCol="class_weight")
    svc_grid = (
        ParamGridBuilder()
        .addGrid(svc_base.regParam, [0.1] if fast_mode else [0.05, 0.1, 0.5])
        .build()
    )

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        weightCol="class_weight",
        seed=seed,
    )
    rf_grid = (
        ParamGridBuilder()
        .addGrid(rf.numTrees, [40] if fast_mode else [60, 100])
        .addGrid(rf.maxDepth, [6] if fast_mode else [8, 12])
        .build()
    )

    return [
        ("naive_bayes", nb, nb_grid),
        ("logistic_regression", lr, lr_grid),
        ("linear_svc", svc, svc_grid),
        ("random_forest", rf, rf_grid),
    ]


def _add_predicted_label(predictions_df):
    """Mappe `prediction` (0.0, 1.0, 2.0) vers `predicted_sentiment`."""
    from pyspark.sql import functions as F

    return predictions_df.withColumn(
        "predicted_sentiment",
        F.when(F.col("prediction") == 0.0, F.lit("negative"))
        .when(F.col("prediction") == 1.0, F.lit("neutral"))
        .otherwise(F.lit("positive")),
    )


def train_and_compare(
    config: MLConfig,
    training_csv: str | Path | None = None,
    fast_mode: bool = False,
    cv_folds: int | None = None,
    models_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Orchestre l'entraînement, la validation croisée, l'évaluation et la sauvegarde."""
    from pyspark.ml import Pipeline
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    from pyspark.ml.tuning import CrossValidator
    from pyspark.sql import functions as F

    spark = create_spark_session(config=config, enable_delta=False)
    data_path = str(training_csv or config.training_data_path)
    folds = cv_folds or config.cv_folds

    raw_df = (
        spark.read.option("header", "true")
        .option("escape", '"')
        .option("multiLine", "true")
        .csv(data_path)
    )

    prepared_df = (
        raw_df.withColumn("sentiment", F.lower(F.trim(F.col("sentiment"))))
        .filter(F.col("sentiment").isin(list(SENTIMENT_LABELS)))
        .filter(F.col("text").isNotNull() & (F.trim(F.col("text")) != ""))
        .withColumn(
            "label",
            F.when(F.col("sentiment") == "negative", F.lit(float(LABEL_TO_INDEX["negative"])))
            .when(F.col("sentiment") == "neutral", F.lit(float(LABEL_TO_INDEX["neutral"])))
            .otherwise(F.lit(float(LABEL_TO_INDEX["positive"]))),
        )
    )
    prepared_df = prepare_text_dataframe(prepared_df, input_col="text", output_col="nlp_text")

    total_rows = prepared_df.count()
    class_dist = {
        r["sentiment"]: int(r["count"])
        for r in prepared_df.groupBy("sentiment").count().collect()
    }
    logger.info(
        "Jeu d'entraînement chargé",
        extra={"path": data_path, "rows": total_rows, "class_distribution": class_dist},
    )

    train_df, val_df, test_df = _stratified_split(
        prepared_df,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        seed=config.random_seed,
    )
    train_count = train_df.count()
    val_count = val_df.count() if val_df is not None else 0
    test_count = test_df.count()

    # Pondération inversement proportionnelle à la fréquence sur le split TRAIN
    train_class_counts = {
        r["sentiment"]: int(r["count"])
        for r in train_df.groupBy("sentiment").count().collect()
    }
    n_classes = max(1, len(train_class_counts))
    class_weights = {
        label: round(train_count / (n_classes * max(1, cnt)), 4)
        for label, cnt in train_class_counts.items()
    }
    train_df = train_df.withColumn(
        "class_weight",
        F.when(F.col("sentiment") == "negative", F.lit(class_weights.get("negative", 1.0)))
        .when(F.col("sentiment") == "neutral", F.lit(class_weights.get("neutral", 1.0)))
        .otherwise(F.lit(class_weights.get("positive", 1.0))),
    ).cache()

    logger.info(
        "Splits créés et pondération calculée",
        extra={
            "train": train_count,
            "val": val_count,
            "test": test_count,
            "class_weights": class_weights,
        },
    )

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )
    mlflow = _try_import_mlflow(config)

    results: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    top_terms_by_model: dict[str, Any] = {}

    specs = _build_model_specs(fast_mode=fast_mode, seed=config.random_seed)
    if models_filter:
        allowed = {m.strip().lower() for m in models_filter}
        specs = [spec for spec in specs if spec[0] in allowed]

    for model_name, estimator, param_grid in specs:
        logger.info("Entraînement du modèle", extra={"model": model_name, "cv_folds": folds})
        feature_stages = build_feature_stages(
            input_col="nlp_text",
            output_col="features",
            vocab_size=config.vocab_size,
            min_df=config.min_df,
            use_bigrams=config.use_bigrams,
        )
        pipeline = Pipeline(stages=feature_stages + [estimator])

        start_t = time.perf_counter()
        if fast_mode or folds < 2:
            best_pipeline_model = pipeline.fit(train_df)
            best_params = {}
        else:
            cv = CrossValidator(
                estimator=pipeline,
                estimatorParamMaps=param_grid,
                evaluator=evaluator,
                numFolds=folds,
                seed=config.random_seed,
                parallelism=2,
            )
            cv_model = cv.fit(train_df)
            best_pipeline_model = cv_model.bestModel
            last_stage = best_pipeline_model.stages[-1]
            best_params = {
                param.name: str(val)
                for param, val in last_stage.extractParamMap().items()
                if param.name in {"smoothing", "regParam", "elasticNetParam", "numTrees", "maxDepth"}
            }
        elapsed_s = round(time.perf_counter() - start_t, 2)

        eval_preds = _add_predicted_label(best_pipeline_model.transform(test_df))
        test_metrics = evaluate_predictions_df(eval_preds)

        val_metrics = None
        if val_df is not None and val_count > 0:
            val_preds = _add_predicted_label(best_pipeline_model.transform(val_df))
            val_metrics = evaluate_predictions_df(val_preds)

        entry: dict[str, Any] = {
            "model_name": model_name,
            "split": "test",
            "train_time_s": elapsed_s,
            "best_params": best_params,
            "metrics": test_metrics,
            "validation_metrics": val_metrics,
            "is_best": False,
        }
        results.append(entry)
        fitted_models[model_name] = best_pipeline_model

        if model_name == "logistic_regression":
            top_terms_by_model[model_name] = _extract_top_terms_from_logreg(best_pipeline_model)

        logger.info(
            "Résultats évaluation",
            extra={
                "model": model_name,
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "weighted_f1": test_metrics["weighted_f1"],
                "train_time_s": elapsed_s,
            },
        )

        if mlflow is not None:
            with mlflow.start_run(run_name=model_name):
                mlflow.log_params(
                    {
                        "model_name": model_name,
                        "vocab_size": config.vocab_size,
                        "min_df": config.min_df,
                        "use_bigrams": config.use_bigrams,
                        "cv_folds": folds,
                        **best_params,
                    }
                )
                mlflow.log_metrics(
                    {
                        "test_accuracy": test_metrics["accuracy"],
                        "test_weighted_precision": test_metrics["weighted_precision"],
                        "test_weighted_recall": test_metrics["weighted_recall"],
                        "test_weighted_f1": test_metrics["weighted_f1"],
                        "test_macro_f1": test_metrics["macro_f1"],
                        "train_time_s": elapsed_s,
                    }
                )

    # Sélection du meilleur modèle selon Macro F1 (équilibre des 3 classes)
    best_entry = max(results, key=lambda r: (r["metrics"]["macro_f1"], r["metrics"]["accuracy"]))
    best_entry["is_best"] = True
    best_name = best_entry["model_name"]
    best_model = fitted_models[best_name]

    # Sauvegarde du modèle gagnant et des rapports
    models_dir = Path(config.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "best_sentiment_model"
    best_model.write().overwrite().save(str(best_model_path))

    version = datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    metadata = {
        "model_name": best_name,
        "model_version": version,
        "model_path": str(best_model_path),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "training_data_path": data_path,
        "dataset_rows": total_rows,
        "class_distribution": class_dist,
        "labels": list(SENTIMENT_LABELS),
        "feature_config": {
            "vocab_size": config.vocab_size,
            "min_df": config.min_df,
            "use_bigrams": config.use_bigrams,
            "l2_normalize": True,
            "expressive_features": True,
            "class_weighted": True,
        },
        "class_weights": class_weights,
        "metrics": best_entry["metrics"],
        "best_params": best_entry["best_params"],
        "top_predictive_terms": top_terms_by_model.get("logistic_regression", {}),
    }
    metadata_path = models_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    json_report, csv_report = save_comparison_reports(results, config.reports_dir)
    logger.info(
        "Meilleur modèle sauvegardé",
        extra={
            "best_model": best_name,
            "version": version,
            "macro_f1": best_entry["metrics"]["macro_f1"],
            "model_path": str(best_model_path),
            "report_json": str(json_report),
            "report_csv": str(csv_report),
        },
    )

    if top_terms_by_model:
        terms_path = Path(config.reports_dir) / "top_predictive_terms.json"
        terms_path.write_text(
            json.dumps(top_terms_by_model, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entraîne et compare Naive Bayes, Logistic Regression et Random Forest (Spark MLlib)."
    )
    parser.add_argument("--training-csv", type=Path, default=None, help="Chemin du CSV annoté.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Mode rapide sans grille étendue (utile pour smoke tests).",
    )
    parser.add_argument("--cv-folds", type=int, default=None, help="Nombre de folds CV.")
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Sous-ensemble séparé par virgules (ex: naive_bayes,logistic_regression).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    models_filter = args.models.split(",") if args.models else None
    metadata = train_and_compare(
        config=cfg,
        training_csv=args.training_csv,
        fast_mode=args.fast,
        cv_folds=args.cv_folds,
        models_filter=models_filter,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

