"""Synchronisation des expériences & rapports ML (Membre 2) vers MLflow (Membre 3).

Remarque sur le nom du package : le module est nommé `mlflow_ops` afin d'éviter
tout conflit d'import avec la bibliothèque officielle `mlflow` installée dans Python.

Lit les artefacts générés par le Membre 2 :
  - `machine-learning/artifacts/reports/model_comparison.json`
  - `machine-learning/artifacts/reports/transformer_benchmark.json` (si présent)
  - `machine-learning/artifacts/models/metadata.json`

Et journalise dans le serveur MLflow centralisé (`MLFLOW_TRACKING_URI`) :
  - Les hyperparamètres et métriques (`accuracy`, `macro_f1`, `weighted_f1`, etc.)
  - Les tags (`model_family`, `is_best`, `source_module`)
  - Les fichiers JSON/CSV d'évaluation en tant qu'artefacts MLflow
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config.gold_config import GoldConfig, get_config
from config.logging_config import get_logger

logger = get_logger(__name__)


def load_ml_reports(reports_dir: str | Path, models_dir: str | Path | None = None) -> dict[str, Any]:
    """Charge en Python pur les rapports d'évaluation et métadonnées du Membre 2."""
    rep_path = Path(reports_dir)
    mod_path = Path(models_dir) if models_dir else None

    payload: dict[str, Any] = {
        "spark_models": [],
        "transformer_benchmarks": [],
        "active_model_metadata": {},
        "artifact_files": [],
    }

    comparison_file = rep_path / "model_comparison.json"
    if comparison_file.exists():
        data = json.loads(comparison_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            payload["spark_models"] = data
        payload["artifact_files"].append(str(comparison_file))

    transformer_file = rep_path / "transformer_benchmark.json"
    if transformer_file.exists():
        data = json.loads(transformer_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            payload["transformer_benchmarks"] = data
        elif isinstance(data, dict):
            payload["transformer_benchmarks"] = data.get("results", [data])
        payload["artifact_files"].append(str(transformer_file))

    for extra_name in ("model_comparison.csv", "ml_vs_transformer_comparison.csv"):
        extra_file = rep_path / extra_name
        if extra_file.exists():
            payload["artifact_files"].append(str(extra_file))

    if mod_path:
        meta_file = mod_path / "metadata.json"
        if meta_file.exists():
            payload["active_model_metadata"] = json.loads(meta_file.read_text(encoding="utf-8"))
            payload["artifact_files"].append(str(meta_file))

    return payload


def extract_run_payloads(reports: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise les entrées de rapports en payloads prêts à être journalisés dans MLflow."""
    runs: list[dict[str, Any]] = []

    for entry in reports.get("spark_models", []):
        metrics = entry.get("metrics", {})
        per_class = metrics.get("per_class", {})
        run_metrics: dict[str, float] = {
            "accuracy": float(metrics.get("accuracy", 0.0)),
            "macro_f1": float(metrics.get("macro_f1", 0.0)),
            "macro_precision": float(metrics.get("macro_precision", 0.0)),
            "macro_recall": float(metrics.get("macro_recall", 0.0)),
            "weighted_f1": float(metrics.get("weighted_f1", 0.0)),
            "train_time_s": float(entry.get("train_time_s", 0.0)),
        }
        for label in ("negative", "neutral", "positive"):
            if label in per_class and "f1" in per_class[label]:
                run_metrics[f"f1_{label}"] = float(per_class[label]["f1"])

        params = {str(k): str(v) for k, v in (entry.get("best_params") or {}).items()}
        params["model_name"] = str(entry.get("model_name", "unknown"))
        params["split"] = str(entry.get("split", "test"))

        runs.append(
            {
                "run_name": f"spark_mllib_{entry.get('model_name', 'model')}",
                "params": params,
                "metrics": run_metrics,
                "tags": {
                    "model_family": "spark_mllib",
                    "is_best": str(bool(entry.get("is_best", False))).lower(),
                    "synced_by": "membre3-gold-bi",
                },
            }
        )

    for entry in reports.get("transformer_benchmarks", []):
        metrics = entry.get("metrics", entry)
        run_metrics = {}
        for key in ("accuracy", "macro_f1", "weighted_f1", "throughput_posts_per_sec", "latency_ms_per_post"):
            if key in metrics and metrics[key] is not None:
                run_metrics[key] = float(metrics[key])
        model_id = str(entry.get("model_name") or entry.get("model_id") or "transformer")
        runs.append(
            {
                "run_name": f"hf_{model_id.split('/')[-1]}",
                "params": {"model_id": model_id},
                "metrics": run_metrics,
                "tags": {
                    "model_family": "huggingface_transformer",
                    "synced_by": "membre3-gold-bi",
                },
            }
        )

    return runs


def sync_reports_to_mlflow(
    config: GoldConfig,
    allow_offline: bool = True,
    mlflow_module: Any = None,
) -> dict[str, Any]:
    """Envoie les rapports ML du Membre 2 vers le serveur MLflow configuré."""
    reports = load_ml_reports(config.ml_reports_dir, config.ml_models_dir)
    run_payloads = extract_run_payloads(reports)

    if not run_payloads:
        summary = {
            "status": "no_reports_found",
            "reports_dir": config.ml_reports_dir,
            "runs_logged": 0,
        }
        logger.info("Aucun rapport ML trouvé à synchroniser dans MLflow", extra=summary)
        return summary

    mlflow_client = mlflow_module
    if mlflow_client is None:
        try:
            import mlflow as mlflow_pkg

            mlflow_client = mlflow_pkg
        except Exception as exc:
            if allow_offline:
                logger.warning("Package mlflow indisponible, sync ignorée", extra={"error": str(exc)})
                return {"status": "skipped_no_mlflow_pkg", "runs_logged": 0}
            raise

    try:
        mlflow_client.set_tracking_uri(config.mlflow_tracking_uri)
        mlflow_client.set_experiment(config.mlflow_experiment_name)

        logged_run_ids: list[str] = []
        for payload in run_payloads:
            with mlflow_client.start_run(run_name=payload["run_name"]) as run:
                if payload["params"]:
                    mlflow_client.log_params(payload["params"])
                if payload["metrics"]:
                    mlflow_client.log_metrics(payload["metrics"])
                if payload["tags"]:
                    mlflow_client.set_tags(payload["tags"])
                if payload["tags"].get("is_best") == "true":
                    for artifact_path in reports.get("artifact_files", []):
                        if Path(artifact_path).exists():
                            mlflow_client.log_artifact(artifact_path, artifact_path="evaluation_reports")
                run_id = getattr(getattr(run, "info", None), "run_id", "unknown")
                logged_run_ids.append(str(run_id))

        summary = {
            "status": "synced",
            "tracking_uri": config.mlflow_tracking_uri,
            "experiment": config.mlflow_experiment_name,
            "runs_logged": len(logged_run_ids),
            "run_ids": logged_run_ids,
        }
        logger.info("Rapports ML synchronisés dans MLflow", extra=summary)
        return summary
    except Exception as exc:
        if allow_offline:
            logger.warning(
                "Serveur MLflow injoignable, synchronisation différée",
                extra={"tracking_uri": config.mlflow_tracking_uri, "error": str(exc)},
            )
            return {
                "status": "offline_skipped",
                "tracking_uri": config.mlflow_tracking_uri,
                "runs_logged": 0,
                "error": str(exc),
            }
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synchronise les rapports ML du Membre 2 vers MLflow.")
    parser.add_argument(
        "--allow-offline",
        action="store_true",
        help="Ne fait pas échouer le pipeline si le serveur MLflow est arrêté.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config()
    result = sync_reports_to_mlflow(config=cfg, allow_offline=args.allow_offline)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
