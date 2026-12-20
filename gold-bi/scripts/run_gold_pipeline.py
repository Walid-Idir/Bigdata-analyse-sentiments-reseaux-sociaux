"""Point d'entrée unifié du module Membre 3 (Gold / BI / MLOps / Monitoring).

Enchaîne :
  1. Construction des 6 tables Gold Delta Lake (+ snapshot JSON Prometheus).
  2. Export des tables Gold & faits scorés vers PostgreSQL (`analytics`) pour Superset & Grafana.
  3. Synchronisation des rapports d'évaluation du Membre 2 vers MLflow centralisé.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from config.gold_config import get_config
from config.logging_config import get_logger
from gold.aggregations import build_gold_tables_spark
from gold.export_to_warehouse import export_gold_lakehouse_to_warehouse
from mlflow_ops.sync_experiments import sync_reports_to_mlflow

logger = get_logger(__name__)


def run_gold_pipeline(
    input_format: str = "delta",
    output_format: str = "delta",
    skip_warehouse: bool = False,
    skip_mlflow_sync: bool = False,
    include_facts: bool = True,
    allow_offline_mlflow: bool = True,
) -> dict[str, Any]:
    """Exécute bout-en-bout le pipeline Membre 3 et retourne le résumé structuré."""
    cfg = get_config()
    summary: dict[str, Any] = {}

    logger.info("Étape 1/3 — Construction de la couche Gold (Delta Lake)")
    summary["gold"] = build_gold_tables_spark(
        config=cfg,
        input_format=input_format,
        output_format=output_format,
    )

    if not skip_warehouse:
        logger.info("Étape 2/3 — Export vers le Data Mart PostgreSQL (Superset & Grafana)")
        summary["warehouse"] = export_gold_lakehouse_to_warehouse(
            config=cfg,
            input_format=output_format,
            include_facts=include_facts,
        )
    else:
        summary["warehouse"] = {"status": "skipped"}

    if not skip_mlflow_sync:
        logger.info("Étape 3/3 — Synchronisation des expériences MLflow")
        summary["mlflow"] = sync_reports_to_mlflow(
            config=cfg,
            allow_offline=allow_offline_mlflow,
        )
    else:
        summary["mlflow"] = {"status": "skipped"}

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exécute le pipeline complet Membre 3 (Gold -> PostgreSQL BI -> MLflow)."
    )
    parser.add_argument("--input-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--output-format", choices=["delta", "parquet", "csv"], default="delta")
    parser.add_argument("--skip-warehouse", action="store_true", help="Ignore l'export PostgreSQL.")
    parser.add_argument("--skip-mlflow-sync", action="store_true", help="Ignore la synchro MLflow.")
    parser.add_argument("--no-facts", action="store_true", help="N'exporte pas fact_social_posts_scored.")
    parser.add_argument(
        "--strict-mlflow",
        action="store_true",
        help="Échoue si le serveur MLflow est injoignable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_gold_pipeline(
        input_format=args.input_format,
        output_format=args.output_format,
        skip_warehouse=args.skip_warehouse,
        skip_mlflow_sync=args.skip_mlflow_sync,
        include_facts=not args.no_facts,
        allow_offline_mlflow=not args.strict_mlflow,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
