"""Tests unitaires de la synchronisation des expériences MLflow (Membre 3)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

from config.gold_config import GoldConfig
from mlflow_ops.sync_experiments import (
    extract_run_payloads,
    load_ml_reports,
    sync_reports_to_mlflow,
)


class _FakeMlflow:
    def __init__(self) -> None:
        self.tracking_uri: str | None = None
        self.experiment: str | None = None
        self.runs: list[dict] = []
        self._current: dict | None = None

    def set_tracking_uri(self, uri: str) -> None:
        self.tracking_uri = uri

    def set_experiment(self, name: str) -> None:
        self.experiment = name

    @contextmanager
    def start_run(self, run_name: str):
        run_record = {
            "run_name": run_name,
            "params": {},
            "metrics": {},
            "tags": {},
            "artifacts": [],
        }
        self._current = run_record
        self.runs.append(run_record)
        yield SimpleNamespace(info=SimpleNamespace(run_id=f"run_{len(self.runs)}"))
        self._current = None

    def log_params(self, params: dict) -> None:
        assert self._current is not None
        self._current["params"].update(params)

    def log_metrics(self, metrics: dict) -> None:
        assert self._current is not None
        self._current["metrics"].update(metrics)

    def set_tags(self, tags: dict) -> None:
        assert self._current is not None
        self._current["tags"].update(tags)

    def log_artifact(self, path: str, artifact_path: str | None = None) -> None:
        assert self._current is not None
        self._current["artifacts"].append((path, artifact_path))


def test_sync_reports_to_mocked_mlflow(tmp_path):
    reports_dir = tmp_path / "reports"
    models_dir = tmp_path / "models"
    reports_dir.mkdir()
    models_dir.mkdir()

    (reports_dir / "model_comparison.json").write_text(
        json.dumps(
            [
                {
                    "model_name": "logistic_regression",
                    "split": "test",
                    "train_time_s": 12.4,
                    "is_best": True,
                    "best_params": {"regParam": 0.01},
                    "metrics": {
                        "accuracy": 0.6556,
                        "macro_f1": 0.6557,
                        "macro_precision": 0.656,
                        "macro_recall": 0.655,
                        "weighted_f1": 0.6557,
                        "per_class": {
                            "negative": {"f1": 0.6738},
                            "neutral": {"f1": 0.6156},
                            "positive": {"f1": 0.6777},
                        },
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    (reports_dir / "transformer_benchmark.json").write_text(
        json.dumps(
            [
                {
                    "model_name": "nlptown/bert-base-multilingual-uncased-sentiment",
                    "accuracy": 0.6467,
                    "macro_f1": 0.6275,
                    "throughput_posts_per_sec": 5.64,
                }
            ]
        ),
        encoding="utf-8",
    )
    (models_dir / "metadata.json").write_text(
        json.dumps({"model_name": "logistic_regression", "model_version": "v2"}),
        encoding="utf-8",
    )

    loaded = load_ml_reports(reports_dir, models_dir)
    payloads = extract_run_payloads(loaded)
    assert len(payloads) == 2

    fake = _FakeMlflow()
    cfg = GoldConfig(
        ml_reports_dir=str(reports_dir),
        ml_models_dir=str(models_dir),
        mlflow_tracking_uri="http://mlflow:5000",
        mlflow_experiment_name="sentiment-test",
    )
    res = sync_reports_to_mlflow(cfg, allow_offline=False, mlflow_module=fake)

    assert res["status"] == "synced"
    assert res["runs_logged"] == 2
    assert fake.tracking_uri == "http://mlflow:5000"
    assert fake.runs[0]["tags"]["is_best"] == "true"
    assert len(fake.runs[0]["artifacts"]) >= 2
    assert fake.runs[1]["tags"]["model_family"] == "huggingface_transformer"


def test_sync_handles_empty_reports_gracefully(tmp_path):
    cfg = GoldConfig(ml_reports_dir=str(tmp_path), ml_models_dir=str(tmp_path))
    res = sync_reports_to_mlflow(cfg, allow_offline=True)
    assert res["status"] == "no_reports_found"
    assert res["runs_logged"] == 0
