"""Real local MLflow experiment tracking for M1, M2/M3/PNA, and M4 AML Dual-Path runs.

Uses a local SQLite tracking URI (``sqlite:///mlflow.db`` by default, gitignored) — no
remote server required. Logs parameters, scalar metrics, provenance tags, and JSON report
artifacts, and supports read-back verification via ``mlflow.search_runs``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import mlflow

logger = logging.getLogger(__name__)


def _flatten_params(raw: dict[str, Any], prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in raw.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_params(v, prefix=key))
        elif v is not None:
            out[key] = str(v)[:250]
    return out


def _extract_model_metrics(report: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    tm = report.get("test_metrics") or {}
    for k in (
        "pr_auc",
        "minority_f1",
        "recall_at_1pct_fpr",
        "oracle_test_recall_at_1pct_fpr",
        "actual_fpr_at_1pct_thresh",
        "recall_at_05pct_fpr",
        "actual_fpr_at_05pct_thresh",
    ):
        if k in tm and tm[k] is not None:
            metrics[f"test_{k}"] = float(tm[k])
    sy = report.get("systems") or {}
    for k in ("train_seconds", "total_seconds", "peak_rss_mb", "peak_vram_mb"):
        if k in sy and sy[k] is not None:
            metrics[f"sys_{k}"] = float(sy[k])
    lat = sy.get("single_event_latency_ms") or {}
    if "p95" in lat and lat["p95"] is not None:
        metrics["sys_p95_ms"] = float(lat["p95"])
    return metrics


class MlflowTracker:
    """Thin SOLID wrapper around local MLflow tracking with read-back verification."""

    def __init__(
        self,
        tracking_uri: str = "sqlite:///mlflow.db",
        experiment_name: str = "aml-dual-path-pfe",
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        mlflow.set_tracking_uri(tracking_uri)
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            self.experiment_id = mlflow.create_experiment(experiment_name)
        else:
            self.experiment_id = exp.experiment_id
        mlflow.set_experiment(experiment_name)

    def log_json_report(
        self,
        report_path: Path,
        run_name: str,
        dataset: str,
        stage: str,
    ) -> str:
        """Log a committed M1/M2/M3/PNA JSON report to MLflow and return the ``run_id``."""
        report = json.loads(report_path.read_text(encoding="utf-8"))
        params = _flatten_params(report.get("hyperparams") or {})
        params["dataset"] = dataset
        params["model_name"] = str(report.get("model_name", run_name))
        params["model_type"] = str(report.get("model_type", stage))
        if "delta_t_seconds" in report:
            params["delta_t_seconds"] = str(report["delta_t_seconds"])
        if "seed" in report:
            params["seed"] = str(report["seed"])

        metrics = _extract_model_metrics(report)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "stage": stage,
                    "dataset": dataset,
                    "source_report": str(report_path),
                }
            )
            if params:
                mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(report_path), artifact_path="reports")
            return str(run.info.run_id)

    def log_m4_frontier_report(
        self,
        report_path: Path,
        run_name: str,
        dataset: str,
    ) -> str:
        """Log an M4 escalation frontier JSON (headline topk_1pct & full_fusion) to MLflow."""
        report = json.loads(report_path.read_text(encoding="utf-8"))
        pols = {p["policy_name"]: p for p in report.get("policies", [])}
        metrics: dict[str, float] = {}
        for pname, prefix in (
            ("M4_topk_1pct", "topk1pct"),
            ("M4_full_fusion_100pct", "fullfusion"),
        ):
            if pname in pols:
                p = pols[pname]
                tm = p["test_metrics"]
                metrics[f"{prefix}_pr_auc"] = float(tm["pr_auc"])
                metrics[f"{prefix}_f1"] = float(tm["minority_f1"])
                metrics[f"{prefix}_rec_1pct_fpr"] = float(tm["recall_at_1pct_fpr"])
                metrics[f"{prefix}_actual_esc_rate"] = float(p["actual_escalation_rate"])

        params = {
            "dataset": dataset,
            "delta_t_seconds": str(report.get("delta_t_seconds", "")),
            "val_calibrated_alpha_m3": str(report.get("val_calibrated_alpha_m3", "")),
        }
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {"stage": "M4_frontier", "dataset": dataset, "source_report": str(report_path)}
            )
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(report_path), artifact_path="reports")
            return str(run.info.run_id)

    def log_custom_run(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        tags: dict[str, str] | None = None,
    ) -> str:
        """Log a fresh training/evaluation run directly from in-memory params and metrics."""
        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                mlflow.set_tags(tags)
            mlflow.log_params(_flatten_params(params))
            mlflow.log_metrics(metrics)
            return str(run.info.run_id)

    def read_back_summary(self) -> dict[str, Any]:
        """Query MLflow directly to verify persisted experiments, run counts, and metrics."""
        mlflow.set_tracking_uri(self.tracking_uri)
        exps = mlflow.search_experiments()
        df = mlflow.search_runs(experiment_ids=[self.experiment_id])
        runs_out: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            run_metrics = {
                k.removeprefix("metrics."): round(float(v), 6)
                for k, v in row.items()
                if k.startswith("metrics.") and v is not None and v == v
            }
            runs_out.append(
                {
                    "run_id": str(row["run_id"]),
                    "run_name": str(row.get("tags.mlflow.runName", "")),
                    "stage": str(row.get("tags.stage", "")),
                    "dataset": str(row.get("tags.dataset", "")),
                    "metrics": run_metrics,
                }
            )
        return {
            "tracking_uri": self.tracking_uri,
            "experiment_name": self.experiment_name,
            "experiment_id": self.experiment_id,
            "total_experiments": len(exps),
            "total_runs": len(runs_out),
            "runs": runs_out,
        }
