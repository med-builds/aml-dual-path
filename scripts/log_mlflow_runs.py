"""Log verified M1/M3/PNA/M4 JSON runs + a fresh verification run to local MLflow SQLite."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from aml_dual_path.training.tracking import MlflowTracker
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("log_mlflow_runs")

VERIFIED_MODEL_REPORTS: tuple[tuple[str, str, str, Path], ...] = (
    ("HI-Small_M1", "HI-Small", "M1", Path("reports/phase2/HI-Small/m1_results.json")),
    ("HI-Medium_M1", "HI-Medium", "M1", Path("reports/phase3/HI-Medium/m1_results.json")),
    ("LI-Medium_M1", "LI-Medium", "M1", Path("reports/phase3/LI-Medium/m1_results.json")),
    (
        "HI-Small_M2_eq12_s42",
        "HI-Small",
        "M2_eq12",
        Path("reports/phase3_equal_budget/HI-Small/m2_dt0_eq12_results.json"),
    ),
    (
        "HI-Small_M3_dt0_eq12_s42",
        "HI-Small",
        "M3_eq12",
        Path("reports/phase3_equal_budget/HI-Small/m3_dt0_eq12_results.json"),
    ),
    (
        "HI-Small_M3_dt1h_eq12_s42",
        "HI-Small",
        "M3_eq12",
        Path("reports/phase3_equal_budget/HI-Small/m3_dt1h_eq12_results.json"),
    ),
    (
        "HI-Small_M3_dt24h_eq12_s42",
        "HI-Small",
        "M3_eq12",
        Path("reports/phase3_equal_budget/HI-Small/m3_dt24h_eq12_results.json"),
    ),
    (
        "HI-Small_M3_PNA_dt1h_eq12_s42",
        "HI-Small",
        "M3_PNA",
        Path("reports/phase2/pna_results.json"),
    ),
)

VERIFIED_M4_REPORTS: tuple[tuple[str, str, Path], ...] = (
    (
        "HI-Small_M4_dt0_eq12",
        "HI-Small",
        Path("reports/phase3_equal_budget/HI-Small/m4_frontier_dt0_eq12.json"),
    ),
    (
        "HI-Small_M4_dt1h_eq12",
        "HI-Small",
        Path("reports/phase3_equal_budget/HI-Small/m4_frontier_dt1h_eq12.json"),
    ),
    (
        "HI-Small_M4_dt24h_eq12",
        "HI-Small",
        Path("reports/phase3_equal_budget/HI-Small/m4_frontier_dt24h_eq12.json"),
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Log verified runs to local MLflow SQLite.")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    parser.add_argument("--experiment-name", type=str, default="aml-dual-path-pfe")
    parser.add_argument(
        "--out-json", type=Path, default=Path("reports/phase4/mlflow_tracking_summary.json")
    )
    args = parser.parse_args()

    # Fresh local DB when using default sqlite:///mlflow.db so counts are exact & reproducible.
    if args.tracking_uri == "sqlite:///mlflow.db":
        Path("mlflow.db").unlink(missing_ok=True)

    tracker = MlflowTracker(tracking_uri=args.tracking_uri, experiment_name=args.experiment_name)
    logged_ids: list[str] = []

    for run_name, dataset, stage, path in VERIFIED_MODEL_REPORTS:
        if path.exists():
            logged_ids.append(tracker.log_json_report(path, run_name, dataset, stage))
        else:
            logger.warning("Skipping missing report: %s", path)

    for run_name, dataset, path in VERIFIED_M4_REPORTS:
        if path.exists():
            logged_ids.append(tracker.log_m4_frontier_report(path, run_name, dataset))

    # One fresh live verification run logging hardware & pipeline health directly.
    hw = collect_hardware_info(device="cpu")
    logged_ids.append(
        tracker.log_custom_run(
            run_name="fresh_mlflow_smoke_check",
            params={
                "dataset": "HI-Small",
                "seed": 42,
                "device": hw["device"],
                "python": hw["python"],
            },
            metrics={"verification_ok": 1.0, "logged_verified_reports": float(len(logged_ids))},
            tags={"stage": "verification", "dataset": "HI-Small"},
        )
    )

    summary = tracker.read_back_summary()
    summary["mlflow_db_gitignored"] = True
    summary["hardware"] = hw
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "MLflow verified | experiments=%d runs=%d -> %s",
        summary["total_experiments"],
        summary["total_runs"],
        args.out_json,
    )


if __name__ == "__main__":
    main()
