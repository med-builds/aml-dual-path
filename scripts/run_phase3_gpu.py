"""CLI: Phase 3 M2/M3 GNN suite + M4 frontiers on HI-Medium / LI-Medium (GPU or CPU).

Thin wrapper over :mod:`aml_dual_path.pipeline.phase3_suite`; see ``docs/kaggle_runbook.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from aml_dual_path.pipeline.gnn_experiment import GnnHyperParams, GnnRunSpec
from aml_dual_path.pipeline.phase3_suite import (
    format_summary_table,
    plan_jobs,
    run_suite,
    summary_rows,
)
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

logger = logging.getLogger("run_phase3_gpu")

# Kaggle T4 (15 GB VRAM) defaults; the CPU/local Gate 3 runs used 1024 / 8192.
GPU_BATCH_SIZE = 2048
GPU_EVAL_BATCH_SIZE = 16384


def _maybe_log_mlflow(uri: str | None, experiment: str, run_name: str, report: dict) -> None:
    if not uri:
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow not installed; skipping MLflow logging")
        return
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name):
        for k, v in report.get("hyperparams", {}).items():
            if isinstance(v, (int, float, str, bool)):
                mlflow.log_param(k, v)
        for k, v in report.get("test_metrics", {}).items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(f"test_{k}", float(v))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Medium-scale M2/M3 GNNs and M4 frontiers.")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["HI-Medium", "LI-Medium"],
        choices=["HI-Small", "HI-Medium", "LI-Medium"],
    )
    p.add_argument("--models", nargs="+", default=["M2", "M3"], choices=["M2", "M3"])
    p.add_argument("--delta-ts", type=int, nargs="+", default=[0, 3600, 86400])
    p.add_argument("--include-no-format", action="store_true", help="Also run M3-NoFormat at 1h.")
    p.add_argument("--epochs", type=int, default=GnnHyperParams().epochs)
    p.add_argument("--hidden-dim", type=int, default=GnnHyperParams().hidden_dim)
    p.add_argument("--batch-size", type=int, default=GPU_BATCH_SIZE)
    p.add_argument("--eval-batch-size", type=int, default=GPU_EVAL_BATCH_SIZE)
    p.add_argument("--fanouts", type=int, nargs="+", default=list(GnnHyperParams().fanouts))
    p.add_argument("--neg-ratio", type=int, default=GnnHyperParams().neg_ratio)
    p.add_argument("--seed", type=int, default=GnnHyperParams().seed)
    p.add_argument("--run-tag", default="")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument(
        "--scratch-dir",
        type=Path,
        default=None,
        help="Writable dir for mmap graphs, .npy scores, and .pt checkpoints (defaults to processed-dir).",
    )
    p.add_argument("--reports-dir", type=Path, default=Path("reports/phase3"))
    p.add_argument("--fallback-reports-dir", type=Path, default=Path("reports/phase2"))
    p.add_argument("--mlflow-tracking-uri", default=None)
    p.add_argument("--skip-existing", action="store_true", help="Resume: skip finished configs.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging()
    hp = GnnHyperParams(
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        fanouts=tuple(args.fanouts),
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        device=args.device,
    )
    logger.info("device=%s hardware=%s", args.device, json.dumps(collect_hardware_info()))
    jobs = plan_jobs(args.models, args.delta_ts, args.include_no_format, args.run_tag)

    def _on_result(dataset: str, spec: GnnRunSpec, report: dict) -> None:
        _maybe_log_mlflow(args.mlflow_tracking_uri, f"aml-dual-path-{dataset}", spec.slug, report)

    rows: list[dict] = []
    for dataset in args.datasets:
        reports = run_suite(
            dataset,
            jobs,
            hp,
            args.processed_dir / dataset,
            args.reports_dir / dataset,
            skip_existing=args.skip_existing,
            fallback_reports_dir=args.fallback_reports_dir,
            on_result=_on_result,
            scratch_dir=(args.scratch_dir / dataset) if args.scratch_dir is not None else None,
        )
        rows.extend(summary_rows(dataset, reports))

    (args.reports_dir / "suite_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    print(format_summary_table(rows))


if __name__ == "__main__":
    main()
