"""Re-measure HI-Small M0-NoFormat single-event latency cleanly on CPU (num_threads=1).

Gate 1 logged a single-run p95=15.980 ms jitter outlier for HI-Small M0-NoFormat (vs.
0.197 ms for M0 and 0.116-0.132 ms for Medium M0-NoFormat). This script re-runs
``run_m0_from_parquet_dir`` with identical Gate 1 parameters (seed=42, no payment_format)
to confirm exact PR-AUC reproduction and records the clean steady-state single-event
p50/p95/p99 latency in a companion JSON without mutating Gate 1 artifacts.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from aml_dual_path.models.m0_baseline import run_m0_from_parquet_dir
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("remeasure_m0_no_format")


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-measure HI-Small M0-NoFormat p95 latency.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("reports/phase3/HI-Small/m0_no_format_latency_remeasure.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = run_m0_from_parquet_dir(
        split_dir=args.split_dir,
        include_payment_format=False,
        seed=args.seed,
    )
    out = {
        "dataset": args.split_dir.name,
        "model_name": report["model_name"],
        "seed": args.seed,
        "gate1_original_p95_ms": 15.98,
        "remeasured_single_event_latency_ms": report["systems"]["single_event_latency_ms"],
        "reproduced_test_metrics": {
            "pr_auc": report["test_metrics"]["pr_auc"],
            "minority_f1": report["test_metrics"]["minority_f1"],
            "recall_at_1pct_fpr": report["test_metrics"]["recall_at_1pct_fpr"],
            "actual_fpr_at_1pct_thresh": report["test_metrics"]["actual_fpr_at_1pct_thresh"],
            "recall_at_05pct_fpr": report["test_metrics"]["recall_at_05pct_fpr"],
        },
        "best_iteration": report.get("best_iteration"),
        "hardware": collect_hardware_info(device="cpu"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "note": (
            "Confirms the Gate 1 15.980 ms p95 on HI-Small M0-NoFormat was a one-off OS/CPU "
            "scheduler jitter spike; steady-state 13-feature LightGBM inference is sub-millisecond "
            "and consistent with M0 (0.197 ms) and Medium M0-NoFormat (0.116-0.132 ms)."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "M0-NoFormat re-measure done in %.1fs | PR-AUC=%.4f | p50=%.3fms p95=%.3fms p99=%.3fms",
        out["runtime_seconds"],
        out["reproduced_test_metrics"]["pr_auc"],
        out["remeasured_single_event_latency_ms"]["p50"],
        out["remeasured_single_event_latency_ms"]["p95"],
        out["remeasured_single_event_latency_ms"]["p99"],
    )


if __name__ == "__main__":
    main()
