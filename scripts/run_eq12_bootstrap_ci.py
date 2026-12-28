"""Compute stratified paired bootstrap 95% CIs for HI-Small equal-budget M2/M3 contrasts."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.eval.bootstrap import ModelThresholdSpec, compute_paired_stratified_bootstrap
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

logger = logging.getLogger("eq12_bootstrap_ci")

EQ_SLUGS: tuple[str, ...] = ("m2_dt0_eq12", "m3_dt0_eq12", "m3_dt1h_eq12", "m3_dt24h_eq12")
CONTRASTS: list[tuple[str, str]] = [
    ("m3_dt0_eq12", "m2_dt0_eq12"),
    ("m3_dt1h_eq12", "m3_dt0_eq12"),
    ("m3_dt24h_eq12", "m3_dt0_eq12"),
    ("m3_dt24h_eq12", "m3_dt1h_eq12"),
    ("m3_dt24h_eq12", "m2_dt0_eq12"),
]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Stratified paired bootstrap 95% CIs for HI-Small eq12."
    )
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed/HI-Small"))
    p.add_argument("--eq-dir", type=Path, default=Path("reports/phase3_equal_budget/HI-Small"))
    args = p.parse_args()

    configure_logging()
    t0 = time.perf_counter()
    y_test = (
        pl.read_parquet(args.processed_dir / "test.parquet", columns=["is_laundering"])[
            "is_laundering"
        ]
        .to_numpy()
        .astype(np.int8)
    )
    specs: list[ModelThresholdSpec] = []
    for slug in EQ_SLUGS:
        rep = json.loads((args.eq_dir / f"{slug}_results.json").read_text(encoding="utf-8"))
        tm = rep["test_metrics"]
        scores = np.load(args.processed_dir / f"{slug}_test_scores.npy")
        specs.append(
            ModelThresholdSpec(
                name=slug,
                scores=scores,
                f1_threshold=float(tm["f1_threshold"]),
                fpr_1pct_threshold=float(tm["fpr_1pct_threshold"]),
                fpr_05pct_threshold=float(tm["fpr_05pct_threshold"]),
            )
        )

    result = compute_paired_stratified_bootstrap(
        y_test=y_test,
        models=specs,
        contrasts=CONTRASTS,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    result["dataset"] = "HI-Small"
    result["hardware"] = collect_hardware_info(device="cpu")
    result["runtime_seconds"] = round(time.perf_counter() - t0, 2)

    out_path = args.eq_dir / "equal_budget_bootstrap_ci.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved bootstrap CIs to %s in %.1fs", out_path, result["runtime_seconds"])
    for label, metrics in result["paired_contrasts"].items():
        pa = metrics["pr_auc"]
        r1 = metrics["recall_at_1pct_fpr"]
        logger.info(
            "contrast=%s PR-AUC_diff=%+.4f [%+.4f, %+.4f] (p=%.4f) | R@1%%_diff=%+.4f [%+.4f, %+.4f]",
            label,
            pa["diff_mean"],
            pa["ci95_low"],
            pa["ci95_high"],
            pa["p_value_two_sided"],
            r1["diff_mean"],
            r1["ci95_low"],
            r1["ci95_high"],
        )


if __name__ == "__main__":
    main()
