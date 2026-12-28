"""Stratified paired bootstrap 95% CIs for HI-Small equal-budget (eq12) M4 dual-path policies.

Reads validation-frozen thresholds and alpha_m3 directly from the committed
``m4_frontier_dt*_eq12.json`` reports and reuses ``blend_log_odds`` +
``compute_paired_stratified_bootstrap`` so semantics match Gate 3 bit-for-bit.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.eval.bootstrap import ModelThresholdSpec, compute_paired_stratified_bootstrap
from aml_dual_path.models.m4_escalation import blend_log_odds
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("m4_bootstrap_ci")

DT_SLUGS: tuple[tuple[str, str], ...] = (
    ("dt0", "m3_dt0_eq12"),
    ("dt1h", "m3_dt1h_eq12"),
    ("dt24h", "m3_dt24h_eq12"),
)


def _topk_1pct_fused(
    m1_val: np.ndarray,
    m1_test: np.ndarray,
    m3_test: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, float]:
    """Apply validation-frozen top-1% M1 threshold tau_1pct and fuse only escalated test rows."""
    tau_1pct = float(np.quantile(m1_val, 0.99))
    mask = m1_test >= tau_1pct
    fused = m1_test.astype(np.float64, copy=True)
    if np.any(mask):
        fused[mask] = blend_log_odds(m1_test[mask], m3_test[mask], alpha)
    return fused, float(mask.mean())


def _spec_from_policy(name: str, scores: np.ndarray, policy_dict: dict) -> ModelThresholdSpec:
    tm = policy_dict["test_metrics"]
    return ModelThresholdSpec(
        name=name,
        scores=scores,
        f1_threshold=float(tm["f1_threshold"]),
        fpr_1pct_threshold=float(tm["fpr_1pct_threshold"]),
        fpr_05pct_threshold=float(tm["fpr_05pct_threshold"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired bootstrap 95% CIs for eq12 M4 frontiers.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument("--eq-dir", type=Path, default=Path("reports/phase3_equal_budget/HI-Small"))
    parser.add_argument("--n-boot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    y_test = (
        pl.read_parquet(args.split_dir / "test.parquet", columns=["is_laundering"])["is_laundering"]
        .to_numpy()
        .astype(np.int8)
    )
    m1_val = np.load(args.split_dir / "m1_val_scores.npy")
    m1_test = np.load(args.split_dir / "m1_test_scores.npy")

    specs: list[ModelThresholdSpec] = []
    alphas: dict[str, float] = {}
    actual_esc_rates: dict[str, float] = {}

    for idx, (dt_label, slug) in enumerate(DT_SLUGS):
        f_rep = json.loads(
            (args.eq_dir / f"m4_frontier_{dt_label}_eq12.json").read_text(encoding="utf-8")
        )
        pol_by_name = {p["policy_name"]: p for p in f_rep["policies"]}
        if idx == 0:
            specs.append(_spec_from_policy("M1_only", m1_test, pol_by_name["M1_only"]))

        alpha = float(f_rep["val_calibrated_alpha_m3"])
        alphas[dt_label] = alpha
        m3_test = np.load(args.split_dir / f"{slug}_test_scores.npy")

        topk_test, esc_rate = _topk_1pct_fused(m1_val, m1_test, m3_test, alpha)
        full_test = blend_log_odds(m1_test, m3_test, alpha)
        actual_esc_rates[f"M4_topk_1pct_{dt_label}"] = round(esc_rate, 6)

        specs.append(
            _spec_from_policy(f"M4_topk_1pct_{dt_label}", topk_test, pol_by_name["M4_topk_1pct"])
        )
        specs.append(
            _spec_from_policy(
                f"M4_full_fusion_{dt_label}", full_test, pol_by_name["M4_full_fusion_100pct"]
            )
        )

    contrasts = [
        ("M4_topk_1pct_dt0", "M1_only"),
        ("M4_topk_1pct_dt1h", "M1_only"),
        ("M4_topk_1pct_dt24h", "M1_only"),
        ("M4_full_fusion_dt1h", "M1_only"),
        ("M4_full_fusion_dt24h", "M1_only"),
        ("M4_topk_1pct_dt1h", "M4_topk_1pct_dt0"),
        ("M4_topk_1pct_dt24h", "M4_topk_1pct_dt0"),
        ("M4_full_fusion_dt1h", "M4_topk_1pct_dt1h"),
    ]
    result = compute_paired_stratified_bootstrap(
        y_test=y_test,
        models=specs,
        contrasts=contrasts,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    result["dataset"] = args.split_dir.name
    result["val_calibrated_alphas"] = alphas
    result["actual_test_escalation_rates"] = actual_esc_rates
    result["hardware"] = collect_hardware_info(device="cpu")
    result["runtime_seconds"] = round(time.perf_counter() - t0, 2)

    out_path = args.eq_dir / "m4_eq12_bootstrap_ci.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("M4 paired bootstrap complete in %.1fs -> %s", result["runtime_seconds"], out_path)
    for cname, cdata in result["paired_contrasts"].items():
        pr = cdata["pr_auc"]
        r1 = cdata["recall_at_1pct_fpr"]
        logger.info(
            "%s | dPR-AUC=%+.4f [%+.4f, %+.4f] (p=%.4f) | dR@1%%=%+.4f [%+.4f, %+.4f]",
            cname,
            pr["diff_mean"],
            pr["ci95_low"],
            pr["ci95_high"],
            pr["p_value_two_sided"],
            r1["diff_mean"],
            r1["ci95_low"],
            r1["ci95_high"],
        )


if __name__ == "__main__":
    main()
