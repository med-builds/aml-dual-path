"""Evaluate structural, Top-K, hybrid, and rule-trigger escalation gating on HI-Medium & LI-Medium.

Uses saved full-split ``m1_val_scores.npy``, ``m1_test_scores.npy``, and ``features_1hop.parquet``
(100% of test edges: 6.38M on HI-Medium, 6.25M on LI-Medium). When Medium ``m3_dt1h`` scores
are present on disk (after Kaggle T4 execution), also evaluates full M4 fused PR-AUC/F1/Recall;
when absent, explicitly labels M3-fused Medium metrics as unmeasured (never fabricates numbers).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS
from aml_dual_path.models.m4_escalation import (
    compute_structural_trigger_scores,
    evaluate_m4_escalation_frontier,
)
from aml_dual_path.pipeline.m4_inputs import load_split_struct_and_labels
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("medium_structural_gating")

BUDGETS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)


def _rule_trigger_mask(sf: dict[str, np.ndarray]) -> np.ndarray:
    """Exact zero-M1 structural motif trigger rule used in M4 (same_bank/fan-out/fan-in/pass-through)."""
    return (
        ((sf["same_bank"] > 0.5) & (sf["pair_tx_cnt_7d"] >= 1.0))
        | (sf["sender_out_uniq_dst_24h"] >= 3.0)
        | (sf["receiver_in_uniq_src_24h"] >= 3.0)
        | ((sf["sender_in_tx_cnt_24h"] >= 1.0) & (sf["sender_in_out_amt_ratio_24h"] >= 0.5))
        | (sf["has_recip_7d"] > 0.5)
    )


def _escalation_stats(
    name: str,
    nominal_budget: float | None,
    mask: np.ndarray,
    y_test: np.ndarray,
    buckets: np.ndarray,
) -> dict[str, Any]:
    n_total = len(y_test)
    n_illicit = int(y_test.sum())
    n_esc = int(mask.sum())
    illicit_esc = int(y_test[mask].sum()) if n_esc > 0 else 0
    base_rate = n_illicit / max(n_total, 1)
    precision = illicit_esc / max(n_esc, 1)
    capture = illicit_esc / max(n_illicit, 1)
    typ_capture: dict[str, float] = {}
    for b in NINE_LAUNDERING_BUCKETS:
        b_mask = (y_test == 1) & (buckets == b)
        b_tot = int(b_mask.sum())
        b_hit = int((b_mask & mask).sum())
        typ_capture[b] = round(b_hit / b_tot, 4) if b_tot > 0 else 0.0
    return {
        "policy": name,
        "nominal_budget": nominal_budget,
        "escalated_count": n_esc,
        "actual_escalation_rate": round(n_esc / max(n_total, 1), 6),
        "illicit_captured": illicit_esc,
        "illicit_capture_recall": round(capture, 4),
        "escalation_precision": round(precision, 6),
        "lift_over_base_rate": round(precision / max(base_rate, 1e-12), 2),
        "typology_capture_recall": typ_capture,
    }


def analyze_dataset(dataset: str, data_root: Path, out_root: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    split_dir = data_root / dataset
    feat_parquet = split_dir / "features_1hop.parquet"
    m1_val_path = split_dir / "m1_val_scores.npy"
    m1_test_path = split_dir / "m1_test_scores.npy"

    y_val, _, struct_val = load_split_struct_and_labels(split_dir / "val.parquet", feat_parquet)
    y_test, buckets, struct_test = load_split_struct_and_labels(
        split_dir / "test.parquet", feat_parquet
    )
    m1_val = np.load(m1_val_path)
    m1_test = np.load(m1_test_path)
    s_val = compute_structural_trigger_scores(struct_val)
    s_test = compute_structural_trigger_scores(struct_test)

    policies: list[dict[str, Any]] = []
    for k in BUDGETS:
        pct = round(k * 100)
        tau_m1 = float(np.quantile(m1_val, 1.0 - k))
        tau_s = float(np.quantile(s_val, 1.0 - k))
        tau_m1_h = float(np.quantile(m1_val, 1.0 - k / 2.0))
        tau_s_h = float(np.quantile(s_val, 1.0 - k / 2.0))

        policies.append(_escalation_stats(f"topk_{pct}pct", k, m1_test >= tau_m1, y_test, buckets))
        policies.append(
            _escalation_stats(f"structural_{pct}pct", k, s_test >= tau_s, y_test, buckets)
        )
        policies.append(
            _escalation_stats(
                f"hybrid_{pct}pct",
                k,
                (m1_test >= tau_m1_h) | (s_test >= tau_s_h),
                y_test,
                buckets,
            )
        )

    policies.append(
        _escalation_stats(
            "structural_rule_trigger", None, _rule_trigger_mask(struct_test), y_test, buckets
        )
    )

    m3_val_path = split_dir / "m3_dt1h_val_scores.npy"
    m3_test_path = split_dir / "m3_dt1h_test_scores.npy"
    if m3_val_path.exists() and m3_test_path.exists():
        m4_frontier = evaluate_m4_escalation_frontier(
            y_val=y_val,
            m1_val=m1_val,
            m3_val=np.load(m3_val_path),
            struct_val=struct_val,
            y_test=y_test,
            m1_test=m1_test,
            m3_test=np.load(m3_test_path),
            struct_test=struct_test,
            test_buckets=buckets,
            delta_t_seconds=3600,
            k_budgets=BUDGETS,
        )
        m3_status = "measured"
    else:
        m4_frontier = None
        m3_status = (
            "unmeasured — Medium m3_dt1h_{val,test}_scores.npy are not present on this CPU VM; "
            "run Kaggle T4 Route A notebook (kaggle/aml_dual_path_medium_gnn.ipynb) to generate "
            "Medium M3 scores and full M4 structural/hybrid PR-AUC/F1 frontiers."
        )

    out = {
        "dataset": dataset,
        "test_edges": len(y_test),
        "test_illicit": int(y_test.sum()),
        "test_base_rate": round(float(y_test.mean()), 6),
        "saved_inputs_verified": {
            "m1_val_scores": str(m1_val_path),
            "m1_test_scores": str(m1_test_path),
            "features_1hop": str(feat_parquet),
            "m3_dt1h_scores_present": m3_val_path.exists() and m3_test_path.exists(),
        },
        "m3_fused_metrics_status": m3_status,
        "escalation_gating_policies": policies,
        "m4_fused_frontier_dt1h": m4_frontier,
        "hardware": collect_hardware_info(device="cpu"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "scope_note": (
            "100% full chronological test split gating evaluation using validation-frozen "
            "thresholds (zero leakage). Reports escalation rates, illicit capture recall, "
            "precision, lift, and 9-bucket typology capture. Full M4 fused PR-AUC/F1 requires "
            "Kaggle T4 M3 Medium scores."
        ),
    }
    out_path = out_root / dataset / "structural_gating_m1_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "[%s] Structural gating saved to %s in %.1fs", dataset, out_path, out["runtime_seconds"]
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Medium structural/hybrid gating analysis.")
    parser.add_argument("--datasets", nargs="+", default=["HI-Medium", "LI-Medium"])
    parser.add_argument("--data-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--out-root", type=Path, default=Path("reports/phase3"))
    args = parser.parse_args()
    for ds in args.datasets:
        analyze_dataset(ds, args.data_root, args.out_root)


if __name__ == "__main__":
    main()
