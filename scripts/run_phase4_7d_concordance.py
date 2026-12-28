"""Measure 7-day-window online-vs-batch M1 concordance on HI-Small chronological test events.

Warms up ``Causal1HopStateStore`` across the full trailing 7-day window (``ts >= test_min_ts - 7d``)
spanning train + val, then scores chronological test events and compares online ``M1FastPathScorer``
probabilities against ``tx_id``-aligned batch ``m1_test_scores.npy`` (Spearman, Pearson, MAE,
p95 abs diff, and Top-1%/Top-5% escalation set Jaccard/overlap).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import pearsonr, spearmanr

from aml_dual_path.serving.contracts import TransactionEvent
from aml_dual_path.serving.fast_path import M1FastPathScorer
from aml_dual_path.serving.state_store import WINDOW_7D
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

logger = logging.getLogger("phase4_7d_concordance")

EVENT_COLS: list[str] = [
    "tx_id",
    "timestamp_epoch",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
    "pattern_bucket",
]


def _score_overlap(
    online: np.ndarray, batch: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Compute escalation-set agreement (overlap & Jaccard) at a frozen validation threshold."""
    on_mask = online >= threshold
    ba_mask = batch >= threshold
    inter = int(np.sum(on_mask & ba_mask))
    union = int(np.sum(on_mask | ba_mask))
    return {
        "online_flagged": int(np.sum(on_mask)),
        "batch_flagged": int(np.sum(ba_mask)),
        "intersection": inter,
        "jaccard": round(inter / union, 4) if union > 0 else 1.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Full 7-day-window online-vs-batch M1 concordance.")
    p.add_argument("--dataset", default="HI-Small")
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/phase4"))
    p.add_argument("--eval-events", type=int, default=10000)
    args = p.parse_args()

    configure_logging()
    t0 = time.perf_counter()
    split_dir = args.processed_dir / args.dataset
    models_dir = split_dir / "models"
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    raw_test = pl.read_parquet(split_dir / "test.parquet", columns=EVENT_COLS)
    batch_scores_all = np.load(split_dir / "m1_test_scores.npy")
    score_by_tx = dict(zip(raw_test["tx_id"].to_list(), batch_scores_all.tolist(), strict=True))

    test_sorted = raw_test.sort("tx_id").head(args.eval_events)
    test_min_ts = int(test_sorted["timestamp_epoch"].min())
    warmup_cutoff_ts = test_min_ts - WINDOW_7D

    # Load full 7-day history strictly prior to test (train + val) in chronological tx_id order.
    hist_df = (
        pl.concat(
            [
                pl.scan_parquet(split_dir / "train.parquet")
                .filter(pl.col("timestamp_epoch") >= warmup_cutoff_ts)
                .select(EVENT_COLS),
                pl.scan_parquet(split_dir / "val.parquet")
                .filter(pl.col("timestamp_epoch") >= warmup_cutoff_ts)
                .select(EVENT_COLS),
            ]
        )
        .sort("tx_id")
        .collect()
    )
    logger.info(
        "Warming Causal1HopStateStore on %s events (full 7-day window >= %d)",
        f"{len(hist_df):,}",
        warmup_cutoff_ts,
    )

    scorer = M1FastPathScorer(
        booster_path=models_dir / "m1_booster.txt",
        meta_path=models_dir / "m1_booster.meta.json",
        num_threads=1,
    )
    t_w0 = time.perf_counter()
    for row in hist_df.iter_rows():
        scorer.warmup_event(TransactionEvent(*row))
    warmup_sec = time.perf_counter() - t_w0
    logger.info(
        "7-day warmup finished in %.1fs (%.0f events/s)", warmup_sec, len(hist_df) / warmup_sec
    )

    online_scores: list[float] = []
    batch_scores: list[float] = []
    for row in test_sorted.iter_rows():
        ev = TransactionEvent(*row)
        s, _, _, _ = scorer.score_event(ev)
        online_scores.append(s)
        batch_scores.append(score_by_tx[ev.tx_id])

    on_arr = np.asarray(online_scores, dtype=np.float64)
    ba_arr = np.asarray(batch_scores, dtype=np.float64)
    abs_diff = np.abs(on_arr - ba_arr)

    m1_val = np.load(split_dir / "m1_val_scores.npy")
    tau_1pct = float(np.quantile(m1_val, 0.99))
    tau_5pct = float(np.quantile(m1_val, 0.95))

    report = {
        "dataset": args.dataset,
        "seed": 42,
        "hardware": collect_hardware_info(device="cpu"),
        "warmup_window_seconds": WINDOW_7D,
        "warmup_events": len(hist_df),
        "warmup_seconds": round(warmup_sec, 2),
        "evaluated_test_events": len(on_arr),
        "spearman_rank_corr": round(float(spearmanr(on_arr, ba_arr).statistic), 6),
        "pearson_corr": round(float(pearsonr(on_arr, ba_arr).statistic), 6),
        "mae": round(float(abs_diff.mean()), 6),
        "p95_abs_diff": round(float(np.percentile(abs_diff, 95)), 6),
        "max_abs_diff": round(float(abs_diff.max()), 6),
        "escalation_overlap_at_val_tau_1pct": _score_overlap(on_arr, ba_arr, tau_1pct),
        "escalation_overlap_at_val_tau_5pct": _score_overlap(on_arr, ba_arr, tau_5pct),
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = args.reports_dir / "concordance_7d_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "7-day concordance | Spearman=%.6f Pearson=%.6f MAE=%.6f p95_diff=%.6f Jaccard@1%%=%.4f",
        report["spearman_rank_corr"],
        report["pearson_corr"],
        report["mae"],
        report["p95_abs_diff"],
        report["escalation_overlap_at_val_tau_1pct"]["jaccard"],
    )


if __name__ == "__main__":
    main()
