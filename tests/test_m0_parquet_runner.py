"""Unit tests for memory-lean Parquet M0 baseline runner (run_m0_from_parquet_dir)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.models.m0_baseline import run_m0_from_parquet_dir


def test_run_m0_from_parquet_dir_with_and_without_format(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 180
    labels = np.zeros(n, dtype=np.int8)
    labels[4::12] = 1
    df = pl.DataFrame(
        {
            "tx_id": np.arange(n, dtype=np.int64),
            "timestamp_epoch": np.arange(n, dtype=np.int64) * 60 + 1_700_000_000,
            "from_bank": [f"00{i % 3}" for i in range(n)],
            "to_bank": [f"00{(i + 1) % 3}" for i in range(n)],
            "from_account": [f"A{i % 15}" for i in range(n)],
            "to_account": [f"A{(i * 2 + 1) % 15}" for i in range(n)],
            "amount_received": rng.uniform(10.0, 5000.0, n),
            "receiving_currency": ["US Dollar"] * n,
            "amount_paid": rng.uniform(10.0, 5000.0, n),
            "payment_currency": ["US Dollar"] * n,
            "payment_format": ["ACH" if y else "Cheque" for y in labels],
            "is_laundering": labels,
            "pattern_bucket": ["CYCLE" if y else "NONE" for y in labels],
        }
    )
    df.slice(0, 108).write_parquet(tmp_path / "train.parquet")
    df.slice(108, 36).write_parquet(tmp_path / "val.parquet")
    df.slice(144, 36).write_parquet(tmp_path / "test.parquet")

    res_fmt = run_m0_from_parquet_dir(
        tmp_path, include_payment_format=True, num_boost_round=10, early_stopping_rounds=5, seed=42
    )
    assert res_fmt["model_name"] == "M0"
    assert len(res_fmt["features"]) == 14
    assert "pr_auc" in res_fmt["test_metrics"]

    res_nf = run_m0_from_parquet_dir(
        tmp_path,
        include_payment_format=False,
        num_boost_round=10,
        early_stopping_rounds=5,
        seed=42,
    )
    assert res_nf["model_name"] == "M0-NoFormat"
    assert len(res_nf["features"]) == 13
