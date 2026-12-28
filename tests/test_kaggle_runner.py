"""Tests for the Kaggle T4 entrypoint and read-only input / scratch separation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from aml_dual_path.pipeline.gnn_experiment import GnnHyperParams, GnnRunSpec
from aml_dual_path.pipeline.phase3_suite import (
    format_summary_table,
    plan_jobs,
    run_suite,
    summary_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_kaggle_module():
    spec = importlib.util.spec_from_file_location(
        "kaggle_run_medium_gnn", REPO_ROOT / "kaggle" / "run_medium_gnn.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kaggle_detect_data_root_and_notebook_valid() -> None:
    mod = _load_kaggle_module()
    explicit = Path("/tmp/custom_root")
    assert mod.detect_data_root(explicit, ["HI-Medium"]) == explicit
    assert mod.detect_data_root(None, ["HI-Medium"]) == Path("data/processed")
    mod.verify_native_toolchain()

    nb = json.loads((REPO_ROOT / "kaggle" / "aml_dual_path_medium_gnn.ipynb").read_text())
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5


def _write_tiny_splits(split_dir: Path) -> None:
    """Create a tiny valid chronological 60/20/20 Parquet dataset for end-to-end suite smoke test."""
    split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n = 180
    ts = np.arange(n, dtype=np.int64) * 60 + 1_700_000_000
    from_acc = [f"A{i % 20}" for i in range(n)]
    to_acc = [f"A{(i * 3 + 1) % 20}" for i in range(n)]
    labels = np.zeros(n, dtype=np.int8)
    labels[5::15] = 1
    df = pl.DataFrame(
        {
            "tx_id": np.arange(n, dtype=np.int64),
            "timestamp_epoch": ts,
            "from_bank": [i % 3 for i in range(n)],
            "to_bank": [(i + 1) % 3 for i in range(n)],
            "from_account": from_acc,
            "to_account": to_acc,
            "amount_received": rng.uniform(10.0, 5000.0, n),
            "receiving_currency": ["US Dollar"] * n,
            "amount_paid": rng.uniform(10.0, 5000.0, n),
            "payment_currency": ["US Dollar"] * n,
            "payment_format": ["ACH" if y else "Cheque" for y in labels],
            "is_laundering": labels,
            "pattern_bucket": ["CYCLE" if y else "NONE" for y in labels],
        }
    )
    df.slice(0, 108).write_parquet(split_dir / "train.parquet")
    df.slice(108, 36).write_parquet(split_dir / "val.parquet")
    df.slice(144, 36).write_parquet(split_dir / "test.parquet")


def test_run_suite_with_separate_scratch_and_skip_existing(tmp_path: Path) -> None:
    split_dir = tmp_path / "readonly_input" / "Tiny"
    scratch_dir = tmp_path / "scratch" / "Tiny"
    out_dir = tmp_path / "reports" / "Tiny"
    _write_tiny_splits(split_dir)

    jobs = [GnnRunSpec("M2", 0, True)]
    hp = GnnHyperParams(
        epochs=1, hidden_dim=16, batch_size=32, eval_batch_size=64, fanouts=(4, 2), neg_ratio=2
    )
    reports = run_suite(
        dataset="Tiny",
        jobs=jobs,
        hp=hp,
        split_dir=split_dir,
        out_dir=out_dir,
        skip_existing=True,
        scratch_dir=scratch_dir,
    )
    assert len(reports) == 1
    assert (out_dir / "m2_dt0_results.json").exists()
    # Read-only input dir must NOT have mmap or checkpoints written into it.
    assert not (split_dir / "multigraph_mmap").exists()
    assert (scratch_dir / "multigraph_mmap").exists()
    assert (scratch_dir / "models" / "m2_dt0.pt").exists()

    # Second run skips existing and reloads from JSON.
    reloaded = run_suite(
        dataset="Tiny",
        jobs=jobs,
        hp=hp,
        split_dir=split_dir,
        out_dir=out_dir,
        skip_existing=True,
        scratch_dir=scratch_dir,
    )
    assert reloaded[0]["test_metrics"]["pr_auc"] == pytest.approx(
        reports[0]["test_metrics"]["pr_auc"]
    )
    rows = summary_rows("Tiny", reloaded)
    table = format_summary_table(rows)
    assert "Tiny" in table and "M2-VanillaGIN" in table

    # Verify the full 10-config Medium plan.
    med_jobs = plan_jobs(["M2", "M3"], [0, 3600, 86400], include_no_format=True)
    assert len(med_jobs) * 2 == 10


def test_run_m4_frontier_with_fallback_and_struct_loader(tmp_path: Path) -> None:
    from aml_dual_path.pipeline.gnn_experiment import run_m4_frontier
    from aml_dual_path.pipeline.m4_inputs import STRUCT_FEATURE_COLS

    split_dir = tmp_path / "readonly" / "Tiny"
    scratch_dir = tmp_path / "scratch" / "Tiny"
    out_dir = tmp_path / "reports" / "Tiny"
    scratch_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)
    _write_tiny_splits(split_dir)

    # Create a matching minimal features_1hop.parquet for all 180 tx_ids.
    feat_cols: dict[str, object] = {"tx_id": np.arange(180, dtype=np.int64)}
    for col in STRUCT_FEATURE_COLS:
        feat_cols[col] = np.zeros(180, dtype=np.float32)
    pl.DataFrame(feat_cols).write_parquet(split_dir / "features_1hop.parquet")

    # Missing M1 scores returns None gracefully.
    spec = GnnRunSpec("M3", 3600, True)
    m3_rep = {"systems": {"single_event_latency_ms": {"p95": 4.2}}}
    assert run_m4_frontier(spec, m3_rep, split_dir, out_dir, scratch_dir=scratch_dir) is None

    # With M1 & M3 scores present (and NO m1_results.json -> exercises Kaggle fallback), writes frontier JSON.
    rng = np.random.default_rng(9)
    np.save(split_dir / "m1_val_scores.npy", rng.uniform(0.0, 1.0, 36))
    np.save(split_dir / "m1_test_scores.npy", rng.uniform(0.0, 1.0, 36))
    np.save(scratch_dir / f"{spec.slug}_val_scores.npy", rng.uniform(0.0, 1.0, 36))
    np.save(scratch_dir / f"{spec.slug}_test_scores.npy", rng.uniform(0.0, 1.0, 36))

    frontier = run_m4_frontier(spec, m3_rep, split_dir, out_dir, scratch_dir=scratch_dir)
    assert frontier is not None
    assert (out_dir / "m4_frontier_dt1h.json").exists()
    assert len(frontier["policies"]) > 0
