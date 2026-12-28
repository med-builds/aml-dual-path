"""Regression and integrity tests for the HI-Small equal-budget GNN summary."""

from __future__ import annotations

from pathlib import Path

import pytest

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS
from aml_dual_path.eval.equal_budget import (
    EXPECTED_HI_SMALL_TEST_ILLICIT,
    build_equal_budget_summary,
    reconcile_typology_buckets,
    render_equal_budget_markdown,
)

EQ_DIR = Path(__file__).resolve().parents[1] / "reports" / "phase3_equal_budget" / "HI-Small"


def test_equal_budget_summary_invariants_and_monotonic_delay() -> None:
    summary = build_equal_budget_summary(EQ_DIR)
    assert summary["equal_budget"] == {"epochs": 12, "neg_ratio": 20, "seed": 42}
    assert len(summary["models"]) == 4

    by_slug = {m["slug"]: m for m in summary["models"]}
    # Monotonic M3 PR-AUC and Minority F1 across observation delay at equal budget.
    pr_aucs = [
        by_slug[s]["test_metrics"]["pr_auc"]
        for s in ("m3_dt0_eq12", "m3_dt1h_eq12", "m3_dt24h_eq12")
    ]
    assert pr_aucs[0] < pr_aucs[1] < pr_aucs[2]

    for m in summary["models"]:
        typ = m["test_typology_recall_at_1pct_fpr"]
        assert set(typ.keys()) == set(NINE_LAUNDERING_BUCKETS)
        assert sum(b["total"] for b in typ.values()) == EXPECTED_HI_SMALL_TEST_ILLICIT
        assert "actual_fpr_at_1pct_thresh" in m["test_metrics"]
        assert "actual_fpr_at_05pct_thresh" in m["test_metrics"]

    md = render_equal_budget_markdown(summary)
    assert "M2-VanillaGIN" in md and "M3-MultiGNN-dt24h" in md


def test_reconcile_typology_buckets_rejects_missing_or_bad_total() -> None:
    with pytest.raises(ValueError, match="Missing typology buckets"):
        reconcile_typology_buckets({"FAN-IN": {"total": 10, "detected": 5, "recall": 0.5}})

    bad = {b: {"total": 1, "detected": 1, "recall": 1.0} for b in NINE_LAUNDERING_BUCKETS}
    with pytest.raises(ValueError, match="Typology total"):
        reconcile_typology_buckets(bad, expected_total=100)
