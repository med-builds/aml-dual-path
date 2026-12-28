"""Regression and integrity tests for the HI-Small equal-budget GNN summary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS
from aml_dual_path.eval.equal_budget import (
    EXPECTED_HI_SMALL_TEST_ILLICIT,
    RUN_SLUGS,
    build_equal_budget_summary,
    build_multiseed_equal_budget_summary,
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


def _write_fake_seed_dir(seed_dir: Path, seed: int, pr_offset: float, epochs: int = 12) -> None:
    seed_dir.mkdir(parents=True, exist_ok=True)
    for slug in RUN_SLUGS:
        raw = json.loads((EQ_DIR / f"{slug}_results.json").read_text(encoding="utf-8"))
        raw["seed"] = seed
        raw["hyperparams"]["seed"] = seed
        raw["hyperparams"]["epochs"] = epochs
        raw["test_metrics"]["pr_auc"] = float(raw["test_metrics"]["pr_auc"]) + pr_offset
        (seed_dir / f"{slug}_results.json").write_text(json.dumps(raw), encoding="utf-8")


def test_build_multiseed_equal_budget_summary_aggregates_and_checks_invariants(
    tmp_path: Path,
) -> None:
    d43 = tmp_path / "seed_43"
    d44 = tmp_path / "seed_44"
    _write_fake_seed_dir(d43, seed=43, pr_offset=0.01)
    _write_fake_seed_dir(d44, seed=44, pr_offset=-0.01)

    multi = build_multiseed_equal_budget_summary({42: EQ_DIR, 43: d43, 44: d44})
    assert multi["equal_budget"] == {"epochs": 12, "neg_ratio": 20, "seeds": [42, 43, 44]}
    assert multi["n_seeds"] == 3
    assert len(multi["models"]) == 4
    m2 = next(m for m in multi["models"] if m["slug"] == "m2_dt0_eq12")
    assert len(m2["test_metrics"]["pr_auc"]["per_seed"]) == 3
    assert m2["test_metrics"]["pr_auc"]["std"] == pytest.approx(0.01, abs=1e-4)

    bad_dir = tmp_path / "seed_99"
    _write_fake_seed_dir(bad_dir, seed=99, pr_offset=0.0, epochs=16)
    with pytest.raises(ValueError, match="Multi-seed budget mismatch"):
        build_multiseed_equal_budget_summary({42: EQ_DIR, 99: bad_dir})


def test_committed_multiseed_summary_invariants() -> None:
    multi = build_multiseed_equal_budget_summary(
        {42: EQ_DIR, 43: EQ_DIR / "seed_43", 44: EQ_DIR / "seed_44"}
    )
    assert multi["equal_budget"] == {"epochs": 12, "neg_ratio": 20, "seeds": [42, 43, 44]}
    assert multi["n_seeds"] == 3
    by_slug = {m["slug"]: m for m in multi["models"]}
    # Mean M3 PR-AUC increases monotonically with observation delay across 3 seeds.
    means = [
        by_slug[s]["test_metrics"]["pr_auc"]["mean"]
        for s in ("m3_dt0_eq12", "m3_dt1h_eq12", "m3_dt24h_eq12")
    ]
    assert means[0] < means[1] < means[2]
    assert set(multi["m4_frontiers_eq12"].keys()) == {"dt0", "dt1h", "dt24h"}


def test_reconcile_typology_buckets_rejects_missing_or_bad_total() -> None:
    with pytest.raises(ValueError, match="Missing typology buckets"):
        reconcile_typology_buckets({"FAN-IN": {"total": 10, "detected": 5, "recall": 0.5}})

    bad = {b: {"total": 1, "detected": 1, "recall": 1.0} for b in NINE_LAUNDERING_BUCKETS}
    with pytest.raises(ValueError, match="Typology total"):
        reconcile_typology_buckets(bad, expected_total=100)
