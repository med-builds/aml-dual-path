"""Unit tests for stratified paired bootstrap 95% confidence intervals."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from aml_dual_path.eval.bootstrap import (
    ModelThresholdSpec,
    _weighted_pr_auc_from_sorted,
    compute_paired_stratified_bootstrap,
)


def test_weighted_pr_auc_matches_sklearn_with_unit_weights() -> None:
    rng = np.random.default_rng(7)
    y = np.zeros(500, dtype=np.int8)
    y[:25] = 1
    scores = rng.uniform(0.0, 1.0, size=500) + y * 0.4
    order = np.argsort(-scores, kind="mergesort")
    ours = _weighted_pr_auc_from_sorted(y[order], np.ones(500, dtype=np.float64))
    sk = float(average_precision_score(y, scores))
    assert ours == pytest.approx(sk, abs=1e-6)


def test_paired_bootstrap_detects_clear_superior_model() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    y = np.zeros(n, dtype=np.int8)
    y[:40] = 1
    weak_scores = rng.uniform(0.0, 1.0, size=n)
    strong_scores = np.clip(rng.uniform(0.0, 0.3, size=n) + y * 0.65, 0.0, 1.0)

    res = compute_paired_stratified_bootstrap(
        y_test=y,
        models=[
            ModelThresholdSpec("weak", weak_scores, 0.5, 0.9, 0.95),
            ModelThresholdSpec("strong", strong_scores, 0.5, 0.5, 0.6),
        ],
        contrasts=[("strong", "weak")],
        n_boot=100,
        seed=42,
    )
    assert res["n_boot"] == 100
    assert res["n_test"] == n
    assert res["n_illicit"] == 40
    pa = res["paired_contrasts"]["strong_minus_weak"]["pr_auc"]
    assert pa["diff_mean"] > 0.5
    assert pa["ci95_excludes_zero"] is True
    assert pa["p_value_two_sided"] < 0.05
