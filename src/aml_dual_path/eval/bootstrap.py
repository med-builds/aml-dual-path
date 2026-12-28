"""Stratified paired bootstrap 95% confidence intervals for imbalanced AML model contrasts.

Hot-path complexity (for M models, N test transactions, B bootstrap replicates):
- Pre-sort: O(M · N log N) once (sort scores descending per model).
- Per replicate: O(M · N) vectorized ``np.bincount`` + ``np.cumsum`` (zero Python row loops,
  ~50-100x faster than repeatedly sorting N=1M rows in scikit-learn).
- Space: O(M · N) for pre-sorted index arrays + O(B · M) for replicate metrics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelThresholdSpec:
    """One model's test scores and validation-frozen operating thresholds."""

    name: str
    scores: np.ndarray
    f1_threshold: float
    fpr_1pct_threshold: float
    fpr_05pct_threshold: float


def _weighted_pr_auc_from_sorted(y_sorted: np.ndarray, w_sorted: np.ndarray) -> float:
    """Exact step-wise Average Precision (PR-AUC) from descending-score-sorted labels & weights.

    Time: O(N) vectorized; space: O(N). Matches ``sklearn.metrics.average_precision_score``
    for tie-free scores.
    """
    pos_w = np.where(y_sorted == 1, w_sorted, 0.0)
    total_pos = float(pos_w.sum())
    if total_pos <= 0.0:
        return 0.0
    cum_tp = np.cumsum(pos_w, dtype=np.float64)
    cum_pred = np.cumsum(w_sorted, dtype=np.float64)
    prec = np.divide(cum_tp, cum_pred, out=np.zeros_like(cum_tp), where=cum_pred > 0.0)
    # Average precision = sum over positive positions of precision_i * (w_pos_i / total_pos)
    return float(np.sum(prec * pos_w) / total_pos)


def _weighted_f1(y: np.ndarray, pred_mask: np.ndarray, w: np.ndarray) -> float:
    """Weighted minority F1 at a fixed validation-calibrated threshold in O(N)."""
    tp = float(w[(y == 1) & pred_mask].sum())
    fp = float(w[(y == 0) & pred_mask].sum())
    fn = float(w[(y == 1) & (~pred_mask)].sum())
    denom = 2.0 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0.0 else 0.0


def _weighted_recall(y: np.ndarray, pred_mask: np.ndarray, w: np.ndarray) -> float:
    """Weighted recall at a fixed validation-calibrated threshold in O(N)."""
    tp = float(w[(y == 1) & pred_mask].sum())
    pos = float(w[y == 1].sum())
    return (tp / pos) if pos > 0.0 else 0.0


def _ci_summary(samples: np.ndarray) -> dict[str, float]:
    """Return mean, std, and 95% percentile CI (2.5% / 97.5%)."""
    return {
        "mean": round(float(samples.mean()), 4),
        "std": round(float(samples.std(ddof=1)), 4),
        "ci95_low": round(float(np.percentile(samples, 2.5)), 4),
        "ci95_high": round(float(np.percentile(samples, 97.5)), 4),
    }


def _contrast_summary(diff: np.ndarray) -> dict[str, float | bool]:
    """Return paired difference mean, 95% CI, two-sided p-value, and CI-excludes-zero flag."""
    lo = float(np.percentile(diff, 2.5))
    hi = float(np.percentile(diff, 97.5))
    p_two = float(2.0 * min(np.mean(diff <= 0.0), np.mean(diff >= 0.0)))
    return {
        "diff_mean": round(float(diff.mean()), 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "p_value_two_sided": round(min(p_two, 1.0), 4),
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def compute_paired_stratified_bootstrap(
    y_test: np.ndarray,
    models: list[ModelThresholdSpec],
    contrasts: list[tuple[str, str]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Compute stratified paired bootstrap 95% CIs across models and named pairwise contrasts.

    Every replicate draws identical stratified weights ``w`` (preserving ``n_pos`` and ``n_neg``)
    shared across all models so paired contrasts cancel sampling variance cleanly.
    """
    y = np.asarray(y_test, dtype=np.int8)
    n = len(y)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)

    # Pre-sort each model once (O(M * N log N)) and precompute binary threshold masks.
    prepared: dict[str, dict] = {}
    for m in models:
        scores = np.asarray(m.scores, dtype=np.float64)
        order = np.argsort(-scores, kind="mergesort")
        prepared[m.name] = {
            "order": order,
            "y_sorted": y[order],
            "f1_mask": scores >= m.f1_threshold,
            "r1_mask": scores >= m.fpr_1pct_threshold,
            "r05_mask": scores >= m.fpr_05pct_threshold,
        }

    metrics = ("pr_auc", "minority_f1", "recall_at_1pct_fpr", "recall_at_05pct_fpr")
    draws: dict[str, dict[str, np.ndarray]] = {
        m.name: {k: np.empty(n_boot, dtype=np.float64) for k in metrics} for m in models
    }

    for b in range(n_boot):
        w = np.zeros(n, dtype=np.float64)
        p_draw = pos_idx[rng.integers(0, len(pos_idx), size=len(pos_idx))]
        n_draw = neg_idx[rng.integers(0, len(neg_idx), size=len(neg_idx))]
        w += np.bincount(p_draw, minlength=n)
        w += np.bincount(n_draw, minlength=n)
        for m in models:
            p = prepared[m.name]
            draws[m.name]["pr_auc"][b] = _weighted_pr_auc_from_sorted(p["y_sorted"], w[p["order"]])
            draws[m.name]["minority_f1"][b] = _weighted_f1(y, p["f1_mask"], w)
            draws[m.name]["recall_at_1pct_fpr"][b] = _weighted_recall(y, p["r1_mask"], w)
            draws[m.name]["recall_at_05pct_fpr"][b] = _weighted_recall(y, p["r05_mask"], w)

    model_cis = {m.name: {k: _ci_summary(draws[m.name][k]) for k in metrics} for m in models}
    contrast_cis: dict[str, dict] = {}
    for lhs, rhs in contrasts:
        label = f"{lhs}_minus_{rhs}"
        contrast_cis[label] = {k: _contrast_summary(draws[lhs][k] - draws[rhs][k]) for k in metrics}

    return {
        "n_boot": n_boot,
        "seed": seed,
        "n_test": int(n),
        "n_illicit": len(pos_idx),
        "models": model_cis,
        "paired_contrasts": contrast_cis,
    }
