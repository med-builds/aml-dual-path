"""Real TreeSHAP explainability for the M1 LightGBM Fast-Path booster.

Uses ``shap.TreeExplainer`` directly on the trained LightGBM Booster to produce exact
per-transaction Shapley log-odds contributions satisfying local accuracy:
``base_value + sum(shap_values) == raw_margin``.

Complexity per event:
- Time: O(T · L · D^2) where T = ``best_iteration``, L = leaves per tree, D = tree depth.
- Space: O(F) where F = 61 features.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import shap


@dataclass(frozen=True)
class ShapFeatureContribution:
    """Single feature's exact TreeSHAP contribution for one transaction."""

    feature: str
    value: float
    shap_value: float


@dataclass(frozen=True)
class ShapExplanation:
    """Per-transaction TreeSHAP explanation with additivity check and timing."""

    base_value: float
    raw_margin: float
    shap_sum: float
    additivity_error: float
    top_features: list[ShapFeatureContribution]
    shap_ms: float

    def top_features_as_dicts(self) -> list[dict[str, float | str]]:
        """Serialize top-k contributions for FastAPI JSON responses and SQLite SAR storage."""
        return [
            {
                "feature": c.feature,
                "value": round(c.value, 6),
                "shap_value": round(c.shap_value, 6),
            }
            for c in self.top_features
        ]


def _extract_positive_class(values: np.ndarray, expected: object) -> tuple[np.ndarray, float]:
    """Normalize TreeExplainer output across binary/single-output SHAP versions."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    elif isinstance(values, list) and len(values) == 2:
        arr = np.asarray(values[1], dtype=np.float64)

    exp_arr = np.asarray(expected, dtype=np.float64).ravel()
    base = float(exp_arr[-1])
    return arr, base


class M1ShapExplainer:
    """Exact TreeSHAP explainer bound to a trained M1 LightGBM Booster."""

    def __init__(
        self,
        booster: lgb.Booster,
        feature_names: list[str],
        best_iteration: int | None = None,
    ) -> None:
        self._booster = booster
        self._feature_names = list(feature_names)
        self._best_iteration = best_iteration
        self._explainer = shap.TreeExplainer(booster)

    @property
    def feature_names(self) -> list[str]:
        return list(self._feature_names)

    def explain_vector(self, vec: np.ndarray, top_k: int = 5) -> ShapExplanation:
        """Compute exact TreeSHAP values for a single 1D feature vector and return top-k."""
        x = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        t0 = time.perf_counter()
        raw_shap = self._explainer.shap_values(x)
        shap_row, base_value = _extract_positive_class(raw_shap, self._explainer.expected_value)
        contrib = shap_row[0]
        shap_ms = (time.perf_counter() - t0) * 1000.0

        raw_margin = float(
            self._booster.predict(
                x,
                raw_score=True,
                num_iteration=self._best_iteration,
                num_threads=1,
            )[0]
        )
        shap_sum = float(np.sum(contrib))
        additivity_err = abs((base_value + shap_sum) - raw_margin)

        k = max(1, min(top_k, len(self._feature_names)))
        order = np.argsort(-np.abs(contrib))[:k]
        top = [
            ShapFeatureContribution(
                feature=self._feature_names[int(idx)],
                value=float(x[0, int(idx)]),
                shap_value=float(contrib[int(idx)]),
            )
            for idx in order
        ]
        return ShapExplanation(
            base_value=base_value,
            raw_margin=raw_margin,
            shap_sum=shap_sum,
            additivity_error=additivity_err,
            top_features=top,
            shap_ms=shap_ms,
        )
