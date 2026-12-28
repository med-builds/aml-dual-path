"""Fast-Path M1 LightGBM streaming scorer (<50 ms target p95 end-to-end latency).

Complexity per event:
- Feature extraction: O(1) amortized via :class:`Causal1HopStateStore`.
- LightGBM inference: O(T · D) where T = ``best_iteration`` (~236 trees) and D = tree depth (~6).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from aml_dual_path.serving.contracts import TransactionEvent
from aml_dual_path.serving.state_store import Causal1HopStateStore


@dataclass(frozen=True)
class M1ArtifactBundle:
    """Loaded metadata for a trained M1 LightGBM booster."""

    features: list[str]
    cat_maps: dict[str, dict[str, int]]
    best_iteration: int
    f1_threshold: float
    fpr_1pct_threshold: float
    fpr_05pct_threshold: float


def load_m1_metadata(meta_path: Path) -> M1ArtifactBundle:
    """Load ``m1_booster.meta.json`` produced during Phase 2/3 training."""
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    return M1ArtifactBundle(
        features=list(raw["features"]),
        cat_maps=dict(raw["cat_maps"]),
        best_iteration=int(raw["best_iteration"]),
        f1_threshold=float(raw["f1_threshold"]),
        fpr_1pct_threshold=float(raw["fpr_1pct_threshold"]),
        fpr_05pct_threshold=float(raw["fpr_05pct_threshold"]),
    )


class M1FastPathScorer:
    """Online single-event Fast-Path M1 scorer backed by a trained LightGBM Booster."""

    def __init__(
        self,
        booster_path: Path,
        meta_path: Path,
        num_threads: int = 1,
    ) -> None:
        self.meta = load_m1_metadata(meta_path)
        self._booster = lgb.Booster(model_file=str(booster_path))
        self._num_threads = num_threads
        self.state = Causal1HopStateStore(self.meta.features, self.meta.cat_maps)

    def warmup_event(self, event: TransactionEvent) -> None:
        """Advance causal 1-hop state with a historical event without running inference."""
        self.state.extract_and_update(event)

    def score_event(self, event: TransactionEvent) -> tuple[float, dict[str, float], float, float]:
        """Compute causal 61-feature vector and M1 probability for one event.

        Returns ``(m1_score, structural_features, feature_ms, inference_ms)``.
        """
        t0 = time.perf_counter()
        vec, struct = self.state.extract_and_update(event)
        t1 = time.perf_counter()
        score = float(
            self._booster.predict(
                vec.reshape(1, -1),
                num_iteration=self.meta.best_iteration,
                num_threads=self._num_threads,
            )[0]
        )
        t2 = time.perf_counter()
        return score, struct, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

    def score_feature_matrix(self, matrix: np.ndarray) -> np.ndarray:
        """Vectorized batch scoring helper for parity checks and micro-batch benchmarks."""
        return self._booster.predict(
            matrix,
            num_iteration=self.meta.best_iteration,
            num_threads=self._num_threads,
        ).astype(np.float64)
