"""M4 Dual-Path Escalation Router (Top-K score cascading, structural rule gating, and hybrid).

Uses validation-frozen quantile thresholds (``tau_k``) and log-odds fusion weight ``alpha_m3``
calibrated in Phase 3 so online routing never leaks test distribution statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aml_dual_path.models.m4_escalation import blend_log_odds

# Structural rule trigger constants matching Phase 3 M4_structural_rule_trigger.
STRUCT_MIN_FAN_OUT_24H = 2.0
STRUCT_MIN_FAN_IN_24H = 2.0
STRUCT_MIN_PAIR_7D = 2.0
STRUCT_MIN_PASSTHROUGH_RATIO = 0.25


@dataclass(frozen=True)
class RouterConfig:
    """Immutable routing configuration calibrated strictly on the validation split."""

    policy: str = "topk"  # "topk" | "structural_rule" | "hybrid"
    m1_threshold: float = 0.004492  # frozen validation quantile tau_K
    alpha_m3: float = 0.40  # validation-calibrated log-odds blend weight for M3
    sar_alert_threshold: float = 0.004492  # threshold for opening a SAR queue case


def structural_rule_triggered(struct: dict[str, float]) -> bool:
    """Return True if an event exhibits zero-M1-score multi-hop structural laundering motifs.

    Matches the exact Phase 3 ``M4_structural_rule_trigger`` rule:
    reciprocal pair, pass-through mule flow, repeated pair burst, or cross-bank fan-out/fan-in.
    Time: O(1); space: O(1).
    """
    if struct.get("has_recip_7d", 0.0) > 0.0:
        return True
    if (
        struct.get("sender_in_tx_cnt_24h", 0.0) > 0.0
        and struct.get("sender_in_out_amt_ratio_24h", 0.0) >= STRUCT_MIN_PASSTHROUGH_RATIO
    ):
        return True
    if struct.get("pair_tx_cnt_7d", 0.0) >= STRUCT_MIN_PAIR_7D:
        return True
    cross_bank = struct.get("same_bank", 1.0) < 0.5
    return cross_bank and (
        struct.get("sender_out_uniq_dst_24h", 0.0) >= STRUCT_MIN_FAN_OUT_24H
        or struct.get("receiver_in_uniq_src_24h", 0.0) >= STRUCT_MIN_FAN_IN_24H
    )


class DualPathEscalationRouter:
    """Routes Fast-Path M1 decisions to either immediate resolution or Deep-Path M3 escalation."""

    def __init__(self, config: RouterConfig) -> None:
        if config.policy not in ("topk", "structural_rule", "hybrid"):
            raise ValueError(f"Unsupported routing policy '{config.policy}'")
        self.config = config

    def should_escalate(
        self, m1_score: float, struct_features: dict[str, float]
    ) -> tuple[bool, str]:
        """Decide whether to escalate an event to Deep-Path M3 in O(1) time."""
        by_score = m1_score >= self.config.m1_threshold
        by_struct = structural_rule_triggered(struct_features)
        if self.config.policy == "topk":
            return (True, "topk_score") if by_score else (False, "fast_path_only")
        if self.config.policy == "structural_rule":
            return (True, "structural_motif") if by_struct else (False, "fast_path_only")
        # hybrid: union of Top-K score and structural motif trigger
        if by_score and by_struct:
            return True, "hybrid_score_and_motif"
        if by_score:
            return True, "hybrid_score"
        if by_struct:
            return True, "hybrid_motif"
        return False, "fast_path_only"

    def fuse_scores(self, m1_scores: np.ndarray, m3_scores: np.ndarray) -> np.ndarray:
        """Apply validation-calibrated log-odds fusion ``blend_log_odds(M1, M3, alpha_m3)``."""
        return blend_log_odds(
            np.asarray(m1_scores, dtype=np.float64),
            np.asarray(m3_scores, dtype=np.float64),
            self.config.alpha_m3,
        )
