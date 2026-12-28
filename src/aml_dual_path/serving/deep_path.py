"""Deep-Path M3 micro-batch GNN worker with strictly causal Δt neighborhood sampling.

Complexity per micro-batch of B escalated transactions with 2-hop fanouts (f1, f2):
- Sampling: O(B · f1 · f2 · log(deg)) via C++17 temporal binary-search CSR sampler.
- Inference: O(|E_sub| · H^2) for 2-layer DirectedMultiGNN with hidden dim H=64.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.models.gnn_models import DirectedMultiGNN
from aml_dual_path.models.gnn_trainer import score_edges_chronologically
from aml_dual_path.models.m4_escalation import blend_log_odds
from aml_dual_path.serving.contracts import DeepPathDecision


class M3MicroBatchWorker:
    """Loads a trained DirectedMultiGNN checkpoint and scores escalated transaction micro-batches."""

    def __init__(
        self,
        checkpoint_path: Path,
        graph: TemporalMultigraph,
        delta_t_seconds: int = 3600,
        alpha_m3: float = 0.40,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        fanouts: tuple[int, ...] = (10, 5),
        log_odds_shift: float = 0.0,
        device: str = "cpu",
    ) -> None:
        self.graph = graph
        self.delta_t_seconds = delta_t_seconds
        self.alpha_m3 = alpha_m3
        self.fanouts = fanouts
        self.log_odds_shift = log_odds_shift
        self.device = device
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            hidden_dim = int(ckpt.get("hidden_dim", hidden_dim))
            num_layers = int(ckpt.get("num_layers", num_layers))
            dropout = float(ckpt.get("dropout", dropout))
            self.delta_t_seconds = int(ckpt.get("delta_t_seconds", delta_t_seconds))
            self.log_odds_shift = float(ckpt.get("log_odds_shift", log_odds_shift))
        self.model = DirectedMultiGNN(
            edge_in_dim=graph.edge_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        ).to(device)
        self.model.load_state_dict(state)
        self.model.eval()

    def score_micro_batch(
        self,
        edge_ids: np.ndarray,
        m1_scores: np.ndarray,
        max_allowed_ts: int,
    ) -> list[DeepPathDecision]:
        """Score a micro-batch of escalated edges with strict Δt causality and fuse with M1."""
        if len(edge_ids) == 0:
            return []
        t0 = time.perf_counter()
        m3_scores, _, _ = score_edges_chronologically(
            model=self.model,
            graph=self.graph,
            edge_ids=np.asarray(edge_ids, dtype=np.int32),
            delta_t_seconds=self.delta_t_seconds,
            fanouts=self.fanouts,
            max_allowed_ts=max_allowed_ts,
            include_reverse=True,
            eval_batch_size=max(len(edge_ids), 1),
            device=self.device,
            verify_first_n_batches=1,
            log_odds_shift=self.log_odds_shift,
        )
        fused = blend_log_odds(np.asarray(m1_scores, dtype=np.float64), m3_scores, self.alpha_m3)
        per_event_ms = ((time.perf_counter() - t0) * 1000.0) / len(edge_ids)
        return [
            DeepPathDecision(
                tx_id=int(eid),
                m1_score=float(m1),
                m3_score=float(m3),
                fused_score=float(f),
                delta_t_seconds=self.delta_t_seconds,
                deep_inference_ms=per_event_ms,
            )
            for eid, m1, m3, f in zip(edge_ids, m1_scores, m3_scores, fused, strict=True)
        ]
