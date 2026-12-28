"""Gradient-based edge-mask attribution for M3 (DirectedMultiGNN) on sampled 2-hop subgraphs.

Uses single-pass input-gradient edge attribution ``|sum_d (d logit / d e_attr_d * e_attr_d)|``
(normalized to ``[0, 1]`` across sampled context edges) rather than PyG's stock ``GNNExplainer``
because ``DirectedMultiGNN`` is a custom directed-multigraph edge-scoring architecture with
bidirectional port embeddings, relative timestamps, Ego-IDs, and separate forward/reverse
convolutions (incompatible with PyG's homogeneous node-classification ``(x, edge_index)``
signature, and 100x faster than iterative mask optimization: 1 forward+backward pass).

Complexity per explained transaction:
- Time: O(|E_sub| · H^2) (1 forward + 1 backward pass over the sampled 2-hop subgraph).
- Space: O(|E_sub| · F_edge + |V_sub| · H).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.graph.sampler import sample_temporal_khop_batch
from aml_dual_path.models.gnn_models import DirectedMultiGNN


@dataclass(frozen=True)
class EdgeAttribution:
    """One influential context edge in a transaction's 2-hop multigraph explanation."""

    edge_id: int
    src_node: int
    dst_node: int
    timestamp_epoch: int
    rel_ts_seconds: int
    importance_norm: float
    raw_attribution: float


@dataclass(frozen=True)
class GnnEdgeMaskExplanation:
    """Top-k influential subgraph edges for one target transaction under M3."""

    target_edge_id: int
    m3_score: float
    subgraph_nodes: int
    subgraph_edges: int
    top_edges: list[EdgeAttribution]
    explain_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_edge_id": self.target_edge_id,
            "m3_score": round(self.m3_score, 6),
            "subgraph_nodes": self.subgraph_nodes,
            "subgraph_edges": self.subgraph_edges,
            "explain_ms": round(self.explain_ms, 4),
            "top_edges": [
                {
                    "edge_id": e.edge_id,
                    "src_node": e.src_node,
                    "dst_node": e.dst_node,
                    "timestamp_epoch": e.timestamp_epoch,
                    "rel_ts_seconds": e.rel_ts_seconds,
                    "importance_norm": round(e.importance_norm, 6),
                    "raw_attribution": round(e.raw_attribution, 6),
                }
                for e in self.top_edges
            ],
        }


class M3EdgeMaskExplainer:
    """Gradient-based edge-mask explainer for a trained :class:`DirectedMultiGNN`."""

    def __init__(
        self,
        model: DirectedMultiGNN,
        graph: TemporalMultigraph,
        delta_t_seconds: int = 3600,
        fanouts: tuple[int, ...] = (10, 5),
        log_odds_shift: float = 0.0,
        device: str = "cpu",
    ) -> None:
        self._model = model.to(device)
        self._model.eval()
        self._graph = graph
        self._delta_t = delta_t_seconds
        self._fanouts = fanouts
        self._log_odds_shift = log_odds_shift
        self._device = device

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        graph: TemporalMultigraph,
        delta_t_seconds: int = 3600,
        fanouts: tuple[int, ...] = (10, 5),
        device: str = "cpu",
    ) -> M3EdgeMaskExplainer:
        """Load a self-describing ``m3_*.pt`` checkpoint produced by ``gnn_trainer``."""
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if isinstance(payload, dict) and "state_dict" in payload:
            meta = payload.get("metadata", {})
            state_dict = payload["state_dict"]
            edge_in_dim = int(meta.get("edge_in_dim", graph.edge_feat_dim))
            hidden_dim = int(meta.get("hidden_dim", 64))
            num_layers = int(meta.get("num_layers", 2))
            dropout = float(meta.get("dropout", 0.1))
            backbone = "pna" if meta.get("model_type") == "M3_PNA" else "gine"
            shift = float(meta.get("log_odds_shift", 0.0))
        else:
            state_dict = payload
            edge_in_dim, hidden_dim, num_layers, dropout, backbone, shift = (
                graph.edge_feat_dim,
                64,
                2,
                0.1,
                "gine",
                0.0,
            )
        model = DirectedMultiGNN(
            edge_in_dim=edge_in_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            backbone=backbone,
        )
        model.load_state_dict(state_dict)
        return cls(
            model=model,
            graph=graph,
            delta_t_seconds=delta_t_seconds,
            fanouts=fanouts,
            log_odds_shift=shift,
            device=device,
        )

    def explain_edge(
        self, target_edge_id: int, max_allowed_ts: int, top_k: int = 5
    ) -> GnnEdgeMaskExplanation:
        """Compute normalized edge-mask importances over the 2-hop subgraph of ``target_edge_id``."""
        t0 = time.perf_counter()
        sub = sample_temporal_khop_batch(
            graph=self._graph,
            target_edge_ids=np.array([target_edge_id], dtype=np.int32),
            delta_t_seconds=self._delta_t,
            fanouts=self._fanouts,
            max_allowed_ts=max_allowed_ts,
            include_reverse=True,
        )
        t_batch = sub.to_torch(self._graph, device=self._device)
        e_attr = t_batch["edge_attr"].detach().clone().requires_grad_(True)
        t_batch["edge_attr"] = e_attr

        self._model.zero_grad(set_to_none=True)
        logit = self._model(t_batch)[0]
        logit.backward()

        grad = e_attr.grad
        assert grad is not None
        raw_imp = torch.abs((grad * e_attr).sum(dim=-1)).detach().cpu().numpy()
        max_imp = float(raw_imp.max()) if raw_imp.size > 0 else 0.0
        norm_imp = raw_imp / max_imp if max_imp > 0.0 else np.zeros_like(raw_imp)
        m3_score = float(torch.sigmoid(logit.detach() - self._log_odds_shift).cpu().item())
        explain_ms = (time.perf_counter() - t0) * 1000.0

        sampled_eids = sub.sampled_edge_ids
        target_ts = int(self._graph.ts[target_edge_id])
        k = min(top_k, len(sampled_eids))
        order = np.argsort(-raw_imp)[:k]
        top_edges = [
            EdgeAttribution(
                edge_id=int(sampled_eids[int(i)]),
                src_node=int(self._graph.src[int(sampled_eids[int(i)])]),
                dst_node=int(self._graph.dst[int(sampled_eids[int(i)])]),
                timestamp_epoch=int(self._graph.ts[int(sampled_eids[int(i)])]),
                rel_ts_seconds=int(self._graph.ts[int(sampled_eids[int(i)])]) - target_ts,
                importance_norm=float(norm_imp[int(i)]),
                raw_attribution=float(raw_imp[int(i)]),
            )
            for i in order
        ]
        return GnnEdgeMaskExplanation(
            target_edge_id=int(target_edge_id),
            m3_score=m3_score,
            subgraph_nodes=int(t_batch["num_nodes"]),
            subgraph_edges=len(sampled_eids),
            top_edges=top_edges,
            explain_ms=explain_ms,
        )
