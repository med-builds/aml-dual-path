"""Unit tests for MLflow tracking, PNA backbone, VRAM reporting, and M3 edge-mask attribution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.models.gnn_models import DirectedMultiGNN, PNADirectedConv
from aml_dual_path.models.gnn_trainer import _read_vram_stats
from aml_dual_path.serving.gnn_explainer import M3EdgeMaskExplainer
from aml_dual_path.training.tracking import MlflowTracker


def _tiny_multigraph() -> TemporalMultigraph:
    n_nodes, n_edges, feat_dim = 6, 12, 8
    rng = np.random.default_rng(7)
    src = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 0], dtype=np.int32)
    dst = np.array([1, 2, 3, 4, 5, 2, 3, 4, 5, 0, 1, 3], dtype=np.int32)
    ts = np.arange(1000, 1000 + n_edges * 60, 60, dtype=np.int64)
    labels = np.array([0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1], dtype=np.int8)
    edge_feats = rng.normal(size=(n_edges, feat_dim)).astype(np.float32)
    out_ports = np.zeros(n_edges, dtype=np.int32)
    in_ports = np.zeros(n_edges, dtype=np.int32)

    out_indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    in_indptr = np.zeros(n_nodes + 1, dtype=np.int64)
    out_order = np.argsort(src, kind="stable")
    in_order = np.argsort(dst, kind="stable")
    np.add.at(out_indptr[1:], src, 1)
    np.add.at(in_indptr[1:], dst, 1)
    out_indptr = np.cumsum(out_indptr)
    in_indptr = np.cumsum(in_indptr)

    return TemporalMultigraph(
        num_nodes=n_nodes,
        src=src,
        dst=dst,
        ts=ts,
        edge_feats=edge_feats,
        labels=labels,
        out_ports=out_ports,
        in_ports=in_ports,
        out_indptr=out_indptr,
        out_edges=out_order.astype(np.int32),
        out_ts=ts[out_order],
        in_indptr=in_indptr,
        in_edges=in_order.astype(np.int32),
        in_ts=ts[in_order],
    )


def test_pna_directed_conv_and_multignn_backbone_forward_backward() -> None:
    conv = PNADirectedConv(hidden_dim=16, dropout=0.0)
    h = torch.randn(5, 16, requires_grad=True)
    edge_index = torch.tensor([[0, 1, 2, 1], [1, 2, 3, 2]], dtype=torch.long)
    e_emb = torch.randn(4, 16)
    out = conv(h, edge_index, e_emb)
    assert out.shape == (5, 16)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    model = DirectedMultiGNN(edge_in_dim=8, hidden_dim=16, num_layers=2, backbone="pna")
    batch = {
        "num_nodes": torch.tensor(5),
        "ego_ids": torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0]),
        "edge_index": edge_index,
        "edge_attr": torch.randn(4, 8),
        "out_ports": torch.zeros(4, dtype=torch.int32),
        "in_ports": torch.zeros(4, dtype=torch.int32),
        "rel_ts": torch.zeros(4),
        "target_src": torch.tensor([0, 1]),
        "target_dst": torch.tensor([1, 2]),
        "target_edge_attr": torch.randn(2, 8),
        "target_out_ports": torch.zeros(2, dtype=torch.int32),
        "target_in_ports": torch.zeros(2, dtype=torch.int32),
        "target_rel_ts": torch.zeros(2),
    }
    logits = model(batch)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()


def test_vram_stats_reports_cpu_honestly() -> None:
    stats = _read_vram_stats("cpu")
    assert stats["peak_vram_mb"] is None
    assert stats["peak_vram_reserved_mb"] is None
    assert "device=cpu" in str(stats["vram_note"])


def test_gnn_edge_mask_explainer_ordering_and_bounds() -> None:
    graph = _tiny_multigraph()
    model = DirectedMultiGNN(edge_in_dim=8, hidden_dim=16, num_layers=2, backbone="gine")
    explainer = M3EdgeMaskExplainer(model=model, graph=graph, delta_t_seconds=3600, fanouts=(5, 5))
    exp = explainer.explain_edge(target_edge_id=10, max_allowed_ts=2000, top_k=4)
    assert exp.target_edge_id == 10
    assert 0.0 <= exp.m3_score <= 1.0
    assert 1 <= len(exp.top_edges) <= 4
    imps = [e.importance_norm for e in exp.top_edges]
    assert all(0.0 <= x <= 1.0 + 1e-6 for x in imps)
    assert imps == sorted(imps, reverse=True)


def test_mlflow_tracker_logs_and_reads_back(tmp_path: Path) -> None:
    db_uri = f"sqlite:///{tmp_path / 'test_mlflow.db'}"
    tracker = MlflowTracker(tracking_uri=db_uri, experiment_name="test-aml-exp")
    fake_report = tmp_path / "m1_fake.json"
    fake_report.write_text(
        json.dumps(
            {
                "model_name": "M1",
                "model_type": "M1",
                "seed": 42,
                "hyperparams": {"num_leaves": 63},
                "test_metrics": {"pr_auc": 0.4615, "minority_f1": 0.4809},
                "systems": {"train_seconds": 12.3, "single_event_latency_ms": {"p95": 0.186}},
            }
        ),
        encoding="utf-8",
    )
    rid1 = tracker.log_json_report(fake_report, "M1_test", "HI-Small", "M1")
    rid2 = tracker.log_custom_run("fresh_run", {"seed": 42}, {"pr_auc": 0.5}, {"stage": "check"})
    assert rid1 and rid2 and rid1 != rid2

    summary = tracker.read_back_summary()
    assert summary["total_runs"] == 2
    assert summary["experiment_name"] == "test-aml-exp"
    names = {r["run_name"] for r in summary["runs"]}
    assert names == {"M1_test", "fresh_run"}
