"""Benchmark gradient-based edge-mask attribution for M3 on escalated HI-Small test cases."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.serving.gnn_explainer import M3EdgeMaskExplainer
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("phase4_gnn_explain")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M3 GNN edge-mask benchmark on HI-Small.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("data/processed/HI-Small/models/m3_dt1h.pt")
    )
    parser.add_argument("--n-cases", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--out-json", type=Path, default=Path("reports/phase4/gnn_explain_results.json")
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    graph, meta = build_multigraph_from_parquet_dir(args.split_dir, include_payment_format=True)
    test_eids = meta["test_edge_ids"]
    test_max_ts = int(meta["test_max_ts"])

    m1_val = np.load(args.split_dir / "m1_val_scores.npy")
    m1_test = np.load(args.split_dir / "m1_test_scores.npy")
    tau_1pct = float(np.quantile(m1_val, 0.99))
    esc_pos = np.flatnonzero(m1_test >= tau_1pct)
    # Pick top-N highest-M1 escalated test transactions for deterministic analyst review.
    top_esc = esc_pos[np.argsort(-m1_test[esc_pos])[: args.n_cases]]

    explainer = M3EdgeMaskExplainer.from_checkpoint(
        checkpoint_path=args.checkpoint,
        graph=graph,
        delta_t_seconds=3600,
        fanouts=(10, 5),
        device="cpu",
    )

    latencies_ms: list[float] = []
    sub_edges_counts: list[int] = []
    sample_cases: list[dict] = []
    for pos in top_esc:
        eid = int(test_eids[int(pos)])
        exp = explainer.explain_edge(eid, max_allowed_ts=test_max_ts, top_k=args.top_k)
        latencies_ms.append(exp.explain_ms)
        sub_edges_counts.append(exp.subgraph_edges)
        if len(sample_cases) < 5:
            d = exp.to_dict()
            d["m1_score"] = round(float(m1_test[int(pos)]), 6)
            d["is_laundering"] = int(graph.labels[eid])
            sample_cases.append(d)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    result = {
        "dataset": args.split_dir.name,
        "method": "gradient_x_edge_input_attribution (single forward+backward pass over 2-hop subgraph)",
        "why_gradient_over_pyg_gnnexplainer": (
            "DirectedMultiGNN uses custom directed-multigraph dict batches (bidirectional ports, "
            "relative timestamps, Ego-IDs, separate fwd/rev GINEConv) incompatible with PyG stock "
            "GNNExplainer's homogeneous (x, edge_index) node-classification API, and single-pass "
            "gradient attribution is ~100x faster than 200-step iterative mask optimization."
        ),
        "checkpoint_used": str(args.checkpoint),
        "delta_t_seconds": 3600,
        "cases_explained": len(latencies_ms),
        "top_k_edges": args.top_k,
        "mean_subgraph_edges": round(float(np.mean(sub_edges_counts)), 1),
        "explain_latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 4),
            "p95": round(float(np.percentile(lat_arr, 95)), 4),
            "p99": round(float(np.percentile(lat_arr, 99)), 4),
            "mean": round(float(lat_arr.mean()), 4),
        },
        "sample_escalated_explanations": sample_cases,
        "seed": 42,
        "hardware": collect_hardware_info(device="cpu"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "scope_note": (
            f"Measured on CPU for the top {len(latencies_ms)} M1-escalated HI-Small test "
            "transactions (tau_1pct frozen on validation) using trained checkpoint m3_dt1h.pt."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "GNN edge-mask benchmark done in %.1fs | cases=%d p50=%.3fms p95=%.3fms mean=%.3fms",
        result["runtime_seconds"],
        len(latencies_ms),
        result["explain_latency_ms"]["p50"],
        result["explain_latency_ms"]["p95"],
        result["explain_latency_ms"]["mean"],
    )


if __name__ == "__main__":
    main()
