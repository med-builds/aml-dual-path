"""CLI: train/evaluate one M2 or M3 configuration on an in-memory graph (HI-Small scale)."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.pipeline.gnn_experiment import (
    GnnHyperParams,
    GnnRunSpec,
    format_result_line,
    run_gnn_spec,
)
from aml_dual_path.utils.logging_utils import configure_logging

logger = logging.getLogger("run_phase2_gnn")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate M2 or M3 GNN.")
    p.add_argument("--dataset", default="HI-Small", choices=["HI-Small", "HI-Medium", "LI-Medium"])
    p.add_argument("--model", required=True, choices=["M2", "M3"])
    p.add_argument("--delta-t-seconds", type=int, default=0, help="Δt in seconds (0, 3600, 86400).")
    p.add_argument("--no-format", action="store_true", help="Exclude Payment Format ablation.")
    defaults = GnnHyperParams()
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--eval-batch-size", type=int, default=defaults.eval_batch_size)
    p.add_argument("--fanouts", type=int, nargs="+", default=list(defaults.fanouts))
    p.add_argument("--neg-ratio", type=int, default=defaults.neg_ratio)
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--run-tag", default="", help="Artifact-name suffix so reruns never overwrite.")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/phase2"))
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging()
    split_dir = args.processed_dir / args.dataset
    spec = GnnRunSpec(
        model_type=args.model,
        delta_t_seconds=args.delta_t_seconds,
        include_payment_format=not args.no_format,
        run_tag=args.run_tag,
    )
    hp = GnnHyperParams(
        epochs=args.epochs,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        fanouts=tuple(args.fanouts),
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        device=args.device,
    )
    t0 = time.perf_counter()
    graph, meta = build_multigraph_from_parquet_dir(
        split_dir=split_dir, include_payment_format=spec.include_payment_format
    )
    logger.info(
        "[%s] built graph in %.1fs | nodes=%s edges=%s edge_dim=%d",
        args.dataset,
        time.perf_counter() - t0,
        f"{graph.num_nodes:,}",
        f"{graph.num_edges:,}",
        graph.edge_feat_dim,
    )
    report = run_gnn_spec(spec, hp, graph, meta, split_dir, args.reports_dir / args.dataset)
    logger.info(format_result_line(args.dataset, report))


if __name__ == "__main__":
    main()
