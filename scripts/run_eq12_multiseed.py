"""Multi-seed equal-budget (eq12) HI-Small runner for M2, M3 (dt0/1h/24h), and M4 frontiers.

Reuses ``aml_dual_path.pipeline.gnn_experiment`` with zero duplicated training/eval logic.
Seed 42 lives in ``reports/phase3_equal_budget/HI-Small/``; additional seeds (e.g. 43, 44)
are written to ``reports/phase3_equal_budget/HI-Small/seed_<S>/`` and aggregated into
``reports/phase3_equal_budget/HI-Small/equal_budget_multiseed_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from aml_dual_path.eval.equal_budget import (
    build_equal_budget_summary,
    build_multiseed_equal_budget_summary,
)
from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.pipeline.gnn_experiment import (
    GnnHyperParams,
    GnnRunSpec,
    format_result_line,
    run_gnn_spec,
    run_m4_frontier,
)
from aml_dual_path.utils.logging_utils import configure_logging

configure_logging()
logger = logging.getLogger("eq12_multiseed")

EQ12_SPECS: tuple[GnnRunSpec, ...] = (
    GnnRunSpec(model_type="M2", delta_t_seconds=0, include_payment_format=True, run_tag="eq12"),
    GnnRunSpec(model_type="M3", delta_t_seconds=0, include_payment_format=True, run_tag="eq12"),
    GnnRunSpec(model_type="M3", delta_t_seconds=3600, include_payment_format=True, run_tag="eq12"),
    GnnRunSpec(model_type="M3", delta_t_seconds=86400, include_payment_format=True, run_tag="eq12"),
)


def _seed_out_dir(eq_root: Path, seed: int) -> Path:
    return eq_root if seed == 42 else eq_root / f"seed_{seed}"


def _run_one_seed(
    seed: int,
    graph,
    meta: dict,
    split_dir: Path,
    eq_root: Path,
    fallback_reports_dir: Path,
    skip_existing: bool,
    only_slugs: set[str] | None = None,
) -> Path:
    out_dir = _seed_out_dir(eq_root, seed)
    scratch_dir = split_dir if seed == 42 else split_dir / "multiseed_scratch" / f"seed_{seed}"
    hp = GnnHyperParams(epochs=12, neg_ratio=20, seed=seed, device="cpu")
    for spec in EQ12_SPECS:
        if only_slugs is not None and spec.slug not in only_slugs:
            continue
        res_path = out_dir / f"{spec.slug}_results.json"
        if skip_existing and res_path.exists():
            report = json.loads(res_path.read_text(encoding="utf-8"))
            logger.info("SKIP existing seed=%d %s", seed, spec.slug)
        else:
            logger.info("START seed=%d %s", seed, spec.slug)
            report = run_gnn_spec(spec, hp, graph, meta, split_dir, out_dir, scratch_dir)
            logger.info("DONE  seed=%d %s", seed, format_result_line("HI-Small", report))
        if spec.model_type == "M3":
            f_path = out_dir / f"m4_frontier_{spec.dt_label}_eq12.json"
            if not (skip_existing and f_path.exists()):
                run_m4_frontier(
                    spec,
                    report,
                    split_dir,
                    out_dir,
                    fallback_reports_dir=fallback_reports_dir,
                    scratch_dir=scratch_dir,
                )
    if all((out_dir / f"{s.slug}_results.json").exists() for s in EQ12_SPECS):
        summary = build_equal_budget_summary(out_dir)
        (out_dir / "equal_budget_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed equal-budget HI-Small GNN suite.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument(
        "--eq-root", type=Path, default=Path("reports/phase3_equal_budget/HI-Small")
    )
    parser.add_argument("--fallback-reports-dir", type=Path, default=Path("reports/phase2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--slugs", type=str, nargs="*", default=None)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    only_slugs = set(args.slugs) if args.slugs else None
    logger.info("Loading HI-Small multigraph once for seeds=%s slugs=%s", args.seeds, only_slugs)
    graph, meta = build_multigraph_from_parquet_dir(args.split_dir, include_payment_format=True)

    for seed in args.seeds:
        _run_one_seed(
            seed=seed,
            graph=graph,
            meta=meta,
            split_dir=args.split_dir,
            eq_root=args.eq_root,
            fallback_reports_dir=args.fallback_reports_dir,
            skip_existing=args.skip_existing,
            only_slugs=only_slugs,
        )

    complete_seed_dirs: dict[int, Path] = {}
    for seed in (42, 43, 44):
        sdir = _seed_out_dir(args.eq_root, seed)
        if all((sdir / f"{s.slug}_results.json").exists() for s in EQ12_SPECS):
            complete_seed_dirs[seed] = sdir
    if len(complete_seed_dirs) >= 2:
        multi = build_multiseed_equal_budget_summary(complete_seed_dirs)
        out_path = args.eq_root / "equal_budget_multiseed_summary.json"
        out_path.write_text(json.dumps(multi, indent=2) + "\n", encoding="utf-8")
        logger.info(
            "Wrote multi-seed summary to %s (seeds=%s)", out_path, sorted(complete_seed_dirs)
        )


if __name__ == "__main__":
    main()
