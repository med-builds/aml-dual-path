"""Phase 3 GNN suite: job planning, resumable execution, OOM back-off and summary table.

Used by both ``scripts/run_phase3_gpu.py`` and the Kaggle entrypoint. Each completed configuration
is persisted immediately (``<slug>_results.json``), so a killed session loses at most one config
when re-run with ``skip_existing=True``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from aml_dual_path.graph.mmap_store import (
    build_multigraph_mmap_from_parquet_dir,
    load_multigraph_mmap_with_meta,
)
from aml_dual_path.pipeline.gnn_experiment import (
    GnnHyperParams,
    GnnRunSpec,
    format_result_line,
    run_gnn_spec,
    run_m4_frontier,
)

logger = logging.getLogger(__name__)

NO_FORMAT_DELTA_T_SECONDS = 3600
MIN_EVAL_BATCH = 1024
MMAP_WITH_FORMAT = "multigraph_mmap"
MMAP_NO_FORMAT = "multigraph_mmap_no_format"


def plan_jobs(
    models: Sequence[str],
    delta_ts: Sequence[int],
    include_no_format: bool,
    run_tag: str = "",
) -> list[GnnRunSpec]:
    """Return the ordered job list: M2 at Δt=0 only, M3 at every Δt, optional M3-NoFormat@1h."""
    jobs: list[GnnRunSpec] = []
    if "M2" in models:
        jobs.append(GnnRunSpec("M2", 0, True, run_tag))
    if "M3" in models:
        jobs.extend(GnnRunSpec("M3", dt, True, run_tag) for dt in delta_ts)
        if include_no_format:
            jobs.append(GnnRunSpec("M3", NO_FORMAT_DELTA_T_SECONDS, False, run_tag))
    return jobs


def is_oom_error(exc: BaseException) -> bool:
    """True for CUDA/host out-of-memory errors (torch raises RuntimeError subclasses)."""
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


def run_with_oom_backoff(
    run: Callable[[GnnHyperParams], dict], hp: GnnHyperParams, min_eval_batch: int = MIN_EVAL_BATCH
) -> tuple[dict, GnnHyperParams]:
    """Call ``run(hp)``; on OOM halve ``eval_batch_size`` then ``batch_size`` and retry.

    Eval batch only changes memory, not results; the train batch is reduced last because it
    alters optimisation. The effective hyper-parameters are returned and must be reported.
    """
    while True:
        try:
            return run(hp), hp
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            if hp.eval_batch_size > min_eval_batch:
                hp = replace(hp, eval_batch_size=hp.eval_batch_size // 2)
            elif hp.batch_size > min_eval_batch // 2:
                hp = replace(hp, batch_size=hp.batch_size // 2)
            else:
                raise
            logger.warning(
                "OOM: retrying with batch_size=%d eval_batch_size=%d",
                hp.batch_size,
                hp.eval_batch_size,
            )


def _load_graph(split_dir: Path, work_dir: Path, include_payment_format: bool):
    name = MMAP_WITH_FORMAT if include_payment_format else MMAP_NO_FORMAT
    mmap_dir = work_dir / name
    build_multigraph_mmap_from_parquet_dir(
        split_dir, mmap_dir, include_payment_format=include_payment_format, overwrite=False
    )
    return load_multigraph_mmap_with_meta(mmap_dir)


def run_suite(
    dataset: str,
    jobs: Iterable[GnnRunSpec],
    hp: GnnHyperParams,
    split_dir: Path,
    out_dir: Path,
    skip_existing: bool = True,
    fallback_reports_dir: Path | None = None,
    on_result: Callable[[str, GnnRunSpec, dict], None] | None = None,
    scratch_dir: Path | None = None,
    evict_previous_mmap: bool = False,
) -> list[dict]:
    """Run all ``jobs`` sequentially on ``dataset`` and return the reports (skipped ones loaded).

    Graphs are memory-mapped into ``scratch_dir`` (defaults to ``split_dir``) so RAM stays
    bounded and read-only input directories (e.g. ``/kaggle/input``) are never modified.
    When ``evict_previous_mmap=True``, any previously loaded format variant's mmap folder is
    deleted from ``scratch_dir`` before building the next variant (keeps peak Kaggle scratch
    disk ~10.4 GB instead of ~17.6 GB).
    """
    import gc
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = scratch_dir if scratch_dir is not None else split_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    graphs: dict[bool, tuple] = {}
    reports: list[dict] = []
    for spec in jobs:
        out_json = out_dir / f"{spec.slug}_results.json"
        if skip_existing and out_json.exists():
            logger.info("[%s] skipping existing %s", dataset, out_json.name)
            reports.append(json.loads(out_json.read_text(encoding="utf-8")))
            continue

        if spec.include_payment_format not in graphs:
            if evict_previous_mmap and graphs:
                prev_keys = list(graphs.keys())
                graphs.clear()
                gc.collect()
                for prev_fmt in prev_keys:
                    prev_dir = work_dir / (MMAP_WITH_FORMAT if prev_fmt else MMAP_NO_FORMAT)
                    shutil.rmtree(prev_dir, ignore_errors=True)
            t0 = time.perf_counter()
            graphs[spec.include_payment_format] = _load_graph(
                split_dir, work_dir, spec.include_payment_format
            )
            logger.info("[%s] graph ready in %.1fs", dataset, time.perf_counter() - t0)
        graph, meta = graphs[spec.include_payment_format]

        report, used_hp = run_with_oom_backoff(
            lambda h, s=spec, g=graph, m=meta: run_gnn_spec(
                s, h, g, m, split_dir, out_dir, scratch_dir=work_dir
            ),
            hp,
        )
        if used_hp != hp:  # record the back-off so the JSON stays honest
            report["hyperparams"]["oom_backoff_batch_size"] = used_hp.batch_size
            report["hyperparams"]["oom_backoff_eval_batch_size"] = used_hp.eval_batch_size
            out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        logger.info(format_result_line(dataset, report))

        if spec.model_type == "M3" and spec.include_payment_format:
            run_m4_frontier(
                spec, report, split_dir, out_dir, fallback_reports_dir, scratch_dir=work_dir
            )
        if on_result is not None:
            on_result(dataset, spec, report)
        reports.append(report)
    return reports


def summary_rows(dataset: str, reports: Iterable[dict]) -> list[dict]:
    """Flatten reports into rows for the final summary table / ``summary.json``."""
    rows = []
    for r in reports:
        tm = r["test_metrics"]
        rows.append(
            {
                "dataset": dataset,
                "model": r["model_name"],
                "pr_auc": tm["pr_auc"],
                "minority_f1": tm["minority_f1"],
                "recall_at_1pct_fpr": tm["recall_at_1pct_fpr"],
                "recall_at_05pct_fpr": tm["recall_at_05pct_fpr"],
                "train_seconds": r["systems"]["train_seconds"],
                "total_seconds": r["systems"]["total_seconds"],
            }
        )
    return rows


def format_summary_table(rows: Sequence[dict]) -> str:
    """Render rows as a fixed-width text table."""
    header = f"{'dataset':10s} {'model':26s} {'PR-AUC':>7s} {'F1':>7s} {'R@1%':>7s} {'R@.5%':>7s} {'total_s':>9s}"
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append(
            f"{r['dataset']:10s} {r['model']:26s} {r['pr_auc']:7.4f} {r['minority_f1']:7.4f} "
            f"{r['recall_at_1pct_fpr']:7.4f} {r['recall_at_05pct_fpr']:7.4f} "
            f"{r['total_seconds']:9.1f}"
        )
    return "\n".join(lines)
