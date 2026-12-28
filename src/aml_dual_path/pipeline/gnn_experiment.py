"""Shared M2/M3 experiment pipeline + M4 frontier, parameterized by dataclass configs.

Every phase runner (Phase 2 CPU, Phase 3 CPU/GPU, Kaggle) is a thin CLI over these functions,
so experiment semantics live in exactly one place.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aml_dual_path.graph.multigraph import TemporalMultigraph
from aml_dual_path.models.gnn_trainer import train_and_evaluate_gnn
from aml_dual_path.models.m4_escalation import evaluate_m4_escalation_frontier
from aml_dual_path.pipeline.m4_inputs import load_split_struct_and_labels
from aml_dual_path.pipeline.naming import delta_t_label, gnn_run_slug

logger = logging.getLogger(__name__)

M4_K_BUDGETS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
M1_RESULTS_NAME = "m1_results.json"


@dataclass(frozen=True)
class GnnRunSpec:
    """Identity of one GNN configuration (what is being trained)."""

    model_type: str
    delta_t_seconds: int
    include_payment_format: bool = True
    run_tag: str = ""

    @property
    def slug(self) -> str:
        return gnn_run_slug(
            self.model_type, self.delta_t_seconds, self.include_payment_format, self.run_tag
        )

    @property
    def dt_label(self) -> str:
        return delta_t_label(self.delta_t_seconds)


@dataclass(frozen=True)
class GnnHyperParams:
    """Training/evaluation budget (how it is trained). Defaults match the Gate 2/3 runs."""

    epochs: int = 12
    hidden_dim: int = 64
    batch_size: int = 1024
    eval_batch_size: int = 8192
    fanouts: tuple[int, ...] = (10, 5)
    neg_ratio: int = 20
    seed: int = 42
    device: str = "cpu"


def run_gnn_spec(
    spec: GnnRunSpec,
    hp: GnnHyperParams,
    graph: TemporalMultigraph,
    meta: dict,
    split_dir: Path,
    out_dir: Path,
    scratch_dir: Path | None = None,
) -> dict:
    """Train + evaluate one configuration, persist scores/checkpoint/JSON, return the report.

    Scores and checkpoints go to ``scratch_dir`` (defaults to ``split_dir``); the JSON report
    goes to ``out_dir``. Separating ``split_dir`` (read-only input) from ``scratch_dir`` allows
    running directly against read-only mounts such as ``/kaggle/input``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = scratch_dir if scratch_dir is not None else split_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    slug = spec.slug
    report = train_and_evaluate_gnn(
        graph=graph,
        meta=meta,
        model_type=spec.model_type,
        delta_t_seconds=spec.delta_t_seconds,
        include_payment_format=spec.include_payment_format,
        epochs=hp.epochs,
        batch_size=hp.batch_size,
        eval_batch_size=hp.eval_batch_size,
        hidden_dim=hp.hidden_dim,
        fanouts=hp.fanouts,
        neg_ratio=hp.neg_ratio,
        seed=hp.seed,
        device=hp.device,
        save_val_scores_path=work_dir / f"{slug}_val_scores.npy",
        save_test_scores_path=work_dir / f"{slug}_test_scores.npy",
        save_checkpoint_path=work_dir / "models" / f"{slug}.pt",
    )
    (out_dir / f"{slug}_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def format_result_line(dataset: str, report: dict) -> str:
    """One-line human summary of a GNN report (headline metrics + systems)."""
    tm, sy = report["test_metrics"], report["systems"]
    return (
        f"[{dataset}] {report['model_name']} | PR-AUC={tm['pr_auc']:.4f} | "
        f"F1={tm['minority_f1']:.4f} | Rec@1%FPR={tm['recall_at_1pct_fpr']:.4f} "
        f"(oracle {tm['oracle_test_recall_at_1pct_fpr']:.4f}) | "
        f"Rec@0.5%FPR={tm['recall_at_05pct_fpr']:.4f} | "
        f"p95={sy['single_event_latency_ms']['p95']}ms | total={sy['total_seconds']}s"
    )


def run_m4_frontier(
    spec: GnnRunSpec,
    m3_report: dict,
    split_dir: Path,
    out_dir: Path,
    fallback_reports_dir: Path | None = None,
    scratch_dir: Path | None = None,
) -> dict | None:
    """Evaluate the M4 escalation frontier for an M3 run; return ``None`` if M1 scores are absent.

    M1 scores and Parquet splits are read from ``split_dir``; M3 scores are read from
    ``scratch_dir`` (defaulting to ``split_dir``). M1 latency is read from
    ``out_dir/m1_results.json`` (or ``fallback_reports_dir/<dataset>``, or ``split_dir``).
    """
    m1_val_path = split_dir / "m1_val_scores.npy"
    if not m1_val_path.exists():
        logger.warning("M1 scores missing in %s; skipping M4 frontier", split_dir)
        return None

    m1_report_path = out_dir / M1_RESULTS_NAME
    if not m1_report_path.exists() and fallback_reports_dir is not None:
        m1_report_path = fallback_reports_dir / split_dir.name / M1_RESULTS_NAME
    if not m1_report_path.exists():
        m1_report_path = split_dir / M1_RESULTS_NAME
    if m1_report_path.exists():
        m1_report = json.loads(m1_report_path.read_text(encoding="utf-8"))
        fast_p95_ms = float(m1_report["systems"]["single_event_latency_ms"]["p95"])
    else:
        fast_p95_ms = 0.168
        logger.warning(
            "m1_results.json not found for %s; using fallback fast_p95_ms=%.3f",
            split_dir.name,
            fast_p95_ms,
        )

    work_dir = scratch_dir if scratch_dir is not None else split_dir
    feat_parquet = split_dir / "features_1hop.parquet"
    y_val, _, struct_val = load_split_struct_and_labels(split_dir / "val.parquet", feat_parquet)
    y_test, buckets, struct_test = load_split_struct_and_labels(
        split_dir / "test.parquet", feat_parquet
    )
    frontier = evaluate_m4_escalation_frontier(
        y_val=y_val,
        m1_val=np.load(m1_val_path),
        m3_val=np.load(work_dir / f"{spec.slug}_val_scores.npy"),
        struct_val=struct_val,
        y_test=y_test,
        m1_test=np.load(split_dir / "m1_test_scores.npy"),
        m3_test=np.load(work_dir / f"{spec.slug}_test_scores.npy"),
        struct_test=struct_test,
        test_buckets=buckets,
        k_budgets=M4_K_BUDGETS,
        fast_latency_p95_ms=fast_p95_ms,
        deep_latency_p95_ms=float(m3_report["systems"]["single_event_latency_ms"]["p95"]),
        delta_t_label=spec.dt_label,
    )
    tag = f"_{spec.run_tag}" if spec.run_tag else ""
    (out_dir / f"m4_frontier_dt{spec.dt_label}{tag}.json").write_text(
        json.dumps(frontier, indent=2), encoding="utf-8"
    )
    return frontier
