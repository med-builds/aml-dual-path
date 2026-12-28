"""Self-contained Kaggle T4 entrypoint for the 10 Medium-scale Phase 3 GNN configs + M4 frontiers.

Fits the real single-T4 Kaggle envelope:
- 1x NVIDIA T4 (~15 GB usable VRAM; T4x2 does not pool memory)
- ~29 GB host RAM (zero-copy mmap CSR graphs live in ephemeral scratch, not RAM)
- ~20 GB ``/kaggle/working`` output cap (only small JSON reports are written to ``--reports-dir``;
  7.24 GB mmap graphs, ``.npy`` scores, and ``.pt`` checkpoints live in ``--scratch-dir`` and are
  cleaned up after each dataset finishes).

Every config writes its JSON immediately and ``--skip-existing`` is on by default, so a session
kill loses at most one config.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from aml_dual_path.pipeline.gnn_experiment import GnnHyperParams
from aml_dual_path.pipeline.phase3_suite import (
    format_summary_table,
    plan_jobs,
    run_suite,
    summary_rows,
)
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

logger = logging.getLogger("kaggle_medium_gnn")

# Safe single-T4 (15 GB VRAM / 29 GB RAM) defaults matching HI-Small equal-budget hyperparameters.
KAGGLE_BATCH_SIZE = 1024
KAGGLE_EVAL_BATCH_SIZE = 8192
KAGGLE_FANOUTS = (10, 5)
KAGGLE_EPOCHS = 12
KAGGLE_NEG_RATIO = 20
KAGGLE_SEED = 42

DEFAULT_KAGGLE_SLUG = "mohamedelkabli/aml-dual-path-medium"
KAGGLE_INPUT_CANDIDATES: tuple[Path, ...] = (
    Path(f"/kaggle/input/datasets/{DEFAULT_KAGGLE_SLUG}"),
    Path("/kaggle/input/aml-dual-path-medium"),
)
PINNED_EXTRA_DEPS: tuple[str, ...] = (
    "torch-geometric>=2.6.0,<2.8.0",
    "polars>=1.20.0",
    "duckdb>=1.2.0",
    "lightgbm>=4.5.0",
    "pyarrow>=18.0.0",
    "scikit-learn>=1.6.0",
    "scipy>=1.14.0",
)


def detect_data_root(explicit: Path | None, datasets: list[str]) -> Path:
    """Resolve the read-only dataset root (explicit CLI path, Kaggle mount, or local default)."""
    if explicit is not None:
        return explicit
    for cand in KAGGLE_INPUT_CANDIDATES:
        if cand.exists() and any((cand / d).exists() for d in datasets):
            return cand
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for ds in datasets:
            for match in kaggle_input.rglob(ds):
                if match.is_dir() and (match / "train.parquet").exists():
                    return match.parent
    return Path("data/processed")


def default_scratch_dir() -> Path:
    """Return an ephemeral scratch directory outside ``/kaggle/working``'s 20 GB output cap."""
    if Path("/kaggle/temp").exists():
        return Path("/kaggle/temp/aml_scratch")
    return Path("/tmp/aml_scratch")


def default_reports_dir() -> Path:
    """Return the persistent output directory for JSON reports."""
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/reports/phase3")
    return Path("reports/phase3")


def install_pinned_deps() -> None:
    """Install non-PyTorch dependencies without overwriting Kaggle's CUDA PyTorch build."""
    cmd = [sys.executable, "-m", "pip", "install", "-q", *PINNED_EXTRA_DEPS]
    logger.info("Installing pinned dependencies: %s", " ".join(PINNED_EXTRA_DEPS))
    subprocess.run(cmd, check=True)


def verify_native_toolchain() -> None:
    """Ensure ``g++`` is available to compile the C++17 temporal neighbor sampler."""
    if shutil.which("g++") is None:
        raise RuntimeError("g++ not found on PATH; required to build _temporal_sampler_core.so")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kaggle T4 runner for Medium M2/M3/M4 GNN configs.")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["HI-Medium", "LI-Medium"],
        choices=["HI-Small", "HI-Medium", "LI-Medium"],
    )
    p.add_argument("--models", nargs="+", default=["M2", "M3"], choices=["M2", "M3"])
    p.add_argument("--delta-ts", type=int, nargs="+", default=[0, 3600, 86400])
    p.add_argument(
        "--include-no-format",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include M3-NoFormat at Δt=1h (default: True, giving 10 Medium configs).",
    )
    p.add_argument("--epochs", type=int, default=KAGGLE_EPOCHS)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=KAGGLE_BATCH_SIZE)
    p.add_argument("--eval-batch-size", type=int, default=KAGGLE_EVAL_BATCH_SIZE)
    p.add_argument("--fanouts", type=int, nargs="+", default=list(KAGGLE_FANOUTS))
    p.add_argument("--neg-ratio", type=int, default=KAGGLE_NEG_RATIO)
    p.add_argument("--seed", type=int, default=KAGGLE_SEED)
    p.add_argument("--run-tag", default="")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cpu", "cuda"],
    )
    p.add_argument("--data-root", type=Path, default=None, help="Read-only dataset root.")
    p.add_argument("--scratch-dir", type=Path, default=None, help="Writable ephemeral scratch.")
    p.add_argument("--reports-dir", type=Path, default=None, help="Persistent JSON output dir.")
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip configs whose JSON report already exists (default: True).",
    )
    p.add_argument(
        "--cleanup-scratch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Delete each dataset's mmap scratch folder after finishing it (saves disk on Kaggle).",
    )
    p.add_argument(
        "--install-deps",
        action="store_true",
        help="Install pinned non-torch deps before running (for fresh Kaggle kernels).",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging()
    if args.install_deps:
        install_pinned_deps()
    verify_native_toolchain()

    data_root = detect_data_root(args.data_root, args.datasets)
    scratch_root = args.scratch_dir if args.scratch_dir is not None else default_scratch_dir()
    reports_root = args.reports_dir if args.reports_dir is not None else default_reports_dir()
    reports_root.mkdir(parents=True, exist_ok=True)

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
    jobs = plan_jobs(args.models, args.delta_ts, args.include_no_format, args.run_tag)
    hw = collect_hardware_info(device=args.device)
    logger.info(
        "Kaggle runner starting | data_root=%s scratch=%s reports=%s device=%s jobs_per_ds=%d",
        data_root,
        scratch_root,
        reports_root,
        args.device,
        len(jobs),
    )
    logger.info("Hardware provenance: %s", json.dumps(hw))

    rows: list[dict] = []
    for dataset in args.datasets:
        split_dir = data_root / dataset
        if not (split_dir / "train.parquet").exists():
            raise FileNotFoundError(
                f"Expected sanitized Parquet splits under {split_dir} (missing train.parquet)"
            )
        ds_scratch = scratch_root / dataset
        ds_reports = reports_root / dataset
        reports = run_suite(
            dataset=dataset,
            jobs=jobs,
            hp=hp,
            split_dir=split_dir,
            out_dir=ds_reports,
            skip_existing=args.skip_existing,
            fallback_reports_dir=Path("reports/phase3"),
            scratch_dir=ds_scratch,
        )
        rows.extend(summary_rows(dataset, reports))
        # Release mmap references and GPU cache before starting the next 32M dataset.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.cleanup_scratch and ds_scratch.exists():
            logger.info("[%s] Cleaning up ephemeral scratch %s", dataset, ds_scratch)
            shutil.rmtree(ds_scratch, ignore_errors=True)

    summary_path = reports_root / "suite_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("\n=== Phase 3 Medium GNN Summary ===")
    print(format_summary_table(rows))
    print(f"\nSaved JSON reports under: {reports_root}")


if __name__ == "__main__":
    main()
