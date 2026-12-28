"""Ready-to-run Kaggle T4 script to measure real GPU peak VRAM on HI-Medium (1 epoch).

Requires a CUDA GPU (e.g. free Kaggle T4 x1, 15 GB VRAM) and the rebuilt HI-Medium
multigraph_mmap directory. Resets ``torch.cuda.reset_peak_memory_stats()`` before the
epoch and records ``torch.cuda.max_memory_allocated()`` and ``max_memory_reserved()``
into ``reports/phase3/HI-Medium/vram_probe_t4.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from aml_dual_path.graph.mmap_store import load_multigraph_mmap_with_meta
from aml_dual_path.models.gnn_trainer import train_and_evaluate_gnn


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure 1-epoch HI-Medium GPU VRAM on Kaggle T4.")
    parser.add_argument(
        "--split-dir", type=Path, default=Path("/kaggle/working/processed/HI-Medium")
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("/kaggle/working/reports/phase3/HI-Medium/vram_probe_t4.json"),
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for measure_medium_vram.py (run on free Kaggle T4 x1)."
        )

    t0 = time.perf_counter()
    graph, meta = load_multigraph_mmap_with_meta(args.split_dir / "multigraph_mmap")
    report = train_and_evaluate_gnn(
        graph=graph,
        meta=meta,
        model_type="M3",
        delta_t_seconds=3600,
        epochs=1,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        hidden_dim=64,
        fanouts=(10, 5),
        neg_ratio=20,
        seed=42,
        device="cuda",
    )
    out = {
        "dataset": "HI-Medium",
        "model_name": report["model_name"],
        "epochs_probed": 1,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gpu_name": torch.cuda.get_device_name(0),
        "peak_vram_mb": report["systems"]["peak_vram_mb"],
        "peak_vram_reserved_mb": report["systems"]["peak_vram_reserved_mb"],
        "peak_rss_mb": report["systems"]["peak_rss_mb"],
        "train_seconds": report["systems"]["train_seconds"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
