"""Train HI-Small M3 with PNA backbone (dt=1h, eq12 budget, seed=42) and compare vs. GINE.

Supports ``--phase train`` and ``--phase eval`` so 12-epoch CPU training (~6-7 min) and
100% full chronological val+test evaluation (~4-5 min) each stay comfortably under the
10-minute per-command wall-clock cap without altering eq12 experiment semantics.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from aml_dual_path.eval.metrics import (
    compute_aml_metrics,
    compute_typology_recall,
    find_best_f1_threshold,
    find_threshold_at_fpr,
)
from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.graph.sampler import sample_temporal_khop_batch
from aml_dual_path.models.gnn_models import DirectedMultiGNN
from aml_dual_path.models.gnn_trainer import (
    _measure_single_event_latency,
    _read_vram_stats,
    _reset_vram_stats,
    _save_gnn_checkpoint,
    score_edges_chronologically,
)
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info
from aml_dual_path.utils.seeding import seed_everything

configure_logging()
logger = logging.getLogger("pna_experiment")


def _train_phase(split_dir: Path, epochs: int, neg_ratio: int, seed: int) -> None:
    rng = seed_everything(seed)
    _reset_vram_stats("cpu")
    graph, meta = build_multigraph_from_parquet_dir(split_dir, include_payment_format=True)

    model = DirectedMultiGNN(
        edge_in_dim=graph.edge_feat_dim, hidden_dim=64, num_layers=2, dropout=0.1, backbone="pna"
    )
    train_eids = meta["train_edge_ids"]
    val_eids = meta["val_edge_ids"]
    train_max_ts, val_max_ts = int(meta["train_max_ts"]), int(meta["val_max_ts"])

    train_pos = train_eids[graph.labels[train_eids] == 1]
    train_neg = train_eids[graph.labels[train_eids] == 0]
    val_pos = val_eids[graph.labels[val_eids] == 1]
    val_neg = val_eids[graph.labels[val_eids] == 0]
    val_mon_neg = rng.choice(val_neg, size=min(len(val_neg), 50000), replace=False)
    val_mon_eids = np.sort(np.concatenate([val_pos, val_mon_neg])).astype(np.int32)
    y_val_mon = graph.labels[val_mon_eids]

    batch_size, pos_weight, fanouts = 1024, 0.5, (10, 5)
    n_neg_sample = min(len(train_neg), max(len(train_pos) * neg_ratio, batch_size))
    true_neg_per_pos = max(len(train_neg), 1) / max(len(train_pos), 1)
    sampled_neg_per_pos = max(n_neg_sample, 1) / max(len(train_pos), 1)
    log_odds_shift = float(np.log(max(pos_weight * (true_neg_per_pos / sampled_neg_per_pos), 1e-9)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    best_val_ap, best_epoch = -1.0, 0
    best_state = copy.deepcopy(model.state_dict())
    epoch_history: list[dict] = []
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        sampled_neg = rng.choice(train_neg, size=n_neg_sample, replace=False)
        epoch_eids = np.sort(np.concatenate([train_pos, sampled_neg])).astype(np.int32)
        batches = [epoch_eids[i : i + batch_size] for i in range(0, len(epoch_eids), batch_size)]
        total_loss = 0.0
        for b_idx in rng.permutation(len(batches)):
            sub = sample_temporal_khop_batch(
                graph=graph,
                target_edge_ids=batches[b_idx],
                delta_t_seconds=3600,
                fanouts=fanouts,
                max_allowed_ts=train_max_ts,
                include_reverse=True,
            )
            t_batch = sub.to_torch(graph, device="cpu")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(t_batch), t_batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        mon_scores, _, _ = score_edges_chronologically(
            model=model,
            graph=graph,
            edge_ids=val_mon_eids,
            delta_t_seconds=3600,
            fanouts=fanouts,
            max_allowed_ts=val_max_ts,
            include_reverse=True,
            eval_batch_size=8192,
            device="cpu",
            log_odds_shift=log_odds_shift,
        )
        from sklearn.metrics import average_precision_score

        val_ap = float(average_precision_score(y_val_mon, mon_scores))
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(total_loss / len(batches), 5),
                "val_mon_ap": round(val_ap, 4),
            }
        )
        if val_ap > best_val_ap:
            best_val_ap, best_epoch = val_ap, epoch
            best_state = copy.deepcopy(model.state_dict())
        logger.info(
            "PNA epoch %d/%d | loss=%.4f val_mon_ap=%.4f",
            epoch,
            epochs,
            total_loss / len(batches),
            val_ap,
        )

    train_seconds = time.perf_counter() - t0
    model.load_state_dict(best_state)
    ckpt_path = split_dir / "models" / "m3_pna_dt1h_eq12.pt"
    _save_gnn_checkpoint(
        ckpt_path=ckpt_path,
        model=model,
        metadata={
            "model_type": "M3_PNA",
            "model_name": "M3-PNA-MultiGNN-dt1h",
            "edge_in_dim": graph.edge_feat_dim,
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.1,
            "delta_t_seconds": 3600,
            "log_odds_shift": log_odds_shift,
        },
    )
    state_path = split_dir / "models" / "m3_pna_dt1h_eq12_train_state.json"
    state_path.write_text(
        json.dumps(
            {
                "epochs": epochs,
                "best_epoch": best_epoch,
                "neg_ratio": neg_ratio,
                "seed": seed,
                "train_seconds": round(train_seconds, 2),
                "log_odds_shift": log_odds_shift,
                "epoch_history": epoch_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info(
        "PNA train phase saved -> %s (%.1fs, best_ep=%d)", ckpt_path, train_seconds, best_epoch
    )


def _eval_phase(split_dir: Path, gine_ref_json: Path, out_json: Path) -> None:
    t0 = time.perf_counter()
    graph, meta = build_multigraph_from_parquet_dir(split_dir, include_payment_format=True)
    state = json.loads(
        (split_dir / "models" / "m3_pna_dt1h_eq12_train_state.json").read_text(encoding="utf-8")
    )
    payload = torch.load(
        split_dir / "models" / "m3_pna_dt1h_eq12.pt", map_location="cpu", weights_only=False
    )
    model = DirectedMultiGNN(
        edge_in_dim=graph.edge_feat_dim, hidden_dim=64, num_layers=2, dropout=0.1, backbone="pna"
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()

    shift = float(state["log_odds_shift"])
    val_eids, test_eids = meta["val_edge_ids"], meta["test_edge_ids"]
    val_max_ts, test_max_ts = int(meta["val_max_ts"]), int(meta["test_max_ts"])

    val_scores, _, v_chk = score_edges_chronologically(
        model=model,
        graph=graph,
        edge_ids=val_eids,
        delta_t_seconds=3600,
        fanouts=(10, 5),
        max_allowed_ts=val_max_ts,
        include_reverse=True,
        eval_batch_size=8192,
        device="cpu",
        verify_first_n_batches=5,
        log_odds_shift=shift,
    )
    y_val = graph.labels[val_eids]
    f1_th = find_best_f1_threshold(y_val, val_scores)
    fpr1_th = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.01)
    fpr05_th = find_threshold_at_fpr(y_val, val_scores, target_fpr=0.005)
    val_metrics = compute_aml_metrics(y_val, val_scores, f1_th, fpr1_th, fpr05_th)

    test_scores, test_pred_sec, t_chk = score_edges_chronologically(
        model=model,
        graph=graph,
        edge_ids=test_eids,
        delta_t_seconds=3600,
        fanouts=(10, 5),
        max_allowed_ts=test_max_ts,
        include_reverse=True,
        eval_batch_size=8192,
        device="cpu",
        verify_first_n_batches=5,
        log_odds_shift=shift,
    )
    y_test = graph.labels[test_eids]
    test_metrics = compute_aml_metrics(y_test, test_scores, f1_th, fpr1_th, fpr05_th)
    typ_f1 = compute_typology_recall(y_test, test_scores, meta["test_buckets"], f1_th)
    typ_1pct = compute_typology_recall(y_test, test_scores, meta["test_buckets"], fpr1_th)
    lat_arr = _measure_single_event_latency(
        model=model,
        graph=graph,
        test_eids=test_eids,
        delta_t_seconds=3600,
        fanouts=(10, 5),
        test_max_ts=test_max_ts,
        include_reverse=True,
        device="cpu",
    )
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    gine = json.loads(gine_ref_json.read_text(encoding="utf-8"))
    gtm = gine["test_metrics"]

    report = {
        "dataset": split_dir.name,
        "model_name": "M3-PNA-MultiGNN-dt1h",
        "model_type": "M3_PNA",
        "backbone": "PNA (mean/max/min/std + identity/amplification/attenuation scalers)",
        "include_payment_format": True,
        "delta_t_seconds": 3600,
        "seed": int(state["seed"]),
        "hardware": collect_hardware_info(device="cpu"),
        "hyperparams": {
            "epochs": int(state["epochs"]),
            "best_epoch": int(state["best_epoch"]),
            "hidden_dim": 64,
            "num_layers": 2,
            "fanouts": [10, 5],
            "batch_size": 1024,
            "neg_ratio": int(state["neg_ratio"]),
            "lr": 0.002,
            "pos_weight": 0.5,
            "seed": int(state["seed"]),
        },
        "temporal_invariant_batches_verified": int(v_chk + t_chk),
        "epoch_history": state["epoch_history"],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_typology_recall_at_f1": typ_f1,
        "test_typology_recall_at_1pct_fpr": typ_1pct,
        "systems": {
            "train_seconds": float(state["train_seconds"]),
            "eval_seconds": round(time.perf_counter() - t0, 2),
            "total_seconds": round(float(state["train_seconds"]) + (time.perf_counter() - t0), 2),
            "test_predict_seconds": round(test_pred_sec, 2),
            "single_event_latency_ms": {
                "p50": round(float(np.percentile(lat_arr, 50)), 3),
                "p95": round(float(np.percentile(lat_arr, 95)), 3),
                "p99": round(float(np.percentile(lat_arr, 99)), 3),
            },
            "peak_rss_mb": round(float(peak_rss_mb), 1),
            **_read_vram_stats("cpu"),
        },
        "gine_eq12_reference": {
            "source_json": str(gine_ref_json),
            "model_name": gine["model_name"],
            "seed": gine["seed"],
            "epochs": gine["hyperparams"]["epochs"],
            "best_epoch": gine["hyperparams"]["best_epoch"],
            "pr_auc": gtm["pr_auc"],
            "minority_f1": gtm["minority_f1"],
            "recall_at_1pct_fpr": gtm["recall_at_1pct_fpr"],
            "oracle_test_recall_at_1pct_fpr": gtm["oracle_test_recall_at_1pct_fpr"],
            "actual_fpr_at_1pct_thresh": gtm["actual_fpr_at_1pct_thresh"],
            "recall_at_05pct_fpr": gtm["recall_at_05pct_fpr"],
            "train_seconds": gine["systems"]["train_seconds"],
            "p95_ms": gine["systems"]["single_event_latency_ms"]["p95"],
        },
        "delta_pna_minus_gine": {
            "pr_auc": round(float(test_metrics["pr_auc"] - gtm["pr_auc"]), 4),
            "minority_f1": round(float(test_metrics["minority_f1"] - gtm["minority_f1"]), 4),
            "recall_at_1pct_fpr": round(
                float(test_metrics["recall_at_1pct_fpr"] - gtm["recall_at_1pct_fpr"]), 4
            ),
            "oracle_test_recall_at_1pct_fpr": round(
                float(
                    test_metrics["oracle_test_recall_at_1pct_fpr"]
                    - gtm["oracle_test_recall_at_1pct_fpr"]
                ),
                4,
            ),
        },
        "scope_note": (
            "Single-seed (seed=42) equal-budget (eq12: 12 epochs, neg_ratio=20) CPU ablation on "
            "HI-Small at delta_t=1h comparing PNA vs. GINE backbone inside DirectedMultiGNN. "
            "Medium PNA runs remain unmeasured pending GPU execution."
        ),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "PNA EVAL DONE | PR-AUC=%.4f (vs GINE %.4f, %+.4f) | F1=%.4f | R@1%%=%.4f | train=%.1fs",
        test_metrics["pr_auc"],
        gtm["pr_auc"],
        report["delta_pna_minus_gine"]["pr_auc"],
        test_metrics["minority_f1"],
        test_metrics["recall_at_1pct_fpr"],
        state["train_seconds"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train/eval HI-Small M3-PNA eq12 (dt=1h, seed=42)."
    )
    parser.add_argument("--phase", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument(
        "--gine-ref-json",
        type=Path,
        default=Path("reports/phase3_equal_budget/HI-Small/m3_dt1h_eq12_results.json"),
    )
    parser.add_argument("--out-json", type=Path, default=Path("reports/phase2/pna_results.json"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--neg-ratio", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.phase in ("train", "all"):
        _train_phase(args.split_dir, args.epochs, args.neg_ratio, args.seed)
    if args.phase in ("eval", "all"):
        _eval_phase(args.split_dir, args.gine_ref_json, args.out_json)


if __name__ == "__main__":
    main()
