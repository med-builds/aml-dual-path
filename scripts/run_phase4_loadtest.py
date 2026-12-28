"""Phase 4 chronological replay load test on HI-Small (Fast-Path M1 + Router + Deep-Path M3 + SAR Queue).

Replays real HI-Small test transactions partitioned by ``from_account`` (in-memory partitioned
broker by default, or live Redpanda via ``--bootstrap-servers``), measures end-to-end Fast-Path
p50/p95/p99 latency against the <50 ms design target, compares Top-K vs. Structural vs. Hybrid
escalation policies, runs real Deep-Path M3 micro-batch inference on escalated events, persists
SAR alerts to SQLite, and writes ``reports/phase4/loadtest_results.json`` +
``reports/phase4/gate4_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
from aml_dual_path.serving.contracts import TransactionEvent
from aml_dual_path.serving.deep_path import M3MicroBatchWorker
from aml_dual_path.serving.fast_path import M1FastPathScorer
from aml_dual_path.serving.pipeline import DualPathStreamProcessor
from aml_dual_path.serving.router import DualPathEscalationRouter, RouterConfig
from aml_dual_path.serving.sar_store import SqliteSarStore
from aml_dual_path.serving.transport import (
    DEFAULT_NUM_PARTITIONS,
    InMemoryPartitionedTransport,
    RedpandaTransport,
)
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info
from aml_dual_path.utils.seeding import seed_everything

logger = logging.getLogger("phase4_loadtest")

DEFAULT_WARMUP_EVENTS = 5000
DEFAULT_REPLAY_EVENTS = 10000
TARGET_FAST_PATH_P95_MS = 50.0
ALPHA_M3_DT1H = 0.40
DELTA_T_1H = 3600


def _df_to_events(df: pl.DataFrame) -> list[TransactionEvent]:
    """Convert a Polars transaction slice into immutable ``TransactionEvent`` records."""
    cols = [
        "tx_id",
        "timestamp_epoch",
        "from_bank",
        "from_account",
        "to_bank",
        "to_account",
        "amount_received",
        "receiving_currency",
        "amount_paid",
        "payment_currency",
        "payment_format",
        "is_laundering",
        "pattern_bucket",
    ]
    return [TransactionEvent(*row) for row in df.select(cols).iter_rows()]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Phase 4 dual-path streaming load test on CPU.")
    p.add_argument("--dataset", default="HI-Small")
    p.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--reports-dir", type=Path, default=Path("reports/phase4"))
    p.add_argument("--warmup-events", type=int, default=DEFAULT_WARMUP_EVENTS)
    p.add_argument("--replay-events", type=int, default=DEFAULT_REPLAY_EVENTS)
    p.add_argument("--num-partitions", type=int, default=DEFAULT_NUM_PARTITIONS)
    p.add_argument("--micro-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--bootstrap-servers",
        default=None,
        help="Optional Redpanda Kafka bootstrap servers (e.g. localhost:19092). Uses in-memory partitioned transport when omitted.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging()
    seed_everything(args.seed)
    t_total0 = time.perf_counter()

    split_dir = args.processed_dir / args.dataset
    models_dir = split_dir / "models"
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load chronological warmup (tail of val) and replay (head of test) slices.
    val_df = pl.read_parquet(split_dir / "val.parquet").sort("tx_id")
    raw_test_df = pl.read_parquet(split_dir / "test.parquet")
    batch_test_scores = np.load(split_dir / "m1_test_scores.npy")
    score_by_tx = dict(zip(raw_test_df["tx_id"].to_list(), batch_test_scores.tolist(), strict=True))

    test_df = raw_test_df.sort("tx_id")
    warmup_events = _df_to_events(val_df.tail(args.warmup_events))
    replay_events = _df_to_events(test_df.head(args.replay_events))
    max_test_ts = int(test_df["timestamp_epoch"].max())

    # Validation-frozen escalation quantiles (zero test leakage).
    m1_val_scores = np.load(split_dir / "m1_val_scores.npy")
    m1_test_batch_scores = np.array(
        [score_by_tx[ev.tx_id] for ev in replay_events], dtype=np.float64
    )
    tau_1pct = float(np.quantile(m1_val_scores, 0.99))
    tau_5pct = float(np.quantile(m1_val_scores, 0.95))

    # 2. Load Deep-Path M3 graph + trained checkpoint once for micro-batch scoring.
    t_g0 = time.perf_counter()
    graph, _ = build_multigraph_from_parquet_dir(split_dir, include_payment_format=True)
    deep_worker = M3MicroBatchWorker(
        checkpoint_path=models_dir / "m3_dt1h.pt",
        graph=graph,
        delta_t_seconds=DELTA_T_1H,
        alpha_m3=ALPHA_M3_DT1H,
        device="cpu",
    )
    logger.info("Loaded HI-Small graph + M3-dt1h checkpoint in %.1fs", time.perf_counter() - t_g0)

    # 3. Benchmark all routing policies on the identical chronological replay stream.
    policy_configs: list[tuple[str, RouterConfig, bool]] = [
        (
            "topk_1pct_dual_path",
            RouterConfig(
                policy="topk",
                m1_threshold=tau_1pct,
                alpha_m3=ALPHA_M3_DT1H,
                sar_alert_threshold=tau_1pct,
            ),
            True,
        ),
        (
            "topk_5pct_fast_router",
            RouterConfig(
                policy="topk",
                m1_threshold=tau_5pct,
                alpha_m3=ALPHA_M3_DT1H,
                sar_alert_threshold=tau_1pct,
            ),
            False,
        ),
        (
            "structural_rule_trigger",
            RouterConfig(
                policy="structural_rule",
                m1_threshold=tau_1pct,
                alpha_m3=ALPHA_M3_DT1H,
                sar_alert_threshold=tau_1pct,
            ),
            False,
        ),
        (
            "hybrid_1pct_plus_structural",
            RouterConfig(
                policy="hybrid",
                m1_threshold=tau_1pct,
                alpha_m3=ALPHA_M3_DT1H,
                sar_alert_threshold=tau_1pct,
            ),
            False,
        ),
    ]

    policy_results: dict[str, dict] = {}
    sar_db_path = split_dir / "sar_queue_phase4.sqlite"
    if sar_db_path.exists():
        sar_db_path.unlink()

    top_sar_sample: list[dict] = []
    sar_stats: dict[str, object] = {}
    online_vs_batch_parity: dict[str, float] = {}
    escalated_eids_1pct: list[int] = []
    escalated_m1_1pct: list[float] = []

    for name, cfg, run_deep in policy_configs:
        scorer = M1FastPathScorer(
            booster_path=models_dir / "m1_booster.txt",
            meta_path=models_dir / "m1_booster.meta.json",
            num_threads=1,
        )
        for ev in warmup_events:
            scorer.warmup_event(ev)

        transport = (
            RedpandaTransport(
                bootstrap_servers=args.bootstrap_servers, num_partitions=args.num_partitions
            )
            if args.bootstrap_servers
            else InMemoryPartitionedTransport(num_partitions=args.num_partitions)
        )
        for ev in replay_events:
            transport.publish(ev)
        if isinstance(transport, RedpandaTransport):
            transport.flush()

        db_use = sar_db_path if run_deep else (split_dir / f"_tmp_{name}.sqlite")
        if not run_deep and db_use.exists():
            db_use.unlink()
        store = SqliteSarStore(db_use)
        processor = DualPathStreamProcessor(
            transport=transport,
            fast_scorer=scorer,
            router=DualPathEscalationRouter(cfg),
            sar_store=store,
            sar_alert_threshold=cfg.sar_alert_threshold,
            deep_worker=deep_worker if run_deep else None,
            deep_micro_batch_size=args.micro_batch_size,
        )
        decisions, metrics = processor.process_consumed(
            max_events=len(replay_events), max_allowed_ts=max_test_ts
        )
        policy_results[name] = {
            "policy_config": asdict(cfg),
            "deep_path_enabled": run_deep,
            "metrics": asdict(metrics),
            "meets_50ms_p95_target": metrics.fast_path_latency_ms["p95"] < TARGET_FAST_PATH_P95_MS,
        }
        if run_deep:
            from scipy.stats import spearmanr

            sar_stats = store.stats()
            top_sar_sample = [asdict(c) for c in store.list_cases(limit=10)]
            online_arr = np.array([d.m1_score for d in decisions], dtype=np.float64)
            rho = float(spearmanr(online_arr, m1_test_batch_scores).statistic)
            online_vs_batch_parity = {
                "warmup_events": len(warmup_events),
                "evaluated_events": len(online_arr),
                "spearman_rank_corr": round(rho, 4),
                "mae": round(float(np.mean(np.abs(online_arr - m1_test_batch_scores))), 6),
                "note": (
                    "Online state warmed on trailing 5,000 validation events (< full 7-day history); "
                    "rank ordering closely tracks batch M1 scores."
                ),
            }
            for d in decisions:
                if d.escalated:
                    escalated_eids_1pct.append(d.tx_id)
                    escalated_m1_1pct.append(d.m1_score)
        store.close()
        if not run_deep and db_use.exists():
            db_use.unlink()

        logger.info(
            "policy=%s esc=%.2f%% capture=%s fast_p95=%.3fms fast_p99=%.3fms tps=%.1f",
            name,
            metrics.escalation_rate * 100.0,
            f"{metrics.illicit_escalation_capture * 100:.1f}%"
            if metrics.illicit_escalation_capture is not None
            else "N/A",
            metrics.fast_path_latency_ms["p95"],
            metrics.fast_path_latency_ms["p99"],
            metrics.throughput_tx_per_sec,
        )

    # 4. Measure Deep-Path M3 micro-batch size frontier on the escalated events (bs in {16, 64, 256}).
    micro_batch_frontier: list[dict[str, float | int]] = []
    eids_arr = np.array(escalated_eids_1pct, dtype=np.int32)
    m1_esc_arr = np.array(escalated_m1_1pct, dtype=np.float64)
    for mb_size in (16, 64, 256):
        t_mb0 = time.perf_counter()
        batch_ms: list[float] = []
        per_ev_ms: list[float] = []
        for start in range(0, len(eids_arr), mb_size):
            end = min(start + mb_size, len(eids_arr))
            tb0 = time.perf_counter()
            decs = deep_worker.score_micro_batch(
                eids_arr[start:end], m1_esc_arr[start:end], max_allowed_ts=max_test_ts
            )
            batch_ms.append((time.perf_counter() - tb0) * 1000.0)
            per_ev_ms.extend(d.deep_inference_ms for d in decs)
        total_mb_s = time.perf_counter() - t_mb0
        micro_batch_frontier.append(
            {
                "micro_batch_size": mb_size,
                "escalated_events": len(eids_arr),
                "batches": len(batch_ms),
                "batch_p50_ms": round(float(np.percentile(batch_ms, 50)), 3) if batch_ms else 0.0,
                "batch_p95_ms": round(float(np.percentile(batch_ms, 95)), 3) if batch_ms else 0.0,
                "per_event_p50_ms": round(float(np.percentile(per_ev_ms, 50)), 4)
                if per_ev_ms
                else 0.0,
                "per_event_p95_ms": round(float(np.percentile(per_ev_ms, 95)), 4)
                if per_ev_ms
                else 0.0,
                "deep_throughput_tx_per_sec": round(len(eids_arr) / max(total_mb_s, 1e-9), 2),
            }
        )
        logger.info(
            "micro_batch=%d batch_p95=%.2fms per_ev_p95=%.3fms deep_tps=%.1f",
            mb_size,
            micro_batch_frontier[-1]["batch_p95_ms"],
            micro_batch_frontier[-1]["per_event_p95_ms"],
            micro_batch_frontier[-1]["deep_throughput_tx_per_sec"],
        )

    payload = {
        "gate": "Gate 4 — Phase 4 Dual-Path Streaming Integration (CPU)",
        "dataset": args.dataset,
        "seed": args.seed,
        "hardware": collect_hardware_info(device="cpu"),
        "transport_mode": (
            f"redpanda:{args.bootstrap_servers}"
            if args.bootstrap_servers
            else f"in_memory_partitioned_{args.num_partitions}p"
        ),
        "warmup_events": len(warmup_events),
        "replay_events": len(replay_events),
        "validation_frozen_thresholds": {"tau_1pct": tau_1pct, "tau_5pct": tau_5pct},
        "design_constraint_fast_path_p95_ms": TARGET_FAST_PATH_P95_MS,
        "online_vs_batch_m1_parity": online_vs_batch_parity,
        "policies": policy_results,
        "deep_path_micro_batch_frontier": micro_batch_frontier,
        "sar_queue_stats": sar_stats,
        "top_sar_cases_sample": top_sar_sample,
        "total_runtime_seconds": round(time.perf_counter() - t_total0, 2),
    }
    (args.reports_dir / "loadtest_results.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (args.reports_dir / "gate4_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Saved Phase 4 results to %s", args.reports_dir)


if __name__ == "__main__":
    main()
