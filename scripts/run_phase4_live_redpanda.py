"""Reproducible live Redpanda broker replay for Phase 4 dual-path streaming.

Requires a running Redpanda broker (e.g. ``docker compose up -d redpanda``) and
``kafka-python-ng`` installed in the environment. Produces chronological HI-Small
test events partitioned by ``from_account`` (8 partitions, event-time preserved)
into ``aml.transactions.raw``, consumes them through ``DualPathStreamProcessor``
(Fast-Path M1 -> Router -> Deep-Path M3 micro-batch -> SQLite SAR store), and
persists machine-readable JSON results.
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
from aml_dual_path.serving.transport import RedpandaTransport
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("phase4_live_redpanda")

_EVENT_COLUMNS = [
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


def run_live_redpanda_replay(
    split_dir: Path,
    bootstrap_servers: str,
    topic: str,
    num_partitions: int,
    warmup_events: int,
    replay_events: int,
    micro_batch_size: int,
    out_json: Path,
) -> dict:
    """Publish and consume chronological events through a live Redpanda broker."""
    models_dir = split_dir / "models"
    val_df = (
        pl.read_parquet(split_dir / "val.parquet", columns=_EVENT_COLUMNS)
        .sort("tx_id")
        .tail(warmup_events)
    )
    full_test = pl.read_parquet(split_dir / "test.parquet", columns=_EVENT_COLUMNS).sort("tx_id")
    max_test_ts = int(full_test["timestamp_epoch"].max())
    test_df = full_test.head(replay_events)
    tau_1pct = float(np.quantile(np.load(split_dir / "m1_val_scores.npy"), 0.99))

    scorer = M1FastPathScorer(
        models_dir / "m1_booster.txt", models_dir / "m1_booster.meta.json", num_threads=1
    )
    for row in val_df.iter_rows():
        scorer.warmup_event(TransactionEvent(*row))

    graph, _ = build_multigraph_from_parquet_dir(split_dir, include_payment_format=True)
    deep_worker = M3MicroBatchWorker(
        models_dir / "m3_dt1h.pt", graph, delta_t_seconds=3600, alpha_m3=0.40, device="cpu"
    )

    transport = RedpandaTransport(
        bootstrap_servers=bootstrap_servers,
        topic=topic,
        group_id=f"aml-live-{int(time.time())}",
        num_partitions=num_partitions,
    )
    t_pub0 = time.perf_counter()
    part_counts = [0] * num_partitions
    for row in test_df.iter_rows():
        part_counts[transport.publish(TransactionEvent(*row))] += 1
    transport.flush()
    pub_sec = time.perf_counter() - t_pub0

    db_path = split_dir / "sar_queue_live_redpanda.sqlite"
    db_path.unlink(missing_ok=True)
    store = SqliteSarStore(db_path)
    cfg = RouterConfig(
        policy="topk", m1_threshold=tau_1pct, alpha_m3=0.40, sar_alert_threshold=tau_1pct
    )
    processor = DualPathStreamProcessor(
        transport=transport,
        fast_scorer=scorer,
        router=DualPathEscalationRouter(cfg),
        sar_store=store,
        sar_alert_threshold=tau_1pct,
        deep_worker=deep_worker,
        deep_micro_batch_size=micro_batch_size,
    )
    t_con0 = time.perf_counter()
    _, metrics = processor.process_consumed(max_events=replay_events, max_allowed_ts=max_test_ts)
    end_to_end_sec = time.perf_counter() - t_con0
    sar_stats = store.stats()
    store.close()
    db_path.unlink(missing_ok=True)

    result = {
        "broker": f"Redpanda v24.2.5 ({bootstrap_servers})",
        "topic": topic,
        "num_partitions": num_partitions,
        "partition_distribution": part_counts,
        "dataset": split_dir.name,
        "seed": 42,
        "hardware": collect_hardware_info(device="cpu"),
        "warmup_events": warmup_events,
        "replayed_events": replay_events,
        "produce_seconds": round(pub_sec, 4),
        "produce_throughput_tx_per_sec": round(replay_events / pub_sec, 2),
        "consume_plus_dual_path_seconds": round(end_to_end_sec, 4),
        "metrics": asdict(metrics),
        "meets_50ms_p95_target": metrics.fast_path_latency_ms["p95"] < 50.0,
        "sar_queue_stats": sar_stats,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Live Redpanda replay written to %s", out_json)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Redpanda dual-path chronological replay.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument("--bootstrap-servers", type=str, default="localhost:19092")
    parser.add_argument("--topic", type=str, default="aml.transactions.raw")
    parser.add_argument("--num-partitions", type=int, default=8)
    parser.add_argument("--warmup-events", type=int, default=5000)
    parser.add_argument("--replay-events", type=int, default=2000)
    parser.add_argument("--micro-batch-size", type=int, default=64)
    parser.add_argument(
        "--out-json", type=Path, default=Path("reports/phase4/live_redpanda_results.json")
    )
    args = parser.parse_args()
    run_live_redpanda_replay(
        split_dir=args.split_dir,
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        num_partitions=args.num_partitions,
        warmup_events=args.warmup_events,
        replay_events=args.replay_events,
        micro_batch_size=args.micro_batch_size,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
