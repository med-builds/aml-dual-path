"""End-to-end bounded replay: Redpanda -> PySpark Structured Streaming -> Redis/M1/SHAP -> SAR.

Publishes ``--replay-events`` chronological HI-Small test transactions into live Redpanda
(``aml.transactions.raw``), consumes them via PySpark 4.3.0 Structured Streaming
(``availableNow=True``), computes strictly causal 1-hop features (Redis-backed when
``--redis-url`` is reachable, else in-memory), scores with M1 LightGBM, attaches TreeSHAP
explanations on escalated cases, persists to SQLite SAR, publishes alerts to
``aml.sar.escalations``, and records results in ``reports/phase4/stream_processor_results.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyspark

from aml_dual_path.serving.contracts import TransactionEvent
from aml_dual_path.serving.fast_path import M1FastPathScorer, load_m1_metadata
from aml_dual_path.serving.redis_state_store import create_state_store
from aml_dual_path.serving.router import DualPathEscalationRouter, RouterConfig
from aml_dual_path.serving.sar_store import SqliteSarStore
from aml_dual_path.serving.shap_explainer import M1ShapExplainer
from aml_dual_path.serving.spark_stream import build_spark_session, run_spark_redpanda_replay
from aml_dual_path.serving.transport import RedpandaTransport
from aml_dual_path.utils.logging_utils import configure_logging
from aml_dual_path.utils.provenance import collect_hardware_info

configure_logging()
logger = logging.getLogger("phase4_spark_stream")

_EVENT_COLS = [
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded PySpark Structured Streaming replay.")
    parser.add_argument("--split-dir", type=Path, default=Path("data/processed/HI-Small"))
    parser.add_argument("--bootstrap-servers", type=str, default="localhost:19092")
    parser.add_argument("--input-topic", type=str, default="aml.transactions.raw")
    parser.add_argument("--sar-topic", type=str, default="aml.sar.escalations")
    parser.add_argument("--redis-url", type=str, default="redis://localhost:6379/0")
    parser.add_argument("--warmup-events", type=int, default=1000)
    parser.add_argument("--replay-events", type=int, default=2000)
    parser.add_argument(
        "--out-json", type=Path, default=Path("reports/phase4/stream_processor_results.json")
    )
    args = parser.parse_args()

    models_dir = args.split_dir / "models"
    meta = load_m1_metadata(models_dir / "m1_booster.meta.json")
    prefix = f"aml:spark:{int(time.time())}:"
    state_store, backend = create_state_store(
        meta.features, meta.cat_maps, redis_url=args.redis_url, key_prefix=prefix
    )
    scorer = M1FastPathScorer(
        models_dir / "m1_booster.txt",
        models_dir / "m1_booster.meta.json",
        num_threads=1,
        state_store=state_store,
    )
    val_df = (
        pl.read_parquet(args.split_dir / "val.parquet", columns=_EVENT_COLS)
        .sort("tx_id")
        .tail(args.warmup_events)
    )
    test_df = (
        pl.read_parquet(args.split_dir / "test.parquet", columns=_EVENT_COLS)
        .sort("tx_id")
        .head(args.replay_events)
    )

    t_warm0 = time.perf_counter()
    for row in val_df.iter_rows():
        scorer.warmup_event(TransactionEvent(*row))
    warmup_sec = time.perf_counter() - t_warm0

    rp = RedpandaTransport(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.input_topic,
        group_id=f"aml-spark-pub-{int(time.time())}",
        num_partitions=8,
    )
    t_pub0 = time.perf_counter()
    for row in test_df.iter_rows():
        rp.publish(TransactionEvent(*row))
    rp.flush()
    pub_sec = time.perf_counter() - t_pub0

    tau_1pct = float(np.quantile(np.load(args.split_dir / "m1_val_scores.npy"), 0.99))
    router = DualPathEscalationRouter(
        RouterConfig(policy="topk", m1_threshold=tau_1pct, sar_alert_threshold=tau_1pct)
    )
    explainer = M1ShapExplainer(scorer.booster, meta.features, best_iteration=meta.best_iteration)

    db_path = args.split_dir / "sar_queue_spark_stream.sqlite"
    db_path.unlink(missing_ok=True)
    sar_store = SqliteSarStore(db_path)

    spark = build_spark_session()
    try:
        stats = run_spark_redpanda_replay(
            spark=spark,
            bootstrap_servers=args.bootstrap_servers,
            input_topic=args.input_topic,
            sar_topic=args.sar_topic,
            scorer=scorer,
            router=router,
            sar_store=sar_store,
            explainer=explainer,
        )
    finally:
        spark.stop()

    sar_stats = sar_store.stats()
    sar_store.close()
    db_path.unlink(missing_ok=True)

    result = {
        "stream_processor": f"PySpark {pyspark.__version__} Structured Streaming (availableNow=True)",
        "why_pyspark_over_pyflink": (
            "VM runs Python 3.12 + OpenJDK 21; pyspark==4.3.0 installs in 2 packages with zero "
            "dependency downgrades and natively resolves spark-sql-kafka-0-10_2.13:4.3.0, whereas "
            "apache-flink forces a pyarrow downgrade (27.0 -> 23.0.1) and 30+ Beam/Pemja deps."
        ),
        "broker": f"Redpanda v24.2.5 ({args.bootstrap_servers})",
        "input_topic": args.input_topic,
        "sar_output_topic": args.sar_topic,
        "state_backend": backend,
        "redis_url": args.redis_url if backend == "redis" else None,
        "dataset": args.split_dir.name,
        "seed": 42,
        "hardware": collect_hardware_info(device="cpu"),
        "warmup_events": args.warmup_events,
        "warmup_seconds": round(warmup_sec, 4),
        "replayed_events": args.replay_events,
        "produce_seconds": round(pub_sec, 4),
        "produce_throughput_tx_per_sec": round(args.replay_events / max(pub_sec, 1e-6), 2),
        "spark_metrics": stats.to_dict(),
        "sar_queue_stats": sar_stats,
        "scope_note": (
            "Bounded end-to-end replay of 2,000 chronological HI-Small test transactions "
            "through live Redpanda v24.2.5 -> PySpark 4.3.0 Structured Streaming -> "
            f"{backend} 1-hop state + M1 LightGBM + TreeSHAP (on escalated cases) -> "
            "SQLite SAR + Redpanda aml.sar.escalations."
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "SPARK REPLAY OK | backend=%s events=%d esc=%d tput=%.1f tx/s fast_p95=%.3fms",
        backend,
        stats.events_processed,
        stats.escalated_count,
        result["spark_metrics"]["throughput_tx_per_sec"],
        result["spark_metrics"]["fast_path_latency_ms"]["p95"],
    )


if __name__ == "__main__":
    main()
