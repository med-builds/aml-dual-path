"""PySpark Structured Streaming processor consuming Redpanda and writing SAR escalations.

Chosen over PyFlink because this VM runs Python 3.12 + OpenJDK 21: ``pyspark==4.3.0``
resolves cleanly in 2 packages with zero dependency downgrades and natively loads
``org.apache.spark:spark-sql-kafka-0-10_2.13:4.3.0``, whereas ``apache-flink`` forces
a ``pyarrow`` downgrade (27.0 -> 23.0.1) and pulls 30+ Apache Beam / Pemja transitive deps.

Pipeline (bounded ``availableNow=True`` Structured Streaming trigger):
``Redpanda (aml.transactions.raw)`` -> Spark SQL JSON parse -> ``foreachBatch``
(strictly chronological M1 Fast-Path + Redis/in-memory 1-hop state + Escalation Router
+ TreeSHAP on escalated events) -> ``SqliteSarStore`` + ``Redpanda (aml.sar.escalations)``.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyspark
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as sf
from pyspark.sql import types as st

from aml_dual_path.serving.contracts import SarCase, SarStore, TransactionEvent
from aml_dual_path.serving.fast_path import M1FastPathScorer
from aml_dual_path.serving.router import DualPathEscalationRouter
from aml_dual_path.serving.shap_explainer import M1ShapExplainer

logger = logging.getLogger(__name__)

TRANSACTION_SCHEMA = st.StructType(
    [
        st.StructField("tx_id", st.LongType(), False),
        st.StructField("timestamp_epoch", st.LongType(), False),
        st.StructField("from_bank", st.StringType(), False),
        st.StructField("from_account", st.StringType(), False),
        st.StructField("to_bank", st.StringType(), False),
        st.StructField("to_account", st.StringType(), False),
        st.StructField("amount_received", st.DoubleType(), False),
        st.StructField("receiving_currency", st.StringType(), False),
        st.StructField("amount_paid", st.DoubleType(), False),
        st.StructField("payment_currency", st.StringType(), False),
        st.StructField("payment_format", st.StringType(), False),
        st.StructField("is_laundering", st.IntegerType(), True),
        st.StructField("pattern_bucket", st.StringType(), True),
    ]
)


def build_spark_session(
    app_name: str = "aml-dual-path-spark", master: str = "local[2]"
) -> SparkSession:
    """Create a SparkSession with the matching Kafka Structured Streaming connector."""
    kafka_pkg = f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}"
    spark = (
        SparkSession.builder.master(master)
        .appName(app_name)
        .config("spark.jars.packages", kafka_pkg)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def _row_to_event(row: Any) -> TransactionEvent:
    return TransactionEvent(
        tx_id=int(row["tx_id"]),
        timestamp_epoch=int(row["timestamp_epoch"]),
        from_bank=str(row["from_bank"]),
        from_account=str(row["from_account"]),
        to_bank=str(row["to_bank"]),
        to_account=str(row["to_account"]),
        amount_received=float(row["amount_received"]),
        receiving_currency=str(row["receiving_currency"]),
        amount_paid=float(row["amount_paid"]),
        payment_currency=str(row["payment_currency"]),
        payment_format=str(row["payment_format"]),
        is_laundering=int(row["is_laundering"]) if row["is_laundering"] is not None else None,
        pattern_bucket=str(row["pattern_bucket"]) if row["pattern_bucket"] is not None else None,
    )


def _latency_percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(arr.mean()), 4),
    }


@dataclass
class SparkReplayStats:
    """Measured execution stats for a bounded PySpark Structured Streaming replay."""

    batches_processed: int = 0
    events_processed: int = 0
    escalated_count: int = 0
    sar_cases_written: int = 0
    escalations_published: int = 0
    wall_seconds: float = 0.0
    fast_path_ms: list[float] | None = None
    shap_ms: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        fp_ms = self.fast_path_ms or []
        sh_ms = self.shap_ms or []
        tput = self.events_processed / max(self.wall_seconds, 1e-6)
        fp_pct = _latency_percentiles(fp_ms)
        return {
            "batches_processed": self.batches_processed,
            "events_processed": self.events_processed,
            "escalated_count": self.escalated_count,
            "escalation_rate": round(self.escalated_count / max(self.events_processed, 1), 6),
            "sar_cases_written": self.sar_cases_written,
            "escalations_published_to_kafka": self.escalations_published,
            "wall_seconds": round(self.wall_seconds, 4),
            "throughput_tx_per_sec": round(tput, 2),
            "fast_path_latency_ms": fp_pct,
            "shap_latency_ms_on_escalated": _latency_percentiles(sh_ms),
            "meets_50ms_p95_target": fp_pct["p95"] < 50.0,
        }


def _publish_escalations_to_kafka(
    spark: SparkSession,
    bootstrap_servers: str,
    sar_topic: str,
    alerts: list[tuple[str, str]],
) -> None:
    if not alerts:
        return
    df = spark.createDataFrame(alerts, schema=["key", "value"])
    (
        df.selectExpr("CAST(key AS STRING)", "CAST(value AS STRING)")
        .write.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("topic", sar_topic)
        .save()
    )


def run_spark_redpanda_replay(
    spark: SparkSession,
    bootstrap_servers: str,
    input_topic: str,
    sar_topic: str,
    scorer: M1FastPathScorer,
    router: DualPathEscalationRouter,
    sar_store: SarStore,
    explainer: M1ShapExplainer | None = None,
    checkpoint_dir: Path | None = None,
) -> SparkReplayStats:
    """Run a bounded ``availableNow=True`` Spark Structured Streaming replay from Redpanda."""
    stats = SparkReplayStats(fast_path_ms=[], shap_ms=[])
    fp_list = stats.fast_path_ms
    sh_list = stats.shap_ms
    assert fp_list is not None and sh_list is not None

    def _foreach_batch(batch_df: DataFrame, _batch_id: int) -> None:
        rows = batch_df.orderBy("timestamp_epoch", "tx_id").collect()
        if not rows:
            return
        stats.batches_processed += 1
        alerts_to_publish: list[tuple[str, str]] = []
        for row in rows:
            ev = _row_to_event(row)
            m1_score, struct, vec, feat_ms, inf_ms = scorer.score_event_with_vector(ev)
            fp_list.append(feat_ms + inf_ms)
            escalated, reason = router.should_escalate(m1_score, struct)
            stats.events_processed += 1
            if not escalated:
                continue
            stats.escalated_count += 1
            shap_dicts: list[dict[str, float | str]] | None = None
            if explainer is not None:
                exp = explainer.explain_vector(vec, top_k=5)
                sh_list.append(exp.shap_ms)
                shap_dicts = exp.top_features_as_dicts()
            case = SarCase(
                tx_id=ev.tx_id,
                timestamp_epoch=ev.timestamp_epoch,
                from_account=ev.from_account,
                to_account=ev.to_account,
                amount_paid=float(ev.amount_paid),
                payment_format=ev.payment_format,
                m1_score=m1_score,
                m3_score=None,
                fused_score=m1_score,
                escalation_reason=reason,
                pattern_bucket=ev.pattern_bucket,
                shap_top_features=shap_dicts,
            )
            sar_store.upsert(case)
            stats.sar_cases_written += 1
            alerts_to_publish.append((ev.from_account, json.dumps(case.__dict__)))

        _publish_escalations_to_kafka(spark, bootstrap_servers, sar_topic, alerts_to_publish)
        stats.escalations_published += len(alerts_to_publish)

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", input_topic)
        .option("startingOffsets", "earliest")
        .load()
    )
    parsed = (
        raw_stream.select(
            sf.from_json(sf.col("value").cast("string"), TRANSACTION_SCHEMA).alias("tx")
        )
        .select("tx.*")
        .filter(sf.col("tx_id").isNotNull())
    )

    tmp_ckpt = tempfile.mkdtemp(prefix="aml_spark_ckpt_") if checkpoint_dir is None else None
    ckpt = str(checkpoint_dir) if checkpoint_dir is not None else str(tmp_ckpt)

    t0 = time.perf_counter()
    query = (
        parsed.writeStream.trigger(availableNow=True)
        .option("checkpointLocation", ckpt)
        .foreachBatch(_foreach_batch)
        .start()
    )
    query.awaitTermination()
    stats.wall_seconds = time.perf_counter() - t0
    return stats
