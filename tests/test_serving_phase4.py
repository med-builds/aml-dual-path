"""Unit and integration tests for Phase 4 dual-path streaming & serving components."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from aml_dual_path.serving.contracts import SarCase, TransactionEvent
from aml_dual_path.serving.pipeline import DualPathStreamProcessor
from aml_dual_path.serving.router import (
    DualPathEscalationRouter,
    RouterConfig,
    structural_rule_triggered,
)
from aml_dual_path.serving.sar_store import SqliteSarStore, build_sar_http_server, render_sar_html
from aml_dual_path.serving.state_store import Causal1HopStateStore
from aml_dual_path.serving.transport import InMemoryPartitionedTransport, partition_for_account


def _make_event(
    tx_id: int,
    ts: int,
    src: str = "ACC_A",
    dst: str = "ACC_B",
    from_bank: int = 1,
    to_bank: int = 2,
    amount: float = 1000.0,
    is_laundering: int = 0,
) -> TransactionEvent:
    return TransactionEvent(
        tx_id=tx_id,
        timestamp_epoch=ts,
        from_bank=from_bank,
        from_account=src,
        to_bank=to_bank,
        to_account=dst,
        amount_received=amount,
        receiving_currency="US Dollar",
        amount_paid=amount,
        payment_currency="US Dollar",
        payment_format="ACH",
        is_laundering=is_laundering,
        pattern_bucket="CYCLE" if is_laundering else "NONE",
    )


def test_causal_1hop_state_store_strict_causality_and_eviction() -> None:
    feats = [
        "sender_out_tx_cnt_1h",
        "sender_out_uniq_dst_24h",
        "has_recip_7d",
        "sender_in_tx_cnt_24h",
        "sender_in_out_amt_ratio_24h",
        "pair_tx_cnt_7d",
    ]
    store = Causal1HopStateStore(feats, cat_maps={})

    # Event 0: strictly empty history before commit.
    v0, s0 = store.extract_and_update(_make_event(0, 1000, src="A", dst="B", amount=500.0))
    assert v0[0] == 0.0 and s0["has_recip_7d"] == 0.0

    # Event 1 (2:B -> 1:A within 1h): detects reciprocal edge from Event 0 (1:A -> 2:B) and pass-through.
    v1, s1 = store.extract_and_update(
        _make_event(1, 1600, src="B", dst="A", from_bank=2, to_bank=1, amount=450.0)
    )
    assert v1[2] == 1.0  # has_recip_7d
    assert v1[3] == 1.0  # sender_in_tx_cnt_24h (B received from A)
    assert s1["has_recip_7d"] == 1.0

    # Event 2 (A -> C after 2 hours): Event 0 evicted from 1h window, still inside 24h window.
    v2, _ = store.extract_and_update(_make_event(2, 1000 + 7200, src="A", dst="C", amount=300.0))
    assert v2[0] == 0.0  # evicted from 1h
    assert v2[1] == 1.0  # 1 unique dst (B) in 24h


def test_partitioned_transport_preserves_order_and_key_affinity() -> None:
    transport = InMemoryPartitionedTransport(num_partitions=4)
    p1 = transport.publish(_make_event(1, 100, src="ACC_42"))
    p2 = transport.publish(_make_event(2, 200, src="ACC_42"))
    assert p1 == p2 == partition_for_account("ACC_42", 4)
    consumed = transport.consume()
    assert [e.tx_id for e in consumed] == [1, 2]


def test_escalation_router_policies_and_fusion() -> None:
    struct_hit = {
        "has_recip_7d": 1.0,
        "sender_in_tx_cnt_24h": 0.0,
        "sender_in_out_amt_ratio_24h": 0.0,
        "pair_tx_cnt_7d": 1.0,
        "same_bank": 0.0,
        "sender_out_uniq_dst_24h": 1.0,
        "receiver_in_uniq_src_24h": 1.0,
    }
    struct_miss = {k: 0.0 for k in struct_hit}
    struct_miss["same_bank"] = 1.0
    assert structural_rule_triggered(struct_hit) is True
    assert structural_rule_triggered(struct_miss) is False

    r_topk = DualPathEscalationRouter(RouterConfig(policy="topk", m1_threshold=0.5))
    assert r_topk.should_escalate(0.6, struct_miss) == (True, "topk_score")
    assert r_topk.should_escalate(0.1, struct_hit) == (False, "fast_path_only")

    r_hyb = DualPathEscalationRouter(RouterConfig(policy="hybrid", m1_threshold=0.5))
    assert r_hyb.should_escalate(0.1, struct_hit) == (True, "hybrid_motif")
    assert r_hyb.should_escalate(0.9, struct_hit) == (True, "hybrid_score_and_motif")

    fused = r_topk.fuse_scores([0.2], [0.8])
    assert 0.2 < float(fused[0]) < 0.8


def test_sar_store_and_http_viewer_end_to_end(tmp_path: Path) -> None:
    store = SqliteSarStore(tmp_path / "sar.sqlite")
    store.upsert(
        SarCase(
            tx_id=101,
            timestamp_epoch=1700000000,
            from_account="A1",
            to_account="B2",
            amount_paid=9999.0,
            payment_format="ACH",
            m1_score=0.72,
            m3_score=0.88,
            fused_score=0.81,
            escalation_reason="topk_score",
            pattern_bucket="CYCLE",
        )
    )
    assert store.stats()["total_cases"] == 1
    assert store.stats()["deep_path_enriched"] == 1
    assert "AML Dual-Path SAR Investigation Queue" in render_sar_html(
        store.list_cases(), store.stats()
    )

    srv = build_sar_http_server(store, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=3) as resp:
            stats = json.loads(resp.read().decode("utf-8"))
            assert stats["total_cases"] == 1
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/cases?limit=5", timeout=3
        ) as resp:
            cases = json.loads(resp.read().decode("utf-8"))
            assert cases[0]["tx_id"] == 101
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as resp:
            body = resp.read().decode("utf-8")
            assert "101" in body
    finally:
        srv.shutdown()
        store.close()


class _StubScorer:
    """Deterministic FastPathScorer stub for testing DualPathStreamProcessor."""

    def score_event(self, event: TransactionEvent) -> tuple[float, dict[str, float], float, float]:
        score = 0.9 if event.is_laundering else 0.01
        struct = {"has_recip_7d": 0.0, "same_bank": 1.0}
        return score, struct, 0.05, 0.10


def test_dual_path_stream_processor_end_to_end(tmp_path: Path) -> None:
    transport = InMemoryPartitionedTransport(num_partitions=4)
    for i in range(20):
        transport.publish(_make_event(i, 1000 + i * 10, is_laundering=1 if i % 5 == 0 else 0))

    store = SqliteSarStore(tmp_path / "proc.sqlite")
    router = DualPathEscalationRouter(RouterConfig(policy="topk", m1_threshold=0.5))
    proc = DualPathStreamProcessor(
        transport=transport,
        fast_scorer=_StubScorer(),
        router=router,
        sar_store=store,
        sar_alert_threshold=0.5,
    )
    decisions, metrics = proc.process_consumed()
    assert len(decisions) == 20
    assert metrics.events_processed == 20
    assert metrics.escalated_count == 4
    assert metrics.illicit_escalation_capture == 1.0
    assert store.stats()["total_cases"] == 4
    store.close()


def test_m1_fast_path_scorer_synthetic_booster(tmp_path: Path) -> None:
    import lightgbm as lgb
    import numpy as np

    from aml_dual_path.serving.fast_path import M1FastPathScorer

    rng = np.random.default_rng(42)
    features = [
        "amount_paid",
        "log1p_amount_paid",
        "same_bank",
        "payment_format",
        "sender_out_tx_cnt_1h",
        "has_recip_7d",
    ]
    x_train = rng.normal(size=(80, len(features))).astype(np.float32)
    y_train = (x_train[:, 0] > 0.5).astype(np.int8)
    dtrain = lgb.Dataset(x_train, label=y_train, feature_name=features)
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 5, "verbose": -1},
        dtrain,
        num_boost_round=5,
    )
    booster_path = tmp_path / "m1.txt"
    booster.save_model(str(booster_path))
    meta_path = tmp_path / "m1.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "features": features,
                "cat_maps": {"payment_format": {"ACH": 0, "Cheque": 1}},
                "best_iteration": 5,
                "f1_threshold": 0.5,
                "fpr_1pct_threshold": 0.2,
                "fpr_05pct_threshold": 0.4,
            }
        ),
        encoding="utf-8",
    )

    scorer = M1FastPathScorer(booster_path=booster_path, meta_path=meta_path, num_threads=1)
    scorer.warmup_event(_make_event(0, 1000, src="A", dst="B", amount=100.0))
    score, struct, feat_ms, inf_ms = scorer.score_event(
        _make_event(1, 1200, src="A", dst="C", amount=500.0)
    )
    assert 0.0 <= score <= 1.0
    assert feat_ms >= 0.0 and inf_ms >= 0.0
    assert "same_bank" in struct
    batch_scores = scorer.score_feature_matrix(x_train[:5])
    assert batch_scores.shape == (5,)


def test_m3_micro_batch_worker_and_deep_path_processor(tmp_path: Path) -> None:
    import numpy as np
    import polars as pl
    import torch

    from aml_dual_path.graph.multigraph import build_multigraph_from_parquet_dir
    from aml_dual_path.models.gnn_models import DirectedMultiGNN
    from aml_dual_path.serving.deep_path import M3MicroBatchWorker

    rng = np.random.default_rng(11)
    n = 90
    split_dir = tmp_path / "splits"
    split_dir.mkdir()
    labels = np.zeros(n, dtype=np.int8)
    labels[3::10] = 1
    df = pl.DataFrame(
        {
            "tx_id": np.arange(n, dtype=np.int64),
            "timestamp_epoch": np.arange(n, dtype=np.int64) * 60 + 1_700_000_000,
            "from_bank": [f"00{i % 2}" for i in range(n)],
            "to_bank": [f"00{(i + 1) % 2}" for i in range(n)],
            "from_account": [f"A{i % 10}" for i in range(n)],
            "to_account": [f"A{(i * 3 + 1) % 10}" for i in range(n)],
            "amount_received": rng.uniform(10.0, 2000.0, n),
            "receiving_currency": ["US Dollar"] * n,
            "amount_paid": rng.uniform(10.0, 2000.0, n),
            "payment_currency": ["US Dollar"] * n,
            "payment_format": ["ACH" if y else "Cheque" for y in labels],
            "is_laundering": labels,
            "pattern_bucket": ["CYCLE" if y else "NONE" for y in labels],
        }
    )
    df.slice(0, 54).write_parquet(split_dir / "train.parquet")
    df.slice(54, 18).write_parquet(split_dir / "val.parquet")
    df.slice(72, 18).write_parquet(split_dir / "test.parquet")

    graph, _ = build_multigraph_from_parquet_dir(split_dir, include_payment_format=True)
    model = DirectedMultiGNN(edge_in_dim=graph.edge_feat_dim, hidden_dim=16, num_layers=2)
    ckpt_path = tmp_path / "m3_tiny.pt"
    torch.save(
        {
            "model_type": "M3",
            "hidden_dim": 16,
            "num_layers": 2,
            "dropout": 0.1,
            "delta_t_seconds": 3600,
            "log_odds_shift": 0.5,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    worker = M3MicroBatchWorker(checkpoint_path=ckpt_path, graph=graph, fanouts=(4, 2))
    assert worker.score_micro_batch(np.array([], dtype=np.int32), np.array([]), 1_700_010_000) == []

    transport = InMemoryPartitionedTransport(num_partitions=4)
    for row in df.slice(72, 18).iter_rows():
        transport.publish(TransactionEvent(*row))
    store = SqliteSarStore(tmp_path / "deep_sar.sqlite")
    proc = DualPathStreamProcessor(
        transport=transport,
        fast_scorer=_StubScorer(),
        router=DualPathEscalationRouter(RouterConfig(policy="topk", m1_threshold=0.5)),
        sar_store=store,
        sar_alert_threshold=0.0,
        deep_worker=worker,
        deep_micro_batch_size=2,
    )
    _, metrics = proc.process_consumed(max_allowed_ts=int(df["timestamp_epoch"].max()))
    assert metrics.events_processed == 18
    assert metrics.escalated_count > 0
    assert metrics.deep_path_latency_ms is not None
    assert store.stats()["deep_path_enriched"] == metrics.escalated_count
    store.close()


def test_redpanda_transport_key_and_event_time_preservation() -> None:
    from dataclasses import asdict
    from types import SimpleNamespace

    from aml_dual_path.serving.transport import RedpandaTransport

    sent: list[dict] = []

    class _FakeProducer:
        def __init__(self) -> None:
            self.flushed = False

        def send(self, topic: str, **kwargs: object) -> None:
            sent.append({"topic": topic, **kwargs})

        def flush(self) -> None:
            self.flushed = True

    ev = _make_event(42, 1_700_000_123, src="ACC_KEY_1", dst="ACC_DST_2")
    rp = RedpandaTransport(bootstrap_servers="localhost:19092", num_partitions=8)
    fake_prod = _FakeProducer()
    rp._producer = fake_prod
    part = rp.publish(ev)
    rp.flush()

    assert fake_prod.flushed is True
    assert len(sent) == 1
    assert sent[0]["key"] == "ACC_KEY_1"
    assert sent[0]["partition"] == part == partition_for_account("ACC_KEY_1", 8)
    assert sent[0]["timestamp_ms"] == 1_700_000_123 * 1000

    rp._consumer = [SimpleNamespace(value=asdict(ev))]
    consumed = rp.consume(max_events=1)
    assert consumed == [ev]
