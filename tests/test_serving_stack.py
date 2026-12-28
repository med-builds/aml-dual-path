"""Unit & TestClient tests for FastAPI, Redis1HopStateStore, M1ShapExplainer, and Spark helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from fastapi.testclient import TestClient

from aml_dual_path.serving.api import create_app
from aml_dual_path.serving.contracts import TransactionEvent
from aml_dual_path.serving.fast_path import M1FastPathScorer
from aml_dual_path.serving.redis_state_store import Redis1HopStateStore, create_state_store
from aml_dual_path.serving.router import DualPathEscalationRouter, RouterConfig
from aml_dual_path.serving.sar_store import SqliteSarStore
from aml_dual_path.serving.shap_explainer import M1ShapExplainer
from aml_dual_path.serving.spark_stream import TRANSACTION_SCHEMA, SparkReplayStats, _row_to_event
from aml_dual_path.serving.state_store import Causal1HopStateStore

_FEATURES = [
    "amount_received",
    "amount_paid",
    "log1p_amount_received",
    "log1p_amount_paid",
    "amount_diff",
    "amount_ratio",
    "same_currency",
    "same_bank",
    "self_transfer",
    "hour_of_day",
    "day_of_week",
    "receiving_currency",
    "payment_currency",
    "payment_format",
    "sender_out_tx_cnt_1h",
    "sender_out_amt_sum_1h",
    "sender_out_uniq_dst_1h",
    "sender_out_tx_cnt_24h",
    "sender_out_amt_sum_24h",
    "sender_out_uniq_dst_24h",
    "sender_out_tx_cnt_7d",
    "receiver_in_tx_cnt_24h",
    "receiver_in_uniq_src_24h",
    "sender_sec_since_prev_out",
    "receiver_sec_since_prev_in",
    "sender_in_tx_cnt_24h",
    "sender_in_out_amt_ratio_24h",
    "pair_tx_cnt_24h",
    "pair_tx_cnt_7d",
    "recip_tx_cnt_24h",
    "has_recip_7d",
]
_CAT_MAPS = {
    "receiving_currency": {"US Dollar": 0, "Euro": 1},
    "payment_currency": {"US Dollar": 0, "Euro": 1},
    "payment_format": {"ACH": 0, "Cheque": 1},
}


class _FakeRedisPipeline:
    def __init__(self, store: _FakeRedisClient) -> None:
        self._store = store
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def zremrangebyscore(self, key: str, min_s: Any, max_s: Any) -> _FakeRedisPipeline:
        self._ops.append(("zremrangebyscore", (key, min_s, max_s), {}))
        return self

    def zrange(
        self, key: str, start: int, end: int, withscores: bool = False
    ) -> _FakeRedisPipeline:
        self._ops.append(("zrange", (key, start, end), {"withscores": withscores}))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> _FakeRedisPipeline:
        self._ops.append(("zadd", (key, mapping), {}))
        return self

    def expire(self, key: str, seconds: int) -> _FakeRedisPipeline:
        self._ops.append(("expire", (key, seconds), {}))
        return self

    def hget(self, name: str, key: str) -> _FakeRedisPipeline:
        self._ops.append(("hget", (name, key), {}))
        return self

    def hset(self, name: str, key: str, value: str) -> _FakeRedisPipeline:
        self._ops.append(("hset", (name, key, value), {}))
        return self

    def execute(self) -> list[Any]:
        return [getattr(self._store, name)(*args, **kwargs) for name, args, kwargs in self._ops]


class _FakeRedisClient:
    """Minimal in-memory Redis sorted-set + hash emulator for deterministic unit tests."""

    def __init__(self) -> None:
        self.zsets: dict[str, dict[str, float]] = {}
        self.hashes: dict[str, dict[str, str]] = {}

    def pipeline(self) -> _FakeRedisPipeline:
        return _FakeRedisPipeline(self)

    def zremrangebyscore(self, key: str, _min_s: Any, max_s: float) -> int:
        z = self.zsets.get(key, {})
        drop = [m for m, s in z.items() if s <= float(max_s)]
        for m in drop:
            del z[m]
        return len(drop)

    def zrange(self, key: str, _start: int, _end: int, withscores: bool = False) -> list[Any]:
        items = sorted(self.zsets.get(key, {}).items(), key=lambda kv: kv[1])
        return [(m.encode("utf-8"), s) for m, s in items] if withscores else [m for m, _ in items]

    def zadd(self, key: str, mapping: dict[str, float]) -> int:
        z = self.zsets.setdefault(key, {})
        for m, s in mapping.items():
            z[m] = float(s)
        return len(mapping)

    def expire(self, _key: str, _seconds: int) -> bool:
        return True

    def hget(self, name: str, key: str) -> bytes | None:
        val = self.hashes.get(name, {}).get(key)
        return val.encode("utf-8") if val is not None else None

    def hset(self, name: str, key: str, value: str) -> int:
        self.hashes.setdefault(name, {})[key] = value
        return 1


def _build_tiny_m1_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(120, len(_FEATURES))).astype(np.float32)
    y = (x[:, 1] + 0.5 * x[:, 14] > 0.3).astype(np.int32)
    ds = lgb.Dataset(x, label=y, feature_name=_FEATURES)
    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "num_leaves": 7, "seed": 42},
        ds,
        num_boost_round=10,
    )
    booster_path = tmp_path / "m1_booster.txt"
    meta_path = tmp_path / "m1_booster.meta.json"
    booster.save_model(str(booster_path))
    meta_path.write_text(
        json.dumps(
            {
                "features": _FEATURES,
                "cat_maps": _CAT_MAPS,
                "best_iteration": 10,
                "f1_threshold": 0.5,
                "fpr_1pct_threshold": 0.2,
                "fpr_05pct_threshold": 0.4,
            }
        ),
        encoding="utf-8",
    )
    return booster_path, meta_path


def _sample_events() -> list[TransactionEvent]:
    base_ts = 1_662_000_000
    return [
        TransactionEvent(
            1, base_ts, 10, "A1", 20, "B1", 100.0, "US Dollar", 100.0, "US Dollar", "ACH"
        ),
        TransactionEvent(
            2, base_ts + 600, 10, "A1", 20, "B2", 250.0, "US Dollar", 250.0, "US Dollar", "ACH"
        ),
        TransactionEvent(
            3, base_ts + 1200, 20, "B1", 10, "A1", 95.0, "US Dollar", 95.0, "US Dollar", "ACH"
        ),
        TransactionEvent(
            4,
            base_ts + 90_000,
            10,
            "A1",
            20,
            "B1",
            500.0,
            "US Dollar",
            500.0,
            "US Dollar",
            "Cheque",
        ),
    ]


def test_redis_state_store_matches_in_memory_parity_and_fallback() -> None:
    mem = Causal1HopStateStore(_FEATURES, _CAT_MAPS)
    red = Redis1HopStateStore(_FakeRedisClient(), _FEATURES, _CAT_MAPS, key_prefix="test:")

    for ev in _sample_events():
        v_mem, s_mem = mem.extract_and_update(ev)
        v_red, s_red = red.extract_and_update(ev)
        assert np.allclose(v_mem, v_red, atol=1e-5)
        for k in s_mem:
            assert s_mem[k] == s_red[k]
    assert mem.events_seen == red.events_seen == 4

    store_none, backend_none = create_state_store(_FEATURES, _CAT_MAPS, redis_url=None)
    assert backend_none == "memory" and isinstance(store_none, Causal1HopStateStore)

    store_fb, backend_fb = create_state_store(
        _FEATURES, _CAT_MAPS, redis_url="redis://127.0.0.1:1/0"
    )
    assert backend_fb == "memory_fallback" and isinstance(store_fb, Causal1HopStateStore)


def test_shap_explainer_additivity_and_topk_ordering(tmp_path: Path) -> None:
    booster_path, meta_path = _build_tiny_m1_artifacts(tmp_path)
    scorer = M1FastPathScorer(booster_path, meta_path, num_threads=1)
    explainer = M1ShapExplainer(
        scorer.booster, scorer.meta.features, best_iteration=scorer.meta.best_iteration
    )
    for ev in _sample_events():
        _, _, vec, _, _ = scorer.score_event_with_vector(ev)
        exp = explainer.explain_vector(vec, top_k=5)
        assert exp.additivity_error < 1e-4
        assert len(exp.top_features) == 5
        abs_vals = [abs(c.shap_value) for c in exp.top_features]
        assert abs_vals == sorted(abs_vals, reverse=True)


def test_fastapi_endpoints_score_health_and_sar_cases(tmp_path: Path) -> None:
    booster_path, meta_path = _build_tiny_m1_artifacts(tmp_path)
    red_store = Redis1HopStateStore(_FakeRedisClient(), _FEATURES, _CAT_MAPS)
    scorer = M1FastPathScorer(booster_path, meta_path, num_threads=1, state_store=red_store)
    router = DualPathEscalationRouter(
        RouterConfig(policy="topk", m1_threshold=0.0, sar_alert_threshold=0.0)
    )
    sar_store = SqliteSarStore(tmp_path / "sar_api.sqlite")
    explainer = M1ShapExplainer(
        scorer.booster, scorer.meta.features, best_iteration=scorer.meta.best_iteration
    )
    app = create_app(scorer, router, sar_store, explainer=explainer, state_backend="redis")
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["state_backend"] == "redis"
    assert h.json()["shap_enabled"] is True

    ev = _sample_events()[0]
    resp = client.post(
        "/score",
        json={
            "tx_id": ev.tx_id,
            "timestamp_epoch": ev.timestamp_epoch,
            "from_bank": ev.from_bank,
            "from_account": ev.from_account,
            "to_bank": ev.to_bank,
            "to_account": ev.to_account,
            "amount_received": ev.amount_received,
            "receiving_currency": ev.receiving_currency,
            "amount_paid": ev.amount_paid,
            "payment_currency": ev.payment_currency,
            "payment_format": ev.payment_format,
            "include_shap": True,
            "top_k_shap": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["escalated"] is True
    assert body["sar_case_written"] is True
    assert body["state_backend"] == "redis"
    assert len(body["shap_top_features"]) == 4

    cases_resp = client.get("/sar/cases?limit=10")
    assert cases_resp.status_code == 200
    cases = cases_resp.json()
    assert len(cases) == 1
    assert cases[0]["tx_id"] == ev.tx_id
    assert len(cases[0]["shap_top_features"]) == 4
    assert client.get("/sar/stats").json()["total_cases"] == 1
    sar_store.close()


def test_spark_stream_schema_and_stats_helpers() -> None:
    field_names = [f.name for f in TRANSACTION_SCHEMA.fields]
    assert "tx_id" in field_names and "from_account" in field_names
    row = {
        "tx_id": 7,
        "timestamp_epoch": 1_662_000_000,
        "from_bank": 10,
        "from_account": "A1",
        "to_bank": 20,
        "to_account": "B1",
        "amount_received": 50.0,
        "receiving_currency": "US Dollar",
        "amount_paid": 50.0,
        "payment_currency": "US Dollar",
        "payment_format": "ACH",
        "is_laundering": 0,
        "pattern_bucket": None,
    }
    ev = _row_to_event(row)
    assert ev.tx_id == 7 and ev.from_account == "A1"
    stats = SparkReplayStats(
        batches_processed=1,
        events_processed=10,
        escalated_count=2,
        sar_cases_written=2,
        escalations_published=2,
        wall_seconds=0.5,
        fast_path_ms=[0.3, 0.5, 0.7],
        shap_ms=[5.0, 6.0],
    ).to_dict()
    assert stats["throughput_tx_per_sec"] == 20.0
    assert stats["meets_50ms_p95_target"] is True
