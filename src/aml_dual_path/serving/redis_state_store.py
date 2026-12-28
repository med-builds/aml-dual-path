"""Redis-backed strictly causal 1-hop sliding-window state store for M1 (61 features).

Uses Redis Sorted Sets (``ZSET``) per account and directed pair (score = ``timestamp_epoch``)
with 7-day TTLs so 1h/6h/24h/7d windows are computed in 2 pipelined Redis round-trips per
event (1 pipelined read + prune, 1 pipelined write). Falls back cleanly to the in-memory
:class:`Causal1HopStateStore` when ``REDIS_URL`` is unset or Redis is unreachable.

Complexity (hot path ``extract_and_update``):
- Network: O(1) — exactly 2 pipelined Redis round-trips per event.
- Time: O(k_7d) where k_7d is the number of trailing 7-day events for the touched accounts.
- Space: O(W_7d) in Redis memory (auto-expired via TTL = 7d + 1h).
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from aml_dual_path.serving.contracts import FeatureStateStore, TransactionEvent
from aml_dual_path.serving.state_store import (
    DAYS_PER_WEEK,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    WINDOW_7D,
    WINDOW_24H,
    WINDOWS,
    Causal1HopStateStore,
)

logger = logging.getLogger(__name__)

_EPS = 1e-6
_TTL_SECONDS = WINDOW_7D + SECONDS_PER_HOUR


def _parse_window_entry(raw: bytes | str) -> tuple[float, str]:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    _, amt_str, counterpart = text.split("|", 2)
    return float(amt_str), counterpart


def _parse_pair_entry(raw: bytes | str) -> float:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    _, amt_str = text.split("|", 1)
    return float(amt_str)


def _summarize_window_entries(
    entries: list[tuple[bytes | str, float]], ts: int
) -> dict[str, tuple[int, float, int]]:
    """Aggregate (count, amt_sum, unique_counterparts) across 1h/6h/24h/7d in one pass."""
    counts = {w: 0 for w, _ in WINDOWS}
    sums = {w: 0.0 for w, _ in WINDOWS}
    uniq: dict[str, set[str]] = {w: set() for w, _ in WINDOWS}
    for member, score in entries:
        age = ts - int(score)
        if age < 0 or age > WINDOW_7D:
            continue
        amt, cp = _parse_window_entry(member)
        for wname, wsec in WINDOWS:
            if age <= wsec:
                counts[wname] += 1
                sums[wname] += amt
                uniq[wname].add(cp)
    return {w: (counts[w], sums[w], len(uniq[w])) for w, _ in WINDOWS}


def _summarize_pair_entries(
    entries: list[tuple[bytes | str, float]], ts: int
) -> tuple[int, float, int]:
    """Return ``(cnt_24h, sum_24h, cnt_7d)`` from 7-day pair sorted-set entries."""
    cnt_24h, sum_24h, cnt_7d = 0, 0.0, 0
    for member, score in entries:
        age = ts - int(score)
        if age < 0 or age > WINDOW_7D:
            continue
        cnt_7d += 1
        if age <= WINDOW_24H:
            cnt_24h += 1
            sum_24h += _parse_pair_entry(member)
    return cnt_24h, sum_24h, cnt_7d


class Redis1HopStateStore:
    """Redis-backed causal 1-hop state store matching :class:`Causal1HopStateStore`."""

    def __init__(
        self,
        client: Any,
        feature_names: list[str],
        cat_maps: dict[str, dict[str, int]],
        key_prefix: str = "aml:1hop:",
    ) -> None:
        self._redis = client
        self._feature_names = list(feature_names)
        self._cat_maps = cat_maps
        self._prefix = key_prefix
        self._events_seen = 0

    @property
    def events_seen(self) -> int:
        return self._events_seen

    def _k(self, suffix: str) -> str:
        return f"{self._prefix}{suffix}"

    def _encode_cat(self, col: str, value: str) -> float:
        return float(self._cat_maps.get(col, {}).get(value, -1))

    def _base_features(self, event: TransactionEvent, src: str, dst: str) -> dict[str, float]:
        ts = event.timestamp_epoch
        amt_paid, amt_recv = float(event.amount_paid), float(event.amount_received)
        return {
            "amount_received": amt_recv,
            "amount_paid": amt_paid,
            "log1p_amount_received": math.log1p(max(amt_recv, 0.0)),
            "log1p_amount_paid": math.log1p(max(amt_paid, 0.0)),
            "amount_diff": amt_paid - amt_recv,
            "amount_ratio": (amt_paid + _EPS) / (amt_recv + _EPS),
            "same_currency": 1.0 if event.receiving_currency == event.payment_currency else 0.0,
            "same_bank": 1.0 if event.from_bank == event.to_bank else 0.0,
            "self_transfer": 1.0 if src == dst else 0.0,
            "hour_of_day": float((ts // SECONDS_PER_HOUR) % 24),
            "day_of_week": float(((ts // SECONDS_PER_DAY) + 3) % DAYS_PER_WEEK),
            "receiving_currency": self._encode_cat("receiving_currency", event.receiving_currency),
            "payment_currency": self._encode_cat("payment_currency", event.payment_currency),
            "payment_format": self._encode_cat("payment_format", event.payment_format),
        }

    def _read_causal_state(self, ts: int, src: str, dst: str) -> list[Any]:
        cutoff_7d = ts - WINDOW_7D - 1
        keys = (
            self._k(f"out:{src}"),
            self._k(f"in:{dst}"),
            self._k(f"in:{src}"),
            self._k(f"out:{dst}"),
            self._k(f"pair:{src}:{dst}"),
            self._k(f"pair:{dst}:{src}"),
        )
        pipe = self._redis.pipeline()
        for k in keys:
            pipe.zremrangebyscore(k, "-inf", cutoff_7d)
        for k in keys:
            pipe.zrange(k, 0, -1, withscores=True)
        pipe.hget(self._k("last_out_ts"), src)
        pipe.hget(self._k("last_in_ts"), dst)
        res = pipe.execute()
        return res[len(keys) :]

    def _commit_event(self, ts: int, src: str, dst: str, amt_paid: float, amt_recv: float) -> None:
        self._events_seen += 1
        seq = self._events_seen
        k_out = self._k(f"out:{src}")
        k_in = self._k(f"in:{dst}")
        k_pair = self._k(f"pair:{src}:{dst}")
        pipe = self._redis.pipeline()
        pipe.zadd(k_out, {f"{seq}|{amt_paid:.6f}|{dst}": ts})
        pipe.expire(k_out, _TTL_SECONDS)
        pipe.zadd(k_in, {f"{seq}|{amt_recv:.6f}|{src}": ts})
        pipe.expire(k_in, _TTL_SECONDS)
        pipe.zadd(k_pair, {f"{seq}|{amt_paid:.6f}": ts})
        pipe.expire(k_pair, _TTL_SECONDS)
        pipe.hset(self._k("last_out_ts"), src, str(ts))
        pipe.hset(self._k("last_in_ts"), dst, str(ts))
        pipe.execute()

    def extract_and_update(self, event: TransactionEvent) -> tuple[np.ndarray, dict[str, float]]:
        """Extract strictly causal 61-feature vector from Redis, then commit ``event``."""
        ts = event.timestamp_epoch
        src = f"{event.from_bank}:{event.from_account}"
        dst = f"{event.to_bank}:{event.to_account}"
        amt_paid, amt_recv = float(event.amount_paid), float(event.amount_received)

        out_src, in_dst, in_src, out_dst, fwd_pair, rev_pair, prev_out_raw, prev_in_raw = (
            self._read_causal_state(ts, src, dst)
        )
        vals = self._base_features(event, src, dst)
        out_agg = _summarize_window_entries(out_src, ts)
        in_agg = _summarize_window_entries(in_dst, ts)
        for wname, _ in WINDOWS:
            ocnt, osum, ouniq = out_agg[wname]
            omean = (osum / ocnt) if ocnt > 0 else 0.0
            vals[f"sender_out_tx_cnt_{wname}"] = float(ocnt)
            vals[f"sender_out_amt_sum_{wname}"] = osum
            vals[f"sender_out_uniq_dst_{wname}"] = float(ouniq)
            vals[f"sender_amt_to_mean_ratio_{wname}"] = (
                amt_paid / (omean + 1.0) if ocnt > 0 else 1.0
            )
            icnt, isum, iuniq = in_agg[wname]
            imean = (isum / icnt) if icnt > 0 else 0.0
            vals[f"receiver_in_tx_cnt_{wname}"] = float(icnt)
            vals[f"receiver_in_amt_sum_{wname}"] = isum
            vals[f"receiver_in_uniq_src_{wname}"] = float(iuniq)
            vals[f"receiver_amt_to_mean_ratio_{wname}"] = (
                amt_recv / (imean + 1.0) if icnt > 0 else 1.0
            )

        vals["sender_sec_since_prev_out"] = (
            float(ts - int(prev_out_raw)) if prev_out_raw is not None else -1.0
        )
        vals["receiver_sec_since_prev_in"] = (
            float(ts - int(prev_in_raw)) if prev_in_raw is not None else -1.0
        )
        s_in_cnt, s_in_sum, _ = _summarize_window_entries(in_src, ts)["24h"]
        d_out_cnt, d_out_sum, _ = _summarize_window_entries(out_dst, ts)["24h"]
        vals["sender_in_tx_cnt_24h"] = float(s_in_cnt)
        vals["sender_in_amt_sum_24h"] = s_in_sum
        vals["sender_in_out_amt_ratio_24h"] = s_in_sum / (
            vals["sender_out_amt_sum_24h"] + amt_paid + 1.0
        )
        vals["receiver_out_tx_cnt_24h"] = float(d_out_cnt)
        vals["receiver_out_amt_sum_24h"] = d_out_sum

        p24_cnt, p24_sum, p7d_cnt = _summarize_pair_entries(fwd_pair, ts)
        r24_cnt, r24_sum, r7d_cnt = _summarize_pair_entries(rev_pair, ts)
        vals["pair_tx_cnt_24h"] = float(p24_cnt)
        vals["pair_amt_sum_24h"] = p24_sum
        vals["pair_tx_cnt_7d"] = float(p7d_cnt)
        vals["recip_tx_cnt_24h"] = float(r24_cnt)
        vals["recip_amt_sum_24h"] = r24_sum
        vals["recip_tx_cnt_7d"] = float(r7d_cnt)
        vals["has_recip_24h"] = 1.0 if r24_cnt > 0 else 0.0
        vals["has_recip_7d"] = 1.0 if r7d_cnt > 0 else 0.0

        self._commit_event(ts, src, dst, amt_paid, amt_recv)
        vec = np.array([vals.get(name, 0.0) for name in self._feature_names], dtype=np.float32)
        struct = {
            "same_bank": vals["same_bank"],
            "pair_tx_cnt_7d": vals["pair_tx_cnt_7d"],
            "sender_out_uniq_dst_24h": vals["sender_out_uniq_dst_24h"],
            "receiver_in_uniq_src_24h": vals["receiver_in_uniq_src_24h"],
            "sender_in_tx_cnt_24h": vals["sender_in_tx_cnt_24h"],
            "sender_in_out_amt_ratio_24h": vals["sender_in_out_amt_ratio_24h"],
            "has_recip_7d": vals["has_recip_7d"],
        }
        return vec, struct


def create_state_store(
    feature_names: list[str],
    cat_maps: dict[str, dict[str, int]],
    redis_url: str | None = None,
    key_prefix: str = "aml:1hop:",
) -> tuple[FeatureStateStore, str]:
    """Create a Redis-backed state store when ``redis_url`` is reachable, else fall back in-memory."""
    if not redis_url:
        return Causal1HopStateStore(feature_names, cat_maps), "memory"
    try:
        import redis

        client = redis.Redis.from_url(redis_url, socket_connect_timeout=1.5, socket_timeout=1.5)
        client.ping()
        return Redis1HopStateStore(client, feature_names, cat_maps, key_prefix=key_prefix), "redis"
    except Exception as exc:
        logger.warning(
            "Redis unavailable at %s (%s); falling back to in-memory state", redis_url, exc
        )
        return Causal1HopStateStore(feature_names, cat_maps), "memory_fallback"
