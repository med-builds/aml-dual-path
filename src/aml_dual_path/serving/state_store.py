"""Online strictly causal 1-hop streaming feature state store (61 features for M1).

Maintains per-account sliding event-time windows (1h, 6h, 24h, 7d) and pair/reciprocal
windows using bounded deques. Every feature for event ``e`` at ``t_e`` is computed strictly
from prior events ``t < t_e`` (or earlier events at the same timestamp), then ``e`` is
committed into state.

Complexity (hot path ``extract_and_update``):
- Time: O(1) amortized per event — each event is appended once and evicted at most once per
  sliding window; distinct-counterpart counts are maintained incrementally via reference-counted
  dictionaries (O(1) insert/decrement).
- Space: O(W_7d) where W_7d is the number of events inside the trailing 7-day window.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from aml_dual_path.serving.contracts import TransactionEvent

WINDOW_1H = 3600
WINDOW_6H = 21600
WINDOW_24H = 86400
WINDOW_7D = 604800
WINDOWS: tuple[tuple[str, int], ...] = (
    ("1h", WINDOW_1H),
    ("6h", WINDOW_6H),
    ("24h", WINDOW_24H),
    ("7d", WINDOW_7D),
)
_EPS = 1e-6
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400
DAYS_PER_WEEK = 7


@dataclass
class _WindowBucket:
    """Sliding window tracking count, amount sum, and unique counterparties in O(1) amortized."""

    events: deque[tuple[int, float, str]] = field(default_factory=deque)
    amt_sum: float = 0.0
    counterparts: dict[str, int] = field(default_factory=dict)

    def evict_before(self, cutoff_ts: int) -> None:
        while self.events and self.events[0][0] < cutoff_ts:
            _, amt, cp = self.events.popleft()
            self.amt_sum -= amt
            rem = self.counterparts[cp] - 1
            if rem <= 0:
                del self.counterparts[cp]
            else:
                self.counterparts[cp] = rem
        if not self.events:
            self.amt_sum = 0.0

    def add(self, ts: int, amt: float, counterpart: str) -> None:
        self.events.append((ts, amt, counterpart))
        self.amt_sum += amt
        self.counterparts[counterpart] = self.counterparts.get(counterpart, 0) + 1

    @property
    def count(self) -> int:
        return len(self.events)

    @property
    def unique_count(self) -> int:
        return len(self.counterparts)


@dataclass
class _PairBucket:
    """Sliding window for directed (src -> dst) pair count and amount sum in O(1) amortized."""

    events: deque[tuple[int, float]] = field(default_factory=deque)
    amt_sum: float = 0.0

    def evict_before(self, cutoff_ts: int) -> None:
        while self.events and self.events[0][0] < cutoff_ts:
            _, amt = self.events.popleft()
            self.amt_sum -= amt
        if not self.events:
            self.amt_sum = 0.0

    def add(self, ts: int, amt: float) -> None:
        self.events.append((ts, amt))
        self.amt_sum += amt

    @property
    def count(self) -> int:
        return len(self.events)


class Causal1HopStateStore:
    """Strictly causal online 1-hop feature store aligned to M1's 61-feature schema."""

    def __init__(self, feature_names: list[str], cat_maps: dict[str, dict[str, int]]) -> None:
        self._feature_names = list(feature_names)
        self._cat_maps = cat_maps
        self._out_win: dict[str, dict[str, _WindowBucket]] = {
            w: defaultdict(_WindowBucket) for w, _ in WINDOWS
        }
        self._in_win: dict[str, dict[str, _WindowBucket]] = {
            w: defaultdict(_WindowBucket) for w, _ in WINDOWS
        }
        self._pair_24h: dict[tuple[str, str], _PairBucket] = defaultdict(_PairBucket)
        self._pair_7d: dict[tuple[str, str], _PairBucket] = defaultdict(_PairBucket)
        self._last_out_ts: dict[str, int] = {}
        self._last_in_ts: dict[str, int] = {}
        self._events_seen = 0

    @property
    def events_seen(self) -> int:
        return self._events_seen

    def _encode_cat(self, col: str, value: str) -> float:
        return float(self._cat_maps.get(col, {}).get(value, -1))

    def _evict_expired(self, ts: int, src: str, dst: str) -> None:
        """Evict expired entries from active windows before reading causal state (O(1) amortized)."""
        for wname, wsec in WINDOWS:
            cutoff = ts - wsec
            if src in self._out_win[wname]:
                self._out_win[wname][src].evict_before(cutoff)
            if dst in self._in_win[wname]:
                self._in_win[wname][dst].evict_before(cutoff)
        if src in self._in_win["24h"]:
            self._in_win["24h"][src].evict_before(ts - WINDOW_24H)
        if dst in self._out_win["24h"]:
            self._out_win["24h"][dst].evict_before(ts - WINDOW_24H)
        for key in ((src, dst), (dst, src)):
            if key in self._pair_24h:
                self._pair_24h[key].evict_before(ts - WINDOW_24H)
            if key in self._pair_7d:
                self._pair_7d[key].evict_before(ts - WINDOW_7D)

    def _base_features(self, event: TransactionEvent, src: str, dst: str) -> dict[str, float]:
        """Compute the 14 base transaction features (amounts, currencies, time, format)."""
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

    def _add_window_and_pair_features(
        self, vals: dict[str, float], ts: int, src: str, dst: str, amt_paid: float, amt_recv: float
    ) -> None:
        """Populate the 47 causal 1-hop sliding-window, recency, pass-through, and pair features."""
        for wname, _ in WINDOWS:
            ob = self._out_win[wname].get(src)
            ocnt, osum, ouniq = (ob.count, ob.amt_sum, ob.unique_count) if ob else (0, 0.0, 0)
            omean = (osum / ocnt) if ocnt > 0 else 0.0
            vals[f"sender_out_tx_cnt_{wname}"] = float(ocnt)
            vals[f"sender_out_amt_sum_{wname}"] = osum
            vals[f"sender_out_uniq_dst_{wname}"] = float(ouniq)
            vals[f"sender_amt_to_mean_ratio_{wname}"] = (
                amt_paid / (omean + 1.0) if ocnt > 0 else 1.0
            )

            ib = self._in_win[wname].get(dst)
            icnt, isum, iuniq = (ib.count, ib.amt_sum, ib.unique_count) if ib else (0, 0.0, 0)
            imean = (isum / icnt) if icnt > 0 else 0.0
            vals[f"receiver_in_tx_cnt_{wname}"] = float(icnt)
            vals[f"receiver_in_amt_sum_{wname}"] = isum
            vals[f"receiver_in_uniq_src_{wname}"] = float(iuniq)
            vals[f"receiver_amt_to_mean_ratio_{wname}"] = (
                amt_recv / (imean + 1.0) if icnt > 0 else 1.0
            )

        prev_out, prev_in = self._last_out_ts.get(src), self._last_in_ts.get(dst)
        vals["sender_sec_since_prev_out"] = float(ts - prev_out) if prev_out is not None else -1.0
        vals["receiver_sec_since_prev_in"] = float(ts - prev_in) if prev_in is not None else -1.0

        src_in24 = self._in_win["24h"].get(src)
        dst_out24 = self._out_win["24h"].get(dst)
        s_in_sum = src_in24.amt_sum if src_in24 else 0.0
        vals["sender_in_tx_cnt_24h"] = float(src_in24.count if src_in24 else 0)
        vals["sender_in_amt_sum_24h"] = s_in_sum
        vals["sender_in_out_amt_ratio_24h"] = s_in_sum / (
            vals["sender_out_amt_sum_24h"] + amt_paid + 1.0
        )
        vals["receiver_out_tx_cnt_24h"] = float(dst_out24.count if dst_out24 else 0)
        vals["receiver_out_amt_sum_24h"] = dst_out24.amt_sum if dst_out24 else 0.0

        fwd, rev = (src, dst), (dst, src)
        p24, p7d = self._pair_24h.get(fwd), self._pair_7d.get(fwd)
        r24, r7d = self._pair_24h.get(rev), self._pair_7d.get(rev)
        vals["pair_tx_cnt_24h"] = float(p24.count if p24 else 0)
        vals["pair_amt_sum_24h"] = p24.amt_sum if p24 else 0.0
        vals["pair_tx_cnt_7d"] = float(p7d.count if p7d else 0)
        vals["recip_tx_cnt_24h"] = float(r24.count if r24 else 0)
        vals["recip_amt_sum_24h"] = r24.amt_sum if r24 else 0.0
        vals["recip_tx_cnt_7d"] = float(r7d.count if r7d else 0)
        vals["has_recip_24h"] = 1.0 if (r24 and r24.count > 0) else 0.0
        vals["has_recip_7d"] = 1.0 if (r7d and r7d.count > 0) else 0.0

    def _commit_event(self, ts: int, src: str, dst: str, amt_paid: float, amt_recv: float) -> None:
        """Commit the current event into sliding windows after feature extraction."""
        for wname, _ in WINDOWS:
            self._out_win[wname][src].add(ts, amt_paid, dst)
            self._in_win[wname][dst].add(ts, amt_recv, src)
        self._pair_24h[(src, dst)].add(ts, amt_paid)
        self._pair_7d[(src, dst)].add(ts, amt_paid)
        self._last_out_ts[src] = ts
        self._last_in_ts[dst] = ts
        self._events_seen += 1

    def extract_and_update(self, event: TransactionEvent) -> tuple[np.ndarray, dict[str, float]]:
        """Compute strictly causal feature vector for ``event``, then commit ``event`` to state.

        Returns ``(feature_vector_float32, structural_trigger_features)``.
        """
        ts = event.timestamp_epoch
        src = f"{event.from_bank}:{event.from_account}"
        dst = f"{event.to_bank}:{event.to_account}"
        amt_paid, amt_recv = float(event.amount_paid), float(event.amount_received)

        self._evict_expired(ts, src, dst)
        vals = self._base_features(event, src, dst)
        self._add_window_and_pair_features(vals, ts, src, dst, amt_paid, amt_recv)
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
