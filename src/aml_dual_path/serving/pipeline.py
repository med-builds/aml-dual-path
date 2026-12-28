"""Dual-path streaming orchestrator tying Transport -> Fast-Path M1 -> Router -> Deep-Path M3 -> SAR Store."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from aml_dual_path.serving.contracts import (
    EscalationRouter,
    EventTransport,
    FastPathDecision,
    FastPathScorer,
    SarCase,
    SarStore,
    TransactionEvent,
)
from aml_dual_path.serving.deep_path import M3MicroBatchWorker


@dataclass(frozen=True)
class StreamRunMetrics:
    """Measured end-to-end throughput, latency percentiles, and escalation statistics."""

    events_processed: int
    escalated_count: int
    escalation_rate: float
    sar_cases_written: int
    wall_seconds: float
    throughput_tx_per_sec: float
    fast_path_latency_ms: dict[str, float]
    deep_path_latency_ms: dict[str, float] | None
    illicit_total: int
    illicit_escalated: int
    illicit_escalation_capture: float | None


def _latency_percentiles(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(arr.mean()), 4),
    }


class DualPathStreamProcessor:
    """Processes a chronological stream through Fast-Path M1, Escalation Router, and Deep-Path M3."""

    def __init__(
        self,
        transport: EventTransport,
        fast_scorer: FastPathScorer,
        router: EscalationRouter,
        sar_store: SarStore,
        sar_alert_threshold: float,
        deep_worker: M3MicroBatchWorker | None = None,
        deep_micro_batch_size: int = 64,
    ) -> None:
        self.transport = transport
        self.fast_scorer = fast_scorer
        self.router = router
        self.sar_store = sar_store
        self.sar_alert_threshold = sar_alert_threshold
        self.deep_worker = deep_worker
        self.deep_micro_batch_size = deep_micro_batch_size

    def _record_sar_if_above(
        self,
        ev: TransactionEvent,
        m1_score: float,
        m3_score: float | None,
        fused_score: float,
        reason: str,
    ) -> int:
        if fused_score < self.sar_alert_threshold:
            return 0
        self.sar_store.upsert(
            SarCase(
                tx_id=ev.tx_id,
                timestamp_epoch=ev.timestamp_epoch,
                from_account=ev.from_account,
                to_account=ev.to_account,
                amount_paid=ev.amount_paid,
                payment_format=ev.payment_format,
                m1_score=m1_score,
                m3_score=m3_score,
                fused_score=fused_score,
                escalation_reason=reason,
                pattern_bucket=ev.pattern_bucket,
            )
        )
        return 1

    def _flush_deep_batch(
        self,
        pending_events: list[TransactionEvent],
        pending_m1: list[float],
        pending_reasons: list[str],
        deep_lat_ms: list[float],
        max_allowed_ts: int | None,
    ) -> int:
        if not pending_events or self.deep_worker is None:
            pending_events.clear()
            pending_m1.clear()
            pending_reasons.clear()
            return 0
        cutoff = (
            max_allowed_ts
            if max_allowed_ts is not None
            else max(e.timestamp_epoch for e in pending_events)
        )
        deep_results = self.deep_worker.score_micro_batch(
            edge_ids=np.array([e.tx_id for e in pending_events], dtype=np.int32),
            m1_scores=np.array(pending_m1, dtype=np.float64),
            max_allowed_ts=cutoff,
        )
        written = 0
        for ev, reason, dec in zip(pending_events, pending_reasons, deep_results, strict=True):
            deep_lat_ms.append(dec.deep_inference_ms)
            written += self._record_sar_if_above(
                ev, dec.m1_score, dec.m3_score, dec.fused_score, reason
            )
        pending_events.clear()
        pending_m1.clear()
        pending_reasons.clear()
        return written

    def process_consumed(
        self, max_events: int | None = None, max_allowed_ts: int | None = None
    ) -> tuple[list[FastPathDecision], StreamRunMetrics]:
        """Consume events from ``transport``, run Fast-Path + Deep-Path micro-batches, persist SARs."""
        events = self.transport.consume(max_events=max_events)
        decisions: list[FastPathDecision] = []
        fast_lat_ms: list[float] = []
        deep_lat_ms: list[float] = []
        pending_events: list[TransactionEvent] = []
        pending_m1: list[float] = []
        pending_reasons: list[str] = []
        escalated_count = sar_written = illicit_total = illicit_esc = 0

        t_wall0 = time.perf_counter()
        for ev in events:
            t_ev0 = time.perf_counter()
            m1_score, struct, feat_ms, inf_ms = self.fast_scorer.score_event(ev)
            escalate, reason = self.router.should_escalate(m1_score, struct)
            total_ms = (time.perf_counter() - t_ev0) * 1000.0
            fast_lat_ms.append(total_ms)
            decisions.append(
                FastPathDecision(
                    tx_id=ev.tx_id,
                    timestamp_epoch=ev.timestamp_epoch,
                    m1_score=m1_score,
                    escalated=escalate,
                    escalation_reason=reason,
                    feature_ms=feat_ms,
                    inference_ms=inf_ms,
                    total_ms=total_ms,
                )
            )
            illicit_total += int(ev.is_laundering == 1)
            if not escalate:
                continue
            escalated_count += 1
            illicit_esc += int(ev.is_laundering == 1)
            if self.deep_worker is None:
                sar_written += self._record_sar_if_above(ev, m1_score, None, m1_score, reason)
                continue
            pending_events.append(ev)
            pending_m1.append(m1_score)
            pending_reasons.append(reason)
            if len(pending_events) >= self.deep_micro_batch_size:
                sar_written += self._flush_deep_batch(
                    pending_events, pending_m1, pending_reasons, deep_lat_ms, max_allowed_ts
                )

        sar_written += self._flush_deep_batch(
            pending_events, pending_m1, pending_reasons, deep_lat_ms, max_allowed_ts
        )
        wall_s = max(time.perf_counter() - t_wall0, 1e-9)
        n = len(events)
        metrics = StreamRunMetrics(
            events_processed=n,
            escalated_count=escalated_count,
            escalation_rate=(escalated_count / n) if n else 0.0,
            sar_cases_written=sar_written,
            wall_seconds=round(wall_s, 4),
            throughput_tx_per_sec=round(n / wall_s, 2),
            fast_path_latency_ms=_latency_percentiles(fast_lat_ms),
            deep_path_latency_ms=_latency_percentiles(deep_lat_ms) if deep_lat_ms else None,
            illicit_total=illicit_total,
            illicit_escalated=illicit_esc,
            illicit_escalation_capture=(illicit_esc / illicit_total) if illicit_total else None,
        )
        return decisions, metrics
