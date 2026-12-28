"""Domain dataclasses and Protocol interfaces for the Phase 4 dual-path streaming pipeline.

Dependency inversion: producers, scorers, routers, deep-path workers, and SAR stores depend
only on these immutable contracts and Protocols, never on concrete transports or databases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class TransactionEvent:
    """One chronological payment event ingested from the stream (partitioned by ``from_account``)."""

    tx_id: int
    timestamp_epoch: int
    from_bank: int
    from_account: str
    to_bank: int
    to_account: str
    amount_received: float
    receiving_currency: str
    amount_paid: float
    payment_currency: str
    payment_format: str
    is_laundering: int | None = None
    pattern_bucket: str | None = None


@dataclass(frozen=True)
class FastPathDecision:
    """Output of the sub-50ms Fast-Path M1 scorer for a single transaction."""

    tx_id: int
    timestamp_epoch: int
    m1_score: float
    escalated: bool
    escalation_reason: str
    feature_ms: float
    inference_ms: float
    total_ms: float


@dataclass(frozen=True)
class DeepPathDecision:
    """Output of the Deep-Path M3 micro-batch worker and M1+M3 log-odds fusion."""

    tx_id: int
    m1_score: float
    m3_score: float
    fused_score: float
    delta_t_seconds: int
    deep_inference_ms: float


@dataclass(frozen=True)
class SarCase:
    """Suspicious Activity Report (SAR) alert persisted in the analyst investigation queue."""

    tx_id: int
    timestamp_epoch: int
    from_account: str
    to_account: str
    amount_paid: float
    payment_format: str
    m1_score: float
    m3_score: float | None
    fused_score: float
    escalation_reason: str
    status: str = "OPEN"
    pattern_bucket: str | None = None
    shap_top_features: list[dict[str, float | str]] | None = None


class FeatureStateStore(Protocol):
    """Causal 1-hop sliding-window feature state boundary (in-memory or Redis-backed)."""

    @property
    def events_seen(self) -> int:
        """Total events committed into state so far."""

    def extract_and_update(self, event: TransactionEvent) -> tuple[object, dict[str, float]]:
        """Extract strictly causal feature vector and structural dict, then commit ``event``."""


class EventTransport(Protocol):
    """Streaming broker boundary (implemented by Redpanda/Kafka and in-memory partitioned replay)."""

    def publish(self, event: TransactionEvent) -> int:
        """Publish one event partitioned by ``from_account``; return assigned partition id."""

    def consume(self, max_events: int | None = None) -> list[TransactionEvent]:
        """Consume up to ``max_events`` events preserving per-partition chronological order."""


class FastPathScorer(Protocol):
    """Online Fast-Path transaction scorer boundary."""

    def score_event(self, event: TransactionEvent) -> tuple[float, dict[str, float], float, float]:
        """Return ``(m1_score, structural_features, feature_ms, inference_ms)``."""


class EscalationRouter(Protocol):
    """Routing policy deciding whether an event is escalated to the Deep-Path GNN."""

    def should_escalate(
        self, m1_score: float, struct_features: dict[str, float]
    ) -> tuple[bool, str]:
        """Return ``(escalate, reason)``."""


class SarStore(Protocol):
    """Persistence boundary for the SAR analyst investigation queue."""

    def upsert(self, case: SarCase) -> None:
        """Insert or update a SAR case keyed by ``tx_id``."""

    def list_cases(self, limit: int = 50, min_score: float = 0.0) -> list[SarCase]:
        """Return highest-priority SAR cases ordered by ``fused_score`` descending."""

    def stats(self) -> dict[str, object]:
        """Return queue counts and score percentiles."""
