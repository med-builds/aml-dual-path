"""Chronological stream transports: in-memory partitioned broker & Redpanda/Kafka adapter.

Both implementations partition strictly by ``from_account`` (deterministic FNV/zlib hash) and
preserve original event-time timestamps (``timestamp_epoch``) for causal replay.
"""

from __future__ import annotations

import json
import zlib
from collections import deque
from dataclasses import asdict

from aml_dual_path.serving.contracts import TransactionEvent

DEFAULT_NUM_PARTITIONS = 8


def partition_for_account(from_account: str, num_partitions: int = DEFAULT_NUM_PARTITIONS) -> int:
    """Deterministic partition assignment by ``from_account`` (stable across processes)."""
    return zlib.crc32(from_account.encode("utf-8")) % num_partitions


class InMemoryPartitionedTransport:
    """Deterministic N-partition in-memory broker preserving per-partition chronological order.

    Used for unit tests and CPU benchmarks when no external Redpanda broker is running.
    Time: O(1) publish, O(N) consume; space: O(queued events).
    """

    def __init__(self, num_partitions: int = DEFAULT_NUM_PARTITIONS) -> None:
        self.num_partitions = num_partitions
        self._partitions: list[deque[TransactionEvent]] = [deque() for _ in range(num_partitions)]
        self._global_order: deque[int] = deque()

    def publish(self, event: TransactionEvent) -> int:
        part = partition_for_account(event.from_account, self.num_partitions)
        self._partitions[part].append(event)
        self._global_order.append(part)
        return part

    def consume(self, max_events: int | None = None) -> list[TransactionEvent]:
        out: list[TransactionEvent] = []
        limit = max_events if max_events is not None else len(self._global_order)
        while self._global_order and len(out) < limit:
            part = self._global_order.popleft()
            out.append(self._partitions[part].popleft())
        return out

    def partition_counts(self) -> list[int]:
        return [len(q) for q in self._partitions]


class RedpandaTransport:
    """Kafka-protocol Redpanda transport partitioned by ``from_account`` with event-time headers.

    Requires ``kafka-python`` or ``confluent-kafka`` and a running Redpanda broker (see
    ``docker-compose.yml``). Imported lazily so CPU-only environments stay dependency-light.
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:19092",
        topic: str = "aml.transactions.raw",
        group_id: str = "aml-fast-path-consumer",
        num_partitions: int = DEFAULT_NUM_PARTITIONS,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.num_partitions = num_partitions
        self._producer = None
        self._consumer = None

    def _ensure_producer(self):
        if self._producer is None:
            from kafka import KafkaProducer  # type: ignore[import-not-found]

            self._producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                key_serializer=lambda k: k.encode("utf-8"),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
        return self._producer

    def publish(self, event: TransactionEvent) -> int:
        prod = self._ensure_producer()
        part = partition_for_account(event.from_account, self.num_partitions)
        prod.send(
            self.topic,
            key=event.from_account,
            value=asdict(event),
            partition=part,
            timestamp_ms=int(event.timestamp_epoch) * 1000,
        )
        return part

    def flush(self) -> None:
        if self._producer is not None:
            self._producer.flush()

    def consume(self, max_events: int | None = None) -> list[TransactionEvent]:
        if self._consumer is None:
            from kafka import KafkaConsumer  # type: ignore[import-not-found]

            self._consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                auto_offset_reset="earliest",
                consumer_timeout_ms=2000,
                value_deserializer=lambda b: json.loads(b.decode("utf-8")),
            )
        out: list[TransactionEvent] = []
        for msg in self._consumer:
            out.append(TransactionEvent(**msg.value))
            if max_events is not None and len(out) >= max_events:
                break
        return out
