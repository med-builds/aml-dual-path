# Gate 4 Sign-Off Brief — Phase 4 Dual-Path Streaming Integration (CPU)

**Project:** Latency-Aware AML Detection via Dual-Path Big Data Feature Engineering & Directed Multigraph GNNs  
**Repository:** `med-builds/aml-dual-path`  
**Status:** **Phase 4 Streaming Integration Complete on CPU** (Medium 32M GNN matrix executed on free Kaggle T4, 2026-12-28 — see [`docs/gate3_signoff.md`](gate3_signoff.md) §5)  
**Machine-Readable Results:** [`reports/phase4/gate4_summary.json`](../reports/phase4/gate4_summary.json), [`reports/phase4/loadtest_results.json`](../reports/phase4/loadtest_results.json), [`reports/phase4/live_redpanda_results.json`](../reports/phase4/live_redpanda_results.json), & [`reports/phase4/concordance_7d_results.json`](../reports/phase4/concordance_7d_results.json)  
**Test / Coverage / Lint Verification:** [`reports/quality/test_coverage_report.txt`](../reports/quality/test_coverage_report.txt)

---

## 1. Architecture & SOLID Module Boundaries (`src/aml_dual_path/serving/`)

All Phase 4 streaming components are implemented under `src/aml_dual_path/serving/` with strict `Protocol`-based dependency inversion at every I/O boundary:

| Module | Responsibility | Hot-Path Complexity |
|---|---|---|
| `contracts.py` | Immutable domain dataclasses (`TransactionEvent`, `FastPathDecision`, `DeepPathDecision`, `SarCase`) and `Protocol` interfaces (`EventTransport`, `FastPathScorer`, `EscalationRouter`, `SarStore`) | — |
| `state_store.py` | `Causal1HopStateStore`: online strictly causal 1-hop sliding-window state (`1h`, `6h`, `24h`, `7d` + pair/reciprocal windows) producing M1's exact 61 features | **O(1) amortized** time/event; **O(W_7d)** space |
| `fast_path.py` | `M1FastPathScorer`: loads trained `m1_booster.txt` + `m1_booster.meta.json`, scores single events with per-event feature + inference timing | **O(T · D)** per event (`T=236` trees, `D≈6`) |
| `router.py` | `DualPathEscalationRouter`: Top-K score cascading (validation-frozen `tau_K`), zero-M1 structural motif rule trigger, hybrid gating, and calibrated log-odds fusion (`alpha_m3=0.40`) | **O(1)** time/event |
| `deep_path.py` | `M3MicroBatchWorker`: loads self-describing `m3_dt1h.pt` checkpoint (`DirectedMultiGNN` + Bayes `log_odds_shift`), samples strictly causal 2-hop neighborhoods (`cutoff = t_e + Δt`), fuses with M1 | **O(B · f1 · f2 · log deg)** sampling + **O(|E_sub| · H²)** GNN |
| `transport.py` | `InMemoryPartitionedTransport` (8 partitions keyed by `from_account`, event-time preserved) and `RedpandaTransport` (Kafka protocol on `localhost:19092`, `timestamp_ms = timestamp_epoch * 1000`) | **O(1)** publish/consume |
| `sar_store.py` | `SqliteSarStore` (indexed by descending `fused_score`) + stdlib HTTP investigation viewer (`/` HTML table, `/api/cases` & `/api/stats` JSON) | **O(log N)** upsert/query |
| `pipeline.py` | `DualPathStreamProcessor`: orchestrates `Transport → Fast-Path M1 → Router → Deep-Path M3 micro-batches → SAR Store` | Linear in stream length |
| `docker-compose.yml` | Container stack: **Redpanda** (`v24.2.5`, Kafka `19092`), **Redpanda Console** (`8080`), **Redis** (`7.4-alpine`, `6379`), **SAR Viewer** (`8090`) | — |

---

## 2. Measured Chronological Replay Load Test (`HI-Small`, CPU)

Executed via `uv run python scripts/run_phase4_loadtest.py --warmup-events 5000 --replay-events 10000` on `Intel(R) Xeon(R) CPU @ 2.00GHz` (4 vCPUs, 15.64 GB RAM, CPU-only, `seed=42`), using real trained HI-Small models (`m1_booster.txt`, `m3_dt1h.pt`), `5,000` validation-tail warmup events, `10,000` chronological test events partitioned across 8 partitions by `from_account` (`in_memory_partitioned_8p`; live Redpanda broker adapter ready via `--bootstrap-servers localhost:19092`), and validation-frozen thresholds (`tau_1pct = 0.005135`, `tau_5pct = 0.000958`):

| Routing Policy | Deep Path M3 | Escalated (Actual Rate) | Illicit Capture (16 illicit) | SAR Cases Written | Fast-Path p50 | **Fast-Path p95** | Fast-Path p99 | Target `< 50 ms` | Deep-Path p95 (per event) | Sustained Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`topk_1pct_dual_path`** | **Yes (`m3_dt1h`, bs=64)** | 502 (**5.02%**) | **68.8%** (11/16) | **110** *(78% FP drop)* | 0.271 ms | **0.483 ms** | 0.662 ms | **PASS (104× margin)** | **0.609 ms** | **2,185.7 tx/s** |
| `topk_5pct_fast_router` | Fast router only | 1,463 (14.63%) | **93.8%** (15/16) | 502 | 0.217 ms | **0.492 ms** | 0.743 ms | **PASS (102× margin)** | — | 1,308.6 tx/s |
| `structural_rule_trigger` | Fast router only | 3,028 (30.28%) | 50.0% (8/16) | 109 | 0.194 ms | **0.338 ms** | 0.616 ms | **PASS (148× margin)** | — | 2,758.3 tx/s |
| `hybrid_1pct_plus_structural` | Fast router only | 3,421 (34.21%) | 87.5% (14/16) | 502 | 0.201 ms | **0.357 ms** | 0.540 ms | **PASS (140× margin)** | — | 1,418.6 tx/s |

*All exact p50/p95/p99/mean/wall-seconds for all 4 policies are recorded in `reports/phase4/gate4_summary.json`.*

### 2.1 Deep-Path M3 Micro-Batch Frontier (`502` Escalated Transactions, CPU)

| Micro-Batch Size | Batches | Batch p50 | **Batch p95** | Per-Event p50 | **Per-Event p95** | Deep Throughput |
|---:|---:|---:|---:|---:|---:|---:|
| `16` | 32 | 8.045 ms | 12.183 ms | 0.497 ms | 0.782 ms | 1,860.3 tx/s |
| **`64`** *(default)* | 8 | 11.779 ms | **12.611 ms** | 0.181 ms | **0.212 ms** | **5,267.6 tx/s** |
| `256` | 2 | 29.273 ms | 29.965 ms | 0.107 ms | 0.118 ms | 8,565.5 tx/s |

### 2.2 Online-vs-Batch M1 Parity & Key Operational Takeaways
1. **Online-vs-Batch M1 Parity (`tx_id`-aligned):** Warming `Causal1HopStateStore` on the trailing `5,000` validation events (< full 7-day history) and scoring `10,000` chronological test events yields **Spearman rank correlation `0.6459`** and **`MAE = 0.003033`** against the full-history batch `m1_test_scores.npy` (full 7-day warmup closes the remaining cold-start tail).
2. **Sub-millisecond Fast Path:** End-to-end online Fast-Path latency (strictly causal 1-hop state update + 61-feature extraction + 236-tree LightGBM inference + routing) achieves **`p95 = 0.338–0.492 ms`** and **`p99 = 0.540–0.743 ms`** on a single CPU thread — more than **100×–148× below** the `< 50 ms` design constraint.
3. **Deep-Path M3 False-Positive Compression & Micro-Batch Scaling:** Under `topk_1pct_dual_path`, routing `502` escalated transactions into `M3MicroBatchWorker` (`Δt=1h`, `alpha_m3=0.40`, `micro_batch_size=64`) compresses raw Fast-Path alerts from `502` down to **`110` fused SAR cases** (`78%` alert reduction) persisted in SQLite and browsable via the HTTP investigation viewer (`http://localhost:8090`). Increasing micro-batch size from `16 → 64 → 256` cuts per-event GNN p95 latency by **6.6×** (`0.782 → 0.212 → 0.118 ms`) and lifts deep-path throughput by **4.6×** (`1,860 → 8,566 tx/s`).
4. **Honest Transport Scope (In-Memory vs. Live Redpanda):** The 10,000-event 4-policy sweep above ran over `InMemoryPartitionedTransport` (`in_memory_partitioned_8p`), while live broker validation ran separately against a real Redpanda `v24.2.5` container (§2.3 below). The two transports are reported in separate JSON files (`reports/phase4/gate4_summary.json` vs. `reports/phase4/live_redpanda_results.json`) and never conflated.

### 2.3 Live Redpanda Broker Replay (`localhost:19092`, Redpanda `v24.2.5`)

Executed against a live Docker container (`docker.redpanda.com/redpandadata/redpanda:v24.2.5`, 8-partition topic `aml.transactions.raw`, `from_account` partition key, `timestamp_ms = timestamp_epoch * 1000` event-time preserved) via [`scripts/run_phase4_live_redpanda.py`](../scripts/run_phase4_live_redpanda.py) (`reports/phase4/live_redpanda_results.json`, `HI-Small`, `5,000` warmup events, `2,000` chronological test events, `topk_1pct_dual_path`, `m3_dt1h` micro-batch `64`):

| Metric (Live Redpanda `v24.2.5`, `localhost:19092`) | Measured Value |
|---|---|
| Partition distribution across 8 partitions | `[332, 242, 221, 283, 212, 230, 255, 225]` (`sum = 2,000`) |
| Produce throughput (`2,000` events, `0.6086 s`) | **`3,285.99 tx/s`** |
| Consume + full dual-path wall time (`2,000` events) | **`1.3492 s`** (`0.9225 s` processing, **`2,168.01 tx/s`**) |
| Fast-Path latency (`p50` / **`p95`** / `p99` / `mean`) | `0.231 ms` / **`0.636 ms`** / `0.768 ms` / `0.285 ms` (**PASS**, **78.6×** below `< 50 ms`) |
| Deep-Path M3 latency (`p50` / **`p95`** / `p99` / `mean`, per event) | `0.498 ms` / **`0.498 ms`** / `0.498 ms` / `0.421 ms` |
| Escalated → Fused SAR cases persisted in SQLite | `111` escalated (`5.55%`) → **`25` SAR cases** (`77.5%` FP compression; `25/25` deep-enriched) |

### 2.4 Full 7-Day-Window Online-vs-Batch M1 Concordance (`HI-Small`)

Warming `Causal1HopStateStore` across the full 7-day pre-test window (`3,210,141` events from `train.parquet` + `val.parquet`, `ts >= test_min_ts - 604800`, `409.74 s` warmup at `7,835 events/s`) and scoring the first `10,000` chronological `test.parquet` events against batch `m1_test_scores.npy` ([`scripts/run_phase4_7d_concordance.py`](../scripts/run_phase4_7d_concordance.py), [`reports/phase4/concordance_7d_results.json`](../reports/phase4/concordance_7d_results.json)):

| Metric (`10,000` `tx_id`-aligned test events) | `5,000`-Event Warmup | **Full 7-Day (`3.21M`-Event) Warmup** | Improvement |
|---|---:|---:|---|
| Spearman rank correlation | `0.6459` | **`0.8666`** | **+0.2207** |
| Pearson correlation | — | **`0.8098`** | — |
| Mean Absolute Error (`MAE`) | `0.003033` | **`0.000700`** | **4.3× lower** |
| `p95` absolute score difference | — | **`0.000750`** | — |
| Top-1% (`val tau_1pct`) batch-alert capture / Jaccard | — | **`88 / 92` (`95.7%`)** / `0.4513` (`191` online) | — |
| Top-5% (`val tau_5pct`) batch-alert capture / Jaccard | — | **`600 / 640` (`93.8%`)** / `0.7051` (`811` online) | — |

*Residual discrepancy:* The remaining gap from `1.000` reflects bounded 7-day streaming memory (`Causal1HopStateStore`) vs. unbounded all-time prior-history counters (`train + val` spans `7.68` days) in the offline C++ batch engine. Crucially, the online scorer captures **`95.7%`** of batch top-1% alerts (`88/92`) and **`93.8%`** of batch top-5% alerts (`600/640`) with `MAE = 0.000700` and `p95 |Δscore| = 0.000750`.

---

## 3. Code Quality & Remaining Complexity Hotspots

- **Lint & Format:** `uv run ruff check .` and `uv run ruff format --check .` pass with 0 warnings/errors.
- **Tests & Coverage:** 60 tests passed, 1 deselected, 94% coverage — all unit, invariant, serving, Kaggle-runner, equal-budget, and regression-pin tests pass (`reports/quality/test_coverage_report.txt`).
- **Remaining Complexity Hotspots:**
  1. `src/aml_dual_path/models/m4_escalation.py` (~340 lines) and `src/aml_dual_path/models/gnn_trainer.py` (~380 lines): candidate for future splitting of training loop vs. evaluation/calibration if extended further.
  2. `src/aml_dual_path/models/m0_baseline.py` (47% test coverage): Phase 1 baseline script-oriented module; covered indirectly via Gate 1 artifacts rather than unit tests.
  3. Online-vs-batch M1 state store (`Causal1HopStateStore`): Python `deque` per account handles `>2,400 tx/s` single-threaded on CPU; for >50k tx/s production scale, porting the sliding-window eviction to Redis/Flink or C++ bindings is the natural next step. Flink-vs-Spark choice is explicitly deferred future work: neither is implemented in the measured path, which is the Python state store plus Redpanda replay above.
