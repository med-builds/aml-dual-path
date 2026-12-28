# Latency-Aware Anti-Money Laundering on Financial Transaction Streams

**Dual-Path Big Data and Directed Multigraph Neural Network Architecture**  
*Executive Master in Big Data & Artificial Intelligence — Université Internationale de Rabat (UIR), 2025–2026*  
*Candidate: Mohammed EL-KABLI*

---

## Architecture

### Module map

| Package | Responsibility | Key modules |
|---|---|---|
| `data` | Leakage sanitization, chronological 60/20/20 splits, 9-bucket typology | `splits.py`, `patterns.py` |
| `features` | Strictly causal 1-hop sliding-window features (O(N), C++17 core) | `streaming_1hop.py` |
| `graph` | Temporal multigraph: ports → CSR → in-memory/mmap stores → Δt-safe sampler | `ports.py`, `multigraph.py`, `mmap_store.py`, `sampler.py` |
| `models` | M0/M1 LightGBM (`lightgbm_common.py` shared), M2/M3 GNNs, M4 escalation fusion | `m0_baseline.py`, `m1_fast_path.py`, `gnn_models.py`, `gnn_trainer.py`, `m4_escalation.py` |
| `eval` | PR-AUC, minority F1, Recall@1%/0.5% FPR, typology recall, equal-budget reconciliation | `metrics.py`, `equal_budget.py` |
| `pipeline` | Shared config-driven GNN + M4 experiment pipeline, artifact naming, OOM back-off | `naming.py`, `m4_inputs.py`, `gnn_experiment.py`, `phase3_suite.py` |
| `serving` | Phase 4 dual-path streaming: in-memory & Redis 1-hop state, Fast-Path M1, TreeSHAP & M3 edge-mask explainers, FastAPI (`/score`, `/health`, `/sar/cases`), Router, Deep-Path M3 micro-batch, Redpanda & PySpark Structured Streaming, SQLite SAR queue + HTTP viewer | `contracts.py`, `state_store.py`, `redis_state_store.py`, `fast_path.py`, `shap_explainer.py`, `gnn_explainer.py`, `api.py`, `router.py`, `deep_path.py`, `transport.py`, `spark_stream.py`, `sar_store.py`, `pipeline.py` |
| `training` | Local MLflow SQLite experiment tracking & read-back verification | `tracking.py` |
| `utils` | Provenance (hardware/seed/runtime), seeding, structured logging | `provenance.py`, `seeding.py`, `logging_utils.py` |

`scripts/` are thin experiment drivers over `aml_dual_path.pipeline` and `aml_dual_path.serving`; `kaggle/` holds the self-contained free Kaggle T4 bundle for the 10 Medium GNN configs and the 1-epoch VRAM probe (`kaggle/measure_medium_vram.py`, see [docs/kaggle_runbook.md](docs/kaggle_runbook.md)).

### Data flow

```mermaid
flowchart LR
    RAW[Raw IBM AMLworld CSV] --> SAN[data.splits: sanitize + 60/20/20 chronological]
    SAN --> PAT[data.patterns: 9-bucket typology]
    SAN --> F1[features.streaming_1hop: causal windows]
    SAN --> G[graph: ports + time-sorted CSR]
    F1 --> M01[models: M0 / M1 LightGBM]
    G --> S[graph.sampler: Δt-safe k-hop]
    S --> M23[models: M2 GIN / M3 GINE & PNA]
    M01 --> M4[models.m4_escalation: top-K fusion]
    M23 --> M4
    M01 --> EV[eval + pipeline + training.tracking MLflow]
    M23 --> EV
    M4 --> EV
    M01 --> SRV[serving: Redpanda -> PySpark -> Redis + M1 + TreeSHAP -> FastAPI / M3 + Edge Masks -> SAR Queue/UI]
    M23 --> SRV
```

Conventions, commands and how to add a model: see [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).  
Budget & threshold calibration semantics: [docs/budget_semantics.md](docs/budget_semantics.md) · Profiling record: [docs/profiling.md](docs/profiling.md) · Kaggle T4 runbook: [docs/kaggle_runbook.md](docs/kaggle_runbook.md) · Gate 3 sign-off: [docs/gate3_signoff.md](docs/gate3_signoff.md) · Gate 4 sign-off: [docs/gate4_signoff.md](docs/gate4_signoff.md).

## Reproducing CPU Results (Exact Commands)

```bash
# 0. Install environment (include --extra serving for FastAPI, Redis, PySpark, SHAP, MLflow)
uv sync --extra serving

# 1. Phase 1: Sanitized chronological 60/20/20 splits, 9-bucket reconciliation, and M0/M0-NoFormat
uv run python scripts/run_phase1.py --datasets HI-Small HI-Medium LI-Medium

# 2. Phase 2/3 Fast Path: M1 and M1-NoFormat across all 3 datasets (100% full val/test)
uv run python scripts/run_phase2_m1.py --dataset HI-Small
uv run python scripts/run_phase2_m1.py --dataset HI-Medium
uv run python scripts/run_phase2_m1.py --dataset LI-Medium

# 3. Equal-Budget (eq12) HI-Small Multi-Seed GNN & M4 Suite (seeds 42/43/44) + PNA backbone ablation
uv run python scripts/run_eq12_multiseed.py --seeds 42 43 44 --skip-existing
uv run python scripts/run_pna_experiment.py --phase train --epochs 12 --neg-ratio 20 --seed 42
uv run python scripts/run_pna_experiment.py --phase eval

# 4. Stratified Paired Bootstrap 95% CIs (n_boot=500, seed=42) + Medium structural gating
uv run python scripts/run_eq12_bootstrap_ci.py --n-boot 500 --seed 42
uv run python scripts/run_m4_bootstrap_ci.py --n-boot 500 --seed 42
uv run python scripts/run_medium_structural_gating.py --datasets HI-Medium LI-Medium

# 5. Clean steady-state p95 latency re-measure for HI-Small M0-NoFormat
uv run python scripts/remeasure_m0_no_format_latency.py --seed 42

# 6. Phase 4 Streaming, Explainability (SHAP + GNN edge masks), and local MLflow tracking
uv run python scripts/run_phase4_loadtest.py --warmup-events 5000 --replay-events 10000
uv run python scripts/run_phase4_7d_concordance.py --eval-events 10000
uv run python scripts/run_phase4_shap_benchmark.py --eval-events 1000
uv run python scripts/run_phase4_gnn_explain.py --n-cases 50
uv run python scripts/log_mlflow_runs.py   # local sqlite:///mlflow.db (gitignored)
docker compose up -d redpanda redis && uv run python scripts/run_phase4_spark_stream.py --replay-events 2000 && docker compose down
REDIS_URL=redis://localhost:6379/0 uv run uvicorn aml_dual_path.serving.api:create_default_app --factory --host 0.0.0.0 --port 8000

# 7. Full Quality Gate (lint, format, McCabe C901 <= 10, pytest + coverage)
uv run ruff check .
uv run ruff format --check .
uv run ruff check --select C901 --config "lint.mccabe.max-complexity = 10" src/ kaggle/
uv run pytest --cov --cov-report=term-missing --cov-report=json:reports/quality/coverage.json --junitxml=reports/quality/junit.xml
```

## Non-Negotiable Phase 1 Safeguards Implemented

1. **Post-Primary-Window Leakage Sanitization:** Filters out post-simulation laundering tail edges (`> 2022-09-10 23:59:59` on `HI-Small`; `> 2022-09-16 23:59:59` on `HI-Medium`/`LI-Medium`).
2. **Duplicate Header & Bank-ID Integrity:** Resolves the duplicate `Account` column in IBM AMLworld CSVs and preserves leading-zero bank codes (`"001"`, `"010"`) as strings for exact pattern matching.
3. **Strict Chronological 60/20/20 Splits & Temporal Cutoff Validator:** Enforces `max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)` and provides unit-tested batch-level temporal neighbor cutoff verification (`nb_ts <= t + Δt`).
4. **9-Bucket Typology Reconciliation:** Maps all 8 canonical patterns (`FAN-IN`, `FAN-OUT`, `CYCLE`, `SCATTER-GATHER`, `GATHER-SCATTER`, `RANDOM`, `BIPARTITE`, `STACK`) plus a 9th `UNASSIGNED` bucket so pattern recall reconciles 100% with total illicit recall.
5. **Simulator Shortcut Audit (`M0` vs. `M0-NoFormat`):** Quantifies the `Payment Format = ACH` dependency before introducing streaming 1-hop (`M1`) or graph (`M2`/`M3`) models in Phase 2.
