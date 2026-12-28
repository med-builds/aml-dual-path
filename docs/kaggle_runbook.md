# Kaggle Free T4 Runbook — Phase 3 Medium GNN Suite (10 Configs + M4 Frontiers)

**Decision:** Mohammed approved **free Kaggle T4** (no paid GPU or cloud upgrade).  
**Account / Execution:** Requires Mohammed's Kaggle account (`mohamedelkabli`); Muse executes the Kaggle notebook once this bundle is on `main`.

---

## 1. Hardware Envelope & Adjustments vs. Earlier 32 GB Estimate

Kaggle's free GPU runtime provides **1× NVIDIA T4 (~15 GB usable VRAM; T4×2 does not pool memory)**, **~29 GB host RAM**, and a **~20 GB `/kaggle/working` output limit** (12-hour max per session, 30 GPU-hours/week quota).

Compared with the earlier generic 16–24 GB VRAM / 32 GB RAM estimate, `kaggle/run_medium_gnn.py` applies four explicit adjustments to fit the real Kaggle envelope with generous headroom:

| Constraint | Earlier Estimate | Real Kaggle Envelope | Adjustment in `kaggle/run_medium_gnn.py` |
|---|---|---|---|
| **VRAM** | 16–24 GB (`bs=2048`, `eval_bs=16384`) | **~15 GB** (single T4; T4×2 does not pool) | Default **`batch_size=1024`, `eval_batch_size=8192`, `fanouts=(10, 5)`** (peak VRAM ~2–3 GB; matches HI-Small equal-budget hyperparameters) + automatic **OOM back-off** (`run_with_oom_backoff` halves `eval_batch_size`, then `batch_size`, and logs any back-off in the result JSON). |
| **Host RAM** | 32 GB | **~29 GB** | Zero-copy memory-mapped CSR graphs (`build_multigraph_mmap_from_parquet_dir`, peak build RSS **~9.0 GB**), plus explicit `gc.collect()` + `torch.cuda.empty_cache()` between datasets. |
| **Output Cap** | Local disk | **~20 GB** on `/kaggle/working` | All large artifacts (7.24 GB mmap CSR graphs, `.npy` scores, `.pt` checkpoints) write to **`/kaggle/temp/aml_scratch`** (`--scratch-dir`) and are deleted after each dataset finishes (`--cleanup-scratch`). Only compact JSON reports (<5 MB total) go to `/kaggle/working/reports/phase3/`. |
| **Session Kill** | Uninterrupted | **12 h max** / preemptible | Each config persists `<slug>_results.json` immediately on completion and `--skip-existing` is enabled by default, so a killed session loses **at most 1 config**. |

---

## 2. Exact Dataset Packaging Instructions

Upload a single **private Kaggle dataset** named **`mohamedelkabli/aml-dual-path-medium`** with the following exact directory layout (only sanitized Parquet splits + M1 caches/scores; do **not** upload `multigraph_mmap/` — it is rebuilt in ~170 s in `/kaggle/temp/`):

```text
aml-dual-path-medium/
├── HI-Medium/
│   ├── train.parquet              # 404 MB
│   ├── val.parquet                # 131 MB
│   ├── test.parquet               # 133 MB
│   ├── features_1hop.parquet      # 2.4 GB  (needed for M4 structural gating)
│   ├── m1_val_scores.npy          # 25 MB   (needed for M4 escalation frontier)
│   ├── m1_test_scores.npy         # 25 MB   (needed for M4 escalation frontier)
│   ├── m1_results.json            # 5 KB    (copy from reports/phase3/HI-Medium/m1_results.json)
│   └── audit_report.json          # 8 KB
└── LI-Medium/
    ├── train.parquet              # 395 MB
    ├── val.parquet                # 129 MB
    ├── test.parquet               # 131 MB
    ├── features_1hop.parquet      # 2.4 GB  (needed for M4 structural gating)
    ├── m1_val_scores.npy          # 24 MB
    ├── m1_test_scores.npy         # 24 MB
    ├── m1_results.json            # 5 KB    (copy from reports/phase3/LI-Medium/m1_results.json)
    └── audit_report.json          # 8 KB
```

- **Total upload size:** **~6.1 GB** (`HI-Medium` 3.1 GB + `LI-Medium` 3.0 GB; well under Kaggle's 100 GB dataset limit).
- **Kaggle mount path:** `/kaggle/input/datasets/mohamedelkabli/aml-dual-path-medium/` (auto-detected by `kaggle/run_medium_gnn.py`).
- **One-liner to stage a local upload folder** (from repo root):
  ```bash
  mkdir -p /tmp/kaggle_stage/{HI-Medium,LI-Medium}
  for ds in HI-Medium LI-Medium; do
    for f in train.parquet val.parquet test.parquet features_1hop.parquet m1_val_scores.npy m1_test_scores.npy audit_report.json; do
      ln -sf "$(pwd)/data/processed/$ds/$f" "/tmp/kaggle_stage/$ds/$f"
    done
    cp "reports/phase3/$ds/m1_results.json" "/tmp/kaggle_stage/$ds/m1_results.json"
  done
  ```

---

## 3. Execution Order, Wall Time & Quota Budget

1. Create a new Kaggle Notebook from `kaggle/aml_dual_path_medium_gnn.ipynb`.
2. Settings: **Accelerator = GPU T4 x1**, **Internet = ON**, **Persistence = Files only** (optional), attach dataset `mohamedelkabli/aml-dual-path-medium`.
3. Run all cells. The script executes all **10 configs** sequentially (plus **6 automatic M4 frontiers** after each `M3` with format):

| # | Dataset | Config (`slug`) | Δt | Format | Auto M4 Output | Est. T4 Wall Time* |
|---:|---|---|---:|---|---|---:|
| 1 | `HI-Medium` | `m2_dt0` | `0` | Yes | — | ~8–12 min |
| 2 | `HI-Medium` | `m3_dt0` | `0` | Yes | `m4_frontier_dt0.json` | ~10–15 min |
| 3 | `HI-Medium` | `m3_dt1h` | `1h` | Yes | `m4_frontier_dt1h.json` | ~10–15 min |
| 4 | `HI-Medium` | `m3_dt24h` | `24h` | Yes | `m4_frontier_dt24h.json` | ~10–15 min |
| 5 | `HI-Medium` | `m3_no_format_dt1h` | `1h` | No | — | ~10–15 min |
| 6 | `LI-Medium` | `m2_dt0` | `0` | Yes | — | ~8–12 min |
| 7 | `LI-Medium` | `m3_dt0` | `0` | Yes | `m4_frontier_dt0.json` | ~10–15 min |
| 8 | `LI-Medium` | `m3_dt1h` | `1h` | Yes | `m4_frontier_dt1h.json` | ~10–15 min |
| 9 | `LI-Medium` | `m3_dt24h` | `24h` | Yes | `m4_frontier_dt24h.json` | ~10–15 min |
| 10 | `LI-Medium` | `m3_no_format_dt1h` | `1h` | No | — | ~10–15 min |

*\*Estimated from real 31.89M-edge CPU benchmarks (`54.9 min/config` on 4 vCPUs, `169.9 s` mmap build) assuming ~4–5× end-to-end speedup on T4 (unmeasured on T4 until executed).*

- **Total estimated GPU time:** **~1.5 – 2.5 GPU-hours** (plus ~6 min for 2× mmap builds).
- **Weekly quota impact:** **~6–8%** of Kaggle's free **30 GPU-hours/week** quota.

---

## 4. Resuming After a Session Kill

If Kaggle preempts the session mid-run:
1. Download whatever JSONs already exist in `/kaggle/working/reports/phase3/` (or attach the previous notebook's output as an input dataset and copy them into `/kaggle/working/reports/phase3/`).
2. Re-run Cell 4 (`--skip-existing` is enabled by default). Any config whose `<slug>_results.json` already exists is skipped and loaded directly into the final summary table.

---

## 5. Returning Results to `main`

1. Download `/kaggle/working/phase3_medium_gnn_reports.zip` from the Kaggle Notebook Output tab.
2. Unzip into `reports/phase3/` in the local repository (preserving `HI-Medium/` and `LI-Medium/` subdirectories — do **not** overwrite `m1_results.json` or `m1_no_format_results.json`).
3. Verify schema and commit:
   ```bash
   ls reports/phase3/HI-Medium/*.json reports/phase3/LI-Medium/*.json
   uv run pytest
   git add reports/phase3/
   git commit -m "Phase 3 Medium GNN & M4 results from Kaggle T4 (HI-Medium + LI-Medium)"
   git push origin main
   ```
