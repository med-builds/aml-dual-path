# Kaggle Free T4 Runbook — Phase 3 Medium GNN Suite (Route A: Zero-Upload)

**Decision:** Free **Kaggle T4 GPU** only (no paid GPU or cloud upgrade).  
**Account:** Signed in as `mohamedelkabli` (30 GPU-hours/week free quota available).  
**Route Chosen:** **Route A (Zero-Upload Self-Contained Rebuild)** — attaches the **public** IBM AMLworld Kaggle dataset directly, rebuilds sanitized splits + 1-hop features + M1 scores inside `/kaggle/temp/aml_scratch`, asserts exact Gate 1/3 audit counts before any GPU training, and runs all 10 Medium GNN configs + 6 M4 frontiers with per-config JSON checkpointing. **No 6.1 GB private dataset upload is needed.**

---

## 1. Public Kaggle Dataset to Attach

Attach this single **public** Kaggle dataset to the notebook (Add Input → Datasets):

- **Kaggle Slug:** **`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`**
- **Mount Path:** `/kaggle/input/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/` (or `/kaggle/input/ibm-transactions-for-anti-money-laundering-aml/`; auto-detected by `detect_raw_ibm_dir`)
- **Required Files Verified in Cell 3:**
  - `HI-Medium_Trans.csv` + `HI-Medium_Patterns.txt`
  - `LI-Medium_Trans.csv` + `LI-Medium_Patterns.txt`

Raw CSVs stay on Kaggle's read-only input mount (consuming **0 GB** of `/kaggle/working` or `/kaggle/temp`).

---

## 2. Fail-Loud Rebuild Verification (Ground-Truth Audit Counts)

Before any GNN training starts on a dataset, `aml_dual_path.pipeline.kaggle_rebuild.rebuild_dataset_for_gnn` runs the exact repository pipeline (`build_sanitized_splits`, `build_and_save_1hop_features`, `run_m1_from_parquet_dir`) and **aborts loudly (`AssertionError`)** if any count mismatches `reports/phase1/{HI-Medium,LI-Medium}/audit_report.json`:

| Dataset | Raw Rows / Illicit | **Sanitized Rows / Illicit (Asserted)** | Train Rows / Illicit | Val Rows / Illicit | Test Rows / Illicit | Rebuilt M1 Test PR-AUC Ref (±0.015) |
|---|---|---|---|---|---|---:|
| **`HI-Medium`** | `31,898,238` / `35,230` | **`31,891,251` / `31,146`** | `19,134,750` / `15,531` | `6,378,250` / `9,056` | `6,378,251` / `6,559` | **`0.5464`** |
| **`LI-Medium`** | `31,251,483` / `16,041` | **`31,250,113` / `15,270`**\* | `18,750,067` / `8,137` | `6,250,023` / `4,120` | `6,250,023` / `3,013` | **`0.1685`** |

*\*Note on `LI-Medium` row count: the earlier PFE proposal cited an approximate pre-audit figure of `~31,183,970` rows; the actual Phase 1 sanitized audit ground truth in `reports/phase1/LI-Medium/audit_report.json` is **`31,250,113` rows / `15,270` illicit**, which is what `verify_audit_counts` asserts.*

---

## 3. Real Kaggle Envelope Budget & How the Notebook Fits

Kaggle free GPU limits: **1× NVIDIA T4 (~15 GB usable VRAM; T4×2 does not pool)**, **~29 GB host RAM**, **~20 GB `/kaggle/working` output cap**, **12 h max session**, **30 GPU-hours/week**.

| Resource | Kaggle Limit | Peak Estimated Usage | How Route A Stays Inside |
|---|---|---|---|
| **VRAM** | ~15 GB (single T4) | **~2–3 GB** | `batch_size=1024`, `eval_batch_size=8192`, `fanouts=(10, 5)` (matching HI-Small equal-budget) + automatic `run_with_oom_backoff`. |
| **Host RAM** | ~29 GB | **~10–12 GB** | DuckDB `memory_limit='10GB'` (splits), C++17 CSR core (~7.5 GB RSS), LightGBM (~8.25 GB RSS), zero-copy mmap CSR (~9.0 GB build RSS), explicit `gc.collect()` between stages & datasets. |
| **`/kaggle/working`** | ~20 GB | **`< 20 MB`** (<0.1%) | Only cloned repo (`~5 MB`), compact JSON reports (`< 5 MB`), and final `.zip` (`< 2 MB`). |
| **`/kaggle/temp`** | ~50+ GB ephemeral | **~10.4 GB peak** | One dataset at a time: splits (`0.67 GB`) + 1-hop (`2.4 GB`) + M1 `.npy` (`0.05 GB`) + `multigraph_mmap` (`7.24 GB`). `evict_previous_mmap=True` deletes `multigraph_mmap` *before* building `multigraph_mmap_no_format`, and `--cleanup-scratch` deletes `HI-Medium` completely before starting `LI-Medium`. |
| **Wall Time (Both Datasets)** | 12 h / session | **~2.4 – 3.2 h total** | Rebuild: ~20–22 min/dataset (~42 min total) + 10 T4 GNN configs: ~1.5–2.5 h total (~10–15 min/config, estimated from 4-vCPU 54.9 min/config benchmark). Fits in **1 session** (or 2 optional sessions). |
| **GPU Quota** | 30 h / week | **~2.4 – 3.2 GPU-h** (~8–11%) | Well within weekly free quota (note: Kaggle meters GPU time for the whole session while GPU accelerator is attached, including the ~42 min CPU rebuild). |

---

## 4. Execution Steps (Single Session or Optional 2-Session Split)

### Option 1 — Single Session (Recommended, ~2.4–3.2 h total)
1. Upload `kaggle/aml_dual_path_medium_gnn.ipynb` to Kaggle (account `mohamedelkabli`).
2. In Notebook Settings: **Accelerator = GPU T4 x1**, **Internet = ON**.
3. Click **Add Input** → search **`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`** → Add.
4. Click **Run All** (or **Save & Run All (Commit)** for unattended background execution).
5. When finished, download `/kaggle/working/phase3_medium_gnn_reports.zip` from the Output tab.

### Option 2 — Explicit 2-Session Split (Extra Timeout Margin)
If you prefer shorter ~1.5 h runs:
- **Session 1 (`HI-Medium`, ~1.2–1.6 h):** In Cell 3, set `DATASETS = ["HI-Medium"]`. Run all cells and download `phase3_medium_gnn_reports.zip` (contains `HI-Medium/` JSONs: 5 GNN + 3 M4 + `m1_results.json`).
- **Session 2 (`LI-Medium`, ~1.2–1.6 h):** In Cell 3, set `DATASETS = ["LI-Medium"]`. Run all cells and download `phase3_medium_gnn_reports.zip` (contains `LI-Medium/` JSONs).

### Execution Order per Dataset (10 Configs + 6 M4 Frontiers Total)

| # | Dataset | Config (`slug`) | Δt | Format | Auto M4 Output | Est. T4 Time |
|---:|---|---|---:|---|---|---:|
| 0 | `HI-Medium` | *Rebuild + Audit Assert + M1* | — | Yes | `m1_results.json` | ~15–17 min |
| 1 | `HI-Medium` | `m2_dt0` | `0` | Yes | — | ~8–12 min |
| 2 | `HI-Medium` | `m3_dt0` | `0` | Yes | `m4_frontier_dt0.json` | ~10–15 min |
| 3 | `HI-Medium` | `m3_dt1h` | `1h` | Yes | `m4_frontier_dt1h.json` | ~10–15 min |
| 4 | `HI-Medium` | `m3_dt24h` | `24h` | Yes | `m4_frontier_dt24h.json` | ~10–15 min |
| 5 | `HI-Medium` | `m3_no_format_dt1h` | `1h` | No | *(evicts with-format mmap first)* | ~10–15 min |
| 6 | `LI-Medium` | *Cleanup HI-Medium + Rebuild + Audit + M1* | — | Yes | `m1_results.json` | ~15–17 min |
| 7 | `LI-Medium` | `m2_dt0` | `0` | Yes | — | ~8–12 min |
| 8 | `LI-Medium` | `m3_dt0` | `0` | Yes | `m4_frontier_dt0.json` | ~10–15 min |
| 9 | `LI-Medium` | `m3_dt1h` | `1h` | Yes | `m4_frontier_dt1h.json` | ~10–15 min |
| 10 | `LI-Medium` | `m3_dt24h` | `24h` | Yes | `m4_frontier_dt24h.json` | ~10–15 min |
| 11 | `LI-Medium` | `m3_no_format_dt1h` | `1h` | No | *(evicts with-format mmap first)* | ~10–15 min |

---

## 5. Resuming After an Unexpected Session Kill

1. Each config writes `<slug>_results.json` immediately to `/kaggle/working/reports/phase3/<dataset>/`, so a kill loses **at most the in-flight config**.
2. Attach the partial notebook output (or upload the saved JSONs) and copy them into `/kaggle/working/reports/phase3/` before running Cell 4.
3. Re-run Cell 4 (`--skip-existing` is enabled by default): completed configs are skipped and loaded directly into `suite_summary.json`.

---

## 6. Returning Results to `med-builds/aml-dual-path` `main`

1. Download `/kaggle/working/phase3_medium_gnn_reports.zip` from the Kaggle Output tab.
2. Extract only the new GNN & M4 JSONs (`m2_*.json`, `m3_*.json`, `m4_frontier_*.json`, `suite_summary.json`) into `reports/phase3/{HI-Medium,LI-Medium}/` (preserving the existing Gate 3 `m1_results.json` and `m1_no_format_results.json`).
3. Verify tests & commit:
   ```bash
   ls reports/phase3/HI-Medium/*.json reports/phase3/LI-Medium/*.json
   uv run pytest
   git add reports/phase3/
   git commit -m "Phase 3 Medium GNN & M4 results from Kaggle T4 (HI-Medium + LI-Medium)"
   git push origin main
   ```
