# Budget & Threshold Calibration Semantics

This project uses the word **"budget"** in **two distinct, non-overlapping experimental senses** — one at **inference time** (escalation routing) and one at **training time** (compute parity across GNN architectures and observation delays). This document defines both precisely so every table in the manuscript and every JSON under `reports/` is unambiguous.

---

## 1. Inference-Time Nominal Escalation Budget ($K$) vs. Actual Realised Rate

In the dual-path architecture (`M4`), the Fast Path (`M1`) scores 100% of incoming transactions and escalates only a fraction of them to the Deep Path (`M3`).

- **Nominal budget $K \in \{1\%, 5\%, 10\%, 20\%\}$:** Defined by freezing the $(1 - K)$ quantile threshold $\tau_K$ strictly on the **chronological validation split**:
  $$\tau_K = \text{Quantile}_{1 - K}\!\left(\text{M1}_{\text{val}}\right)$$
- **Actual realised test escalation rate:** The fraction of chronological **test** transactions satisfying $\text{M1}_{\text{test}} \ge \tau_K$, with $\tau_K$ **never re-fit on test** (re-fitting on test would constitute temporal leakage).

### Why Actual Test Escalation Rates Exceed Nominal $K$ (`HI-Small`)

| Policy Label | Nominal Budget $K$ | Actual Validation Rate | **Actual Test Rate (Headline)** | Illicit Capture |
|---|---:|---:|---:|---:|
| `M4_topk_1pct` | `1.00%` | `1.00%` | **`1.34%`** | `71.4%` |
| `M4_topk_5pct` | `5.00%` | `5.00%` | **`12.91%`** | `89.2%` |
| `M4_topk_10pct` | `10.00%` | `10.00%` | **`18.67%`** | `97.0%` |
| `M4_topk_20pct` | `20.00%` | `20.00%` | **`29.81%`** | `100.0%` |

- **Cause:** Non-stationary chronological drift between the validation window and the later test window shifts the upper tail of `M1` scores upward (more test transactions fall above the frozen validation threshold).
- **Reporting rule:** Every Gate 3 table, Gate 4 table, and machine-readable JSON (`reports/phase3/gate3_summary.json` → `escalation_budget_semantics`) reports the **actual realised test rate** as the headline number alongside the nominal label $K$.
- **Structural gating comparison:** Budgeted structural gating (`M4_structural_5pct`: nominal `5%`, actual `5.14%`) drifts far less because raw 1-hop degree/velocity counts are less shifted across time, but it captures far fewer illicit events (`8.8%` vs. `89.2%`) and is Pareto-dominated by Top-K score cascading at every budget.

---

## 2. Calibrated FPR Thresholds vs. Actual Test FPR vs. Oracle FPR

The same strict chronological anti-leakage discipline applies to operational recall metrics (`Recall@1%FPR` and `Recall@0.5%FPR`):

1. **Calibrated (Deployment-Faithful) Recall:** Threshold $\tau_{1\%}$ (or $\tau_{0.5\%}$) is chosen on the **validation** benign scores to achieve `1.0%` (or `0.5%`) validation FPR, then frozen and evaluated on **test**. Because of temporal drift, the realised **actual test FPR** (`actual_fpr_at_1pct_thresh`, `actual_fpr_at_05pct_thresh`) can differ from the nominal `1.0%` / `0.5%` target and is therefore always reported right beside calibrated recall.
2. **Oracle Test Recall (`oracle_test_recall_at_1pct_fpr`):** Computed at the exact test-set `1.0%` FPR threshold for **threshold-free ranking comparison** across models (eliminating calibration drift when comparing architectures), never used for deployment threshold selection.

---

## 3. Training-Time Equal Compute Budget (`eq12`)

During initial Gate 2 / Gate 3 runs, `M2-VanillaGIN` and `M3-MultiGNN` across $\Delta t \in \{0, 1\text{h}, 24\text{h}\}$ had mixed training epochs (`12` vs. `16`) and negative-sampling ratios, confounding architecture and observation-delay contrasts.

- **Equal-budget protocol (`eq12`):** Every GNN configuration (`M2-VanillaGIN` at $\Delta t = 0$, `M3-MultiGNN` at $\Delta t \in \{0, 1\text{h}, 24\text{h}\}$) is trained under a **strictly identical compute budget**:
  - `epochs = 12`
  - `neg_ratio = 20`
  - `batch_size = 1024`, `eval_batch_size = 8192`
  - `hidden_dim = 64`, `fanouts = (10, 5)`
  - Replicated across **3 independent seeds (`42, 43, 44`)**
- **Enforcement:** [`src/aml_dual_path/eval/equal_budget.py`](../src/aml_dual_path/eval/equal_budget.py) programmatically asserts that all four configs in each seed share the exact same `(epochs, neg_ratio, seed)` tuple and that all 9 typology buckets sum to `1,143` illicit test transactions before emitting [`equal_budget_summary.json`](../reports/phase3_equal_budget/HI-Small/equal_budget_summary.json) and [`equal_budget_multiseed_summary.json`](../reports/phase3_equal_budget/HI-Small/equal_budget_multiseed_summary.json).

---

## 4. Quick Summary Table

| Term | Phase | What Is Held Fixed | What Can Vary | Authoritative JSON |
|---|---|---|---|---|
| **Nominal escalation budget ($K$)** | Inference (`M4`) | Validation quantile $\tau_K$ | Realised test escalation rate (`1.34%–29.81%`) | `reports/phase3/gate3_summary.json` |
| **Calibrated FPR target (`1%`, `0.5%`)** | Evaluation | Validation benign quantile $\tau_{\text{FPR}}$ | Realised test FPR (`actual_fpr_at_*_thresh`) | All `*_results.json` & `gate3_summary.json` |
| **Equal training budget (`eq12`)** | Training (`M2`, `M3`) | `epochs=12, neg_ratio=20, bs=1024, fanouts=(10,5)` | Model architecture (`M2` vs `M3`), delay $\Delta t$, seed `{42,43,44}` | `reports/phase3_equal_budget/HI-Small/equal_budget_multiseed_summary.json` |
