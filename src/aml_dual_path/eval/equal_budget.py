"""Equal-budget GNN summary builder and 9-bucket typology reconciliation validator."""

from __future__ import annotations

import json
from pathlib import Path

from aml_dual_path.data.patterns import NINE_LAUNDERING_BUCKETS

RUN_SLUGS: tuple[str, ...] = ("m2_dt0_eq12", "m3_dt0_eq12", "m3_dt1h_eq12", "m3_dt24h_eq12")
EXPECTED_HI_SMALL_TEST_ILLICIT = 1143


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reconcile_typology_buckets(
    typology: dict[str, dict], expected_total: int = EXPECTED_HI_SMALL_TEST_ILLICIT
) -> dict[str, dict]:
    """Validate all 9 canonical buckets are present and sum to ``expected_total``."""
    missing = [b for b in NINE_LAUNDERING_BUCKETS if b not in typology]
    if missing:
        raise ValueError(f"Missing typology buckets: {missing}")
    total = sum(int(typology[b]["total"]) for b in NINE_LAUNDERING_BUCKETS)
    if total != expected_total:
        raise ValueError(f"Typology total {total} != expected {expected_total}")
    return {b: typology[b] for b in NINE_LAUNDERING_BUCKETS}


def build_equal_budget_summary(eq_dir: Path) -> dict:
    """Assemble and validate ``equal_budget_summary.json`` from per-config JSON files."""
    models: list[dict] = []
    budgets: set[tuple[int, int, int]] = set()
    for slug in RUN_SLUGS:
        raw = _load(eq_dir / f"{slug}_results.json")
        hp = raw["hyperparams"]
        budgets.add((int(hp["epochs"]), int(hp["neg_ratio"]), int(hp["seed"])))
        tm = raw["test_metrics"]
        sy = raw["systems"]
        typ_1pct = reconcile_typology_buckets(raw["test_typology_recall_at_1pct_fpr"])
        models.append(
            {
                "slug": slug,
                "model_name": raw["model_name"],
                "model_type": raw["model_type"],
                "delta_t_seconds": raw["delta_t_seconds"],
                "seed": raw["seed"],
                "hardware": raw["hardware"],
                "hyperparams": hp,
                "temporal_invariant_batches_verified": raw["temporal_invariant_batches_verified"],
                "test_metrics": {
                    "pr_auc": tm["pr_auc"],
                    "minority_f1": tm["minority_f1"],
                    "recall_at_1pct_fpr": tm["recall_at_1pct_fpr"],
                    "oracle_test_recall_at_1pct_fpr": tm["oracle_test_recall_at_1pct_fpr"],
                    "actual_fpr_at_1pct_thresh": tm["actual_fpr_at_1pct_thresh"],
                    "recall_at_05pct_fpr": tm["recall_at_05pct_fpr"],
                    "oracle_test_recall_at_05pct_fpr": tm["oracle_test_recall_at_05pct_fpr"],
                    "actual_fpr_at_05pct_thresh": tm["actual_fpr_at_05pct_thresh"],
                },
                "test_typology_recall_at_1pct_fpr": typ_1pct,
                "systems": {
                    "train_seconds": sy["train_seconds"],
                    "total_seconds": sy["total_seconds"],
                    "single_event_latency_ms": sy["single_event_latency_ms"],
                    "peak_rss_mb": sy["peak_rss_mb"],
                },
            }
        )
    if len(budgets) != 1:
        raise ValueError(f"Equal-budget invariant violated: observed (ep, neg, seed) = {budgets}")
    epochs, neg_ratio, seed = next(iter(budgets))

    frontiers: dict[str, dict] = {}
    for dt in ("0", "1h", "24h"):
        fpath = eq_dir / f"m4_frontier_dt{dt}_eq12.json"
        if fpath.exists():
            f = _load(fpath)
            pol = {p["policy_name"]: p for p in f["policies"]}
            frontiers[f"dt{dt}"] = {
                "val_calibrated_alpha_m3": f["val_calibrated_alpha_m3"],
                "M4_topk_1pct": {
                    "actual_escalation_rate": pol["M4_topk_1pct"]["actual_escalation_rate"],
                    "pr_auc": pol["M4_topk_1pct"]["test_metrics"]["pr_auc"],
                    "minority_f1": pol["M4_topk_1pct"]["test_metrics"]["minority_f1"],
                    "recall_at_1pct_fpr": pol["M4_topk_1pct"]["test_metrics"]["recall_at_1pct_fpr"],
                    "actual_fpr_at_1pct_thresh": pol["M4_topk_1pct"]["test_metrics"][
                        "actual_fpr_at_1pct_thresh"
                    ],
                },
                "M4_full_fusion_100pct": {
                    "actual_escalation_rate": pol["M4_full_fusion_100pct"][
                        "actual_escalation_rate"
                    ],
                    "pr_auc": pol["M4_full_fusion_100pct"]["test_metrics"]["pr_auc"],
                    "minority_f1": pol["M4_full_fusion_100pct"]["test_metrics"]["minority_f1"],
                    "recall_at_1pct_fpr": pol["M4_full_fusion_100pct"]["test_metrics"][
                        "recall_at_1pct_fpr"
                    ],
                    "actual_fpr_at_1pct_thresh": pol["M4_full_fusion_100pct"]["test_metrics"][
                        "actual_fpr_at_1pct_thresh"
                    ],
                },
            }

    return {
        "dataset": "HI-Small",
        "split_protocol": "strict chronological 60/20/20, no future edges beyond stated delta_t",
        "equal_budget": {"epochs": epochs, "neg_ratio": neg_ratio, "seed": seed},
        "test_illicit_reconciled": EXPECTED_HI_SMALL_TEST_ILLICIT,
        "models": models,
        "m4_frontiers_eq12": frontiers,
    }


def render_equal_budget_markdown(summary: dict) -> str:
    """Render Markdown tables for the equal-budget GNN comparison and 9-bucket typology recall."""
    lines = [
        "| Model (`HI-Small`, 12 ep, neg=20, seed=42) | Best Ep | Test PR-AUC | Minority F1 | "
        "Rec@1%FPR (Cal / Ora) | Actual FPR @1% | Rec@0.5%FPR | Actual FPR @0.5% | p95 | Train |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for m in summary["models"]:
        tm, hp, sy = m["test_metrics"], m["hyperparams"], m["systems"]
        lines.append(
            f"| `{m['model_name']}` | {hp['best_epoch']}/{hp['epochs']} | "
            f"{tm['pr_auc']:.4f} | {tm['minority_f1']:.4f} | "
            f"{tm['recall_at_1pct_fpr']:.4f} / {tm['oracle_test_recall_at_1pct_fpr']:.4f} | "
            f"{tm['actual_fpr_at_1pct_thresh']:.3%} | {tm['recall_at_05pct_fpr']:.4f} | "
            f"{tm['actual_fpr_at_05pct_thresh']:.3%} | "
            f"{sy['single_event_latency_ms']['p95']:.3f} ms | {sy['train_seconds']:.1f} s |"
        )
    lines.append("")
    lines.append(
        "#### Equal-Budget 9-Bucket Typology Recall @ 1% FPR (100% Reconciled: 1,143 Illicit)"
    )
    lines.append("")
    hdr = "| Model | " + " | ".join(NINE_LAUNDERING_BUCKETS) + " |"
    sep = "|---|" + "|".join(["---:"] * len(NINE_LAUNDERING_BUCKETS)) + "|"
    lines.extend([hdr, sep])
    for m in summary["models"]:
        typ = m["test_typology_recall_at_1pct_fpr"]
        vals = " | ".join(f"{typ[b]['recall']:.2%}" for b in NINE_LAUNDERING_BUCKETS)
        lines.append(f"| `{m['model_name']}` | {vals} |")
    return "\n".join(lines)
