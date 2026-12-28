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


def _mean_std(values: list[float]) -> dict[str, float]:
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / max(n - 1, 1)
    return {
        "mean": round(mean, 4),
        "std": round(var**0.5, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "per_seed": [round(x, 4) for x in values],
    }


def _aggregate_model_across_seeds(slug: str, per_seed_models: list[dict]) -> dict:
    metric_keys = (
        "pr_auc",
        "minority_f1",
        "recall_at_1pct_fpr",
        "oracle_test_recall_at_1pct_fpr",
        "actual_fpr_at_1pct_thresh",
        "recall_at_05pct_fpr",
        "oracle_test_recall_at_05pct_fpr",
        "actual_fpr_at_05pct_thresh",
    )
    metrics_agg = {
        k: _mean_std([float(m["test_metrics"][k]) for m in per_seed_models]) for k in metric_keys
    }
    typ_agg = {
        b: _mean_std(
            [float(m["test_typology_recall_at_1pct_fpr"][b]["recall"]) for m in per_seed_models]
        )
        for b in NINE_LAUNDERING_BUCKETS
    }
    first = per_seed_models[0]
    return {
        "slug": slug,
        "model_name": first["model_name"],
        "model_type": first["model_type"],
        "delta_t_seconds": first["delta_t_seconds"],
        "test_metrics": metrics_agg,
        "test_typology_recall_at_1pct_fpr": typ_agg,
        "train_seconds": _mean_std([float(m["systems"]["train_seconds"]) for m in per_seed_models]),
    }


def _aggregate_frontiers_across_seeds(seed_summaries: list[dict]) -> dict[str, dict]:
    frontiers_out: dict[str, dict] = {}
    for dt in ("dt0", "dt1h", "dt24h"):
        if not all(dt in s.get("m4_frontiers_eq12", {}) for s in seed_summaries):
            continue
        dt_out: dict[str, dict] = {}
        for pol in ("M4_topk_1pct", "M4_full_fusion_100pct"):
            pol_rows = [s["m4_frontiers_eq12"][dt][pol] for s in seed_summaries]
            dt_out[pol] = {
                k: _mean_std([float(r[k]) for r in pol_rows])
                for k in (
                    "actual_escalation_rate",
                    "pr_auc",
                    "minority_f1",
                    "recall_at_1pct_fpr",
                    "actual_fpr_at_1pct_thresh",
                )
            }
        frontiers_out[dt] = dt_out
    return frontiers_out


def build_multiseed_equal_budget_summary(seed_dirs: dict[int, Path]) -> dict:
    """Aggregate equal-budget summaries across multiple seeds with strict budget invariants."""
    ordered_seeds = sorted(seed_dirs)
    seed_summaries = [build_equal_budget_summary(seed_dirs[s]) for s in ordered_seeds]
    budgets = {
        (int(s["equal_budget"]["epochs"]), int(s["equal_budget"]["neg_ratio"]))
        for s in seed_summaries
    }
    if len(budgets) != 1:
        raise ValueError(f"Multi-seed budget mismatch: {budgets}")
    for expected_seed, summary in zip(ordered_seeds, seed_summaries, strict=True):
        if int(summary["equal_budget"]["seed"]) != expected_seed:
            raise ValueError(
                f"Expected seed {expected_seed}, found {summary['equal_budget']['seed']}"
            )
    epochs, neg_ratio = next(iter(budgets))
    by_slug: dict[str, list[dict]] = {slug: [] for slug in RUN_SLUGS}
    for summary in seed_summaries:
        for model in summary["models"]:
            by_slug[model["slug"]].append(model)
    return {
        "dataset": "HI-Small",
        "split_protocol": "strict chronological 60/20/20, no future edges beyond stated delta_t",
        "equal_budget": {"epochs": epochs, "neg_ratio": neg_ratio, "seeds": ordered_seeds},
        "n_seeds": len(ordered_seeds),
        "test_illicit_reconciled": EXPECTED_HI_SMALL_TEST_ILLICIT,
        "models": [_aggregate_model_across_seeds(slug, by_slug[slug]) for slug in RUN_SLUGS],
        "m4_frontiers_eq12": _aggregate_frontiers_across_seeds(seed_summaries),
    }
