"""Regression tests pinning Kaggle T4 Medium M4 fused frontiers, structural gating, and VRAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE3_ROOT = REPO_ROOT / "reports" / "phase3"

REQUIRED_M4_POLICIES: tuple[str, ...] = (
    "M1_only",
    "M4_topk_1pct",
    "M4_structural_1pct",
    "M4_hybrid_1pct",
    "M4_topk_5pct",
    "M4_structural_5pct",
    "M4_hybrid_5pct",
    "M4_structural_rule_trigger",
    "M4_full_fusion_100pct",
)


def _load_policies(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {p["policy_name"]: p for p in data["policies"]}


@pytest.mark.parametrize("dataset", ["HI-Small", "HI-Medium", "LI-Medium"])
@pytest.mark.parametrize("dt_label", ["dt0", "dt1h", "dt24h"])
def test_m4_frontier_topk_dominates_structural_and_fusion_beats_m1(
    dataset: str, dt_label: str
) -> None:
    """Top-K 1% strictly beats structural 1%, and full fusion beats M1 across all datasets/delays."""
    frontier_path = PHASE3_ROOT / dataset / f"m4_frontier_{dt_label}.json"
    assert frontier_path.exists(), f"Missing M4 frontier JSON: {frontier_path}"
    policies = _load_policies(frontier_path)

    for name in REQUIRED_M4_POLICIES:
        assert name in policies, f"Missing policy {name} in {frontier_path}"

    m1_pr = policies["M1_only"]["test_metrics"]["pr_auc"]
    topk_1_pr = policies["M4_topk_1pct"]["test_metrics"]["pr_auc"]
    struct_1_pr = policies["M4_structural_1pct"]["test_metrics"]["pr_auc"]
    full_pr = policies["M4_full_fusion_100pct"]["test_metrics"]["pr_auc"]

    assert topk_1_pr > struct_1_pr, f"{dataset} {dt_label}: topk_1pct <= structural_1pct"
    assert full_pr > m1_pr, f"{dataset} {dt_label}: full_fusion <= M1_only"
    assert topk_1_pr > m1_pr, f"{dataset} {dt_label}: topk_1pct <= M1_only"


def test_medium_m4_dt1h_headline_pins() -> None:
    """Pin exact Kaggle T4 Medium M4 dt1h PR-AUC values against committed JSON."""
    hi = _load_policies(PHASE3_ROOT / "HI-Medium" / "m4_frontier_dt1h.json")
    li = _load_policies(PHASE3_ROOT / "LI-Medium" / "m4_frontier_dt1h.json")

    assert hi["M4_topk_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.6308, abs=1e-3)
    assert hi["M4_structural_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.5488, abs=1e-3)
    assert hi["M4_hybrid_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.6224, abs=1e-3)
    assert hi["M4_full_fusion_100pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.6348, abs=1e-3)

    assert li["M4_topk_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.2112, abs=1e-3)
    assert li["M4_structural_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.1690, abs=1e-3)
    assert li["M4_hybrid_1pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.2088, abs=1e-3)
    assert li["M4_full_fusion_100pct"]["test_metrics"]["pr_auc"] == pytest.approx(0.2128, abs=1e-3)


def test_medium_vram_measurement_pinned() -> None:
    """Verify Tesla T4 HI-Medium 1-epoch VRAM measurement JSON is present and populated."""
    vram_path = PHASE3_ROOT / "vram_medium.json"
    assert vram_path.exists(), f"Missing VRAM report: {vram_path}"
    data = json.loads(vram_path.read_text(encoding="utf-8"))
    assert data["gpu_name"] == "Tesla T4"
    assert data["dataset"] == "HI-Medium"
    assert data["peak_vram_mb"] == pytest.approx(801.8, abs=0.1)
    assert data["peak_vram_reserved_mb"] == pytest.approx(3208.0, abs=0.1)
    assert data["nvidia_smi_peak_mb"] == 3347


@pytest.mark.parametrize("dataset", ["HI-Medium", "LI-Medium"])
def test_medium_structural_gating_analysis_reconciles_fused_frontiers(dataset: str) -> None:
    """Verify structural_gating_m1_analysis.json reconciles all 3 Kaggle T4 fused frontiers."""
    path = PHASE3_ROOT / dataset / "structural_gating_m1_analysis.json"
    assert path.exists(), f"Missing structural gating report: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert str(data["m3_fused_metrics_status"]).startswith("measured")
    fused = data["m4_fused_frontiers"]
    assert set(fused.keys()) == {"dt0", "dt1h", "dt24h"}
    for dt_label in ("dt0", "dt1h", "dt24h"):
        pol_names = {p["policy_name"] for p in fused[dt_label]["policies"]}
        for required in REQUIRED_M4_POLICIES:
            assert required in pol_names
