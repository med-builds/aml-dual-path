"""Fast unit tests for Route A Kaggle rebuild verification and notebook syntax (no Medium data/GPU)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from aml_dual_path.pipeline.kaggle_rebuild import (
    EXPECTED_AUDIT_COUNTS,
    EXPECTED_M1_PR_AUC,
    PUBLIC_IBM_AML_SLUG,
    detect_raw_ibm_dir,
    verify_audit_counts,
    verify_m1_reproduction,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset", ["HI-Medium", "LI-Medium"])
def test_expected_audit_counts_match_committed_gate1_reports(dataset: str) -> None:
    audit_path = REPO_ROOT / "reports" / "phase1" / dataset / "audit_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    verify_audit_counts(dataset, audit)

    m1_path = REPO_ROOT / "reports" / "phase3" / dataset / "m1_results.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    verify_m1_reproduction(dataset, m1)
    assert EXPECTED_M1_PR_AUC[dataset] == pytest.approx(m1["test_metrics"]["pr_auc"], abs=1e-4)


def test_verify_audit_counts_fails_loudly_on_mismatch() -> None:
    audit_path = REPO_ROOT / "reports" / "phase1" / "LI-Medium" / "audit_report.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    # Perturbing sanitized_rows (e.g. proposal 31,183,970 vs audit 31,250,113) must fail loudly.
    bad_rows = copy.deepcopy(audit)
    bad_rows["sanitized_rows"] = 31_183_970
    with pytest.raises(AssertionError, match="sanitized_rows"):
        verify_audit_counts("LI-Medium", bad_rows)

    bad_split = copy.deepcopy(audit)
    bad_split["splits"]["test"]["illicit"] += 1
    with pytest.raises(AssertionError, match="test_illicit"):
        verify_audit_counts("LI-Medium", bad_split)


def test_verify_m1_reproduction_fails_loudly_on_drift() -> None:
    with pytest.raises(AssertionError, match="drifted"):
        verify_m1_reproduction("HI-Medium", {"test_metrics": {"pr_auc": 0.4000}})


def test_detect_raw_ibm_dir_and_notebook_cells_compile() -> None:
    assert PUBLIC_IBM_AML_SLUG == "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
    custom = Path("/tmp/custom_raw_ibm")
    assert detect_raw_ibm_dir(custom, ["HI-Medium"]) == custom
    assert detect_raw_ibm_dir(None, ["HI-Medium"]) == Path("data/raw")
    assert set(EXPECTED_AUDIT_COUNTS.keys()) == {"HI-Medium", "LI-Medium"}

    nb_path = REPO_ROOT / "kaggle" / "aml_dual_path_medium_gnn.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        compile(src, f"{nb_path.name}:cell_{idx}", "exec")
