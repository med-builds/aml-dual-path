"""Route A Kaggle rebuild: recreate sanitized splits, 1-hop features, and M1 scores from public IBM AML CSVs.

Reuses the exact repository pipeline (``build_sanitized_splits``, ``build_and_save_1hop_features``,
``run_m1_from_parquet_dir``) with fail-loud audit assertions against Gate 1/3 ground truth so no
6.1 GB private dataset upload is required to run the 10 Medium GNN configs on free Kaggle T4.
"""

from __future__ import annotations

import gc
import json
import logging
import time
from collections.abc import Sequence
from pathlib import Path

from aml_dual_path.data.splits import build_sanitized_splits
from aml_dual_path.models.m1_fast_path import (
    build_and_save_1hop_features,
    run_m1_from_parquet_dir,
)

logger = logging.getLogger(__name__)

PUBLIC_IBM_AML_SLUG = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
RAW_INPUT_CANDIDATES: tuple[Path, ...] = (
    Path(f"/kaggle/input/datasets/{PUBLIC_IBM_AML_SLUG}"),
    Path("/kaggle/input/ibm-transactions-for-anti-money-laundering-aml"),
)
DEFAULT_DUCKDB_MEMORY_LIMIT = "10GB"
DEFAULT_M1_BOOST_ROUNDS = 300
DEFAULT_M1_PRAUC_TOL = 0.015

# Ground-truth Gate 1/3 audit counts from reports/phase1/{HI-Medium,LI-Medium}/audit_report.json.
# Note: LI-Medium audit ground truth is 31,250,113 sanitized rows / 15,270 illicit (superseding
# the ~31,183,970 pre-audit proposal estimate).
EXPECTED_AUDIT_COUNTS: dict[str, dict[str, int]] = {
    "HI-Medium": {
        "raw_rows": 31_898_238,
        "raw_illicit": 35_230,
        "sanitized_rows": 31_891_251,
        "sanitized_illicit": 31_146,
        "train_rows": 19_134_750,
        "train_illicit": 15_531,
        "val_rows": 6_378_250,
        "val_illicit": 9_056,
        "test_rows": 6_378_251,
        "test_illicit": 6_559,
    },
    "LI-Medium": {
        "raw_rows": 31_251_483,
        "raw_illicit": 16_041,
        "sanitized_rows": 31_250_113,
        "sanitized_illicit": 15_270,
        "train_rows": 18_750_067,
        "train_illicit": 8_137,
        "val_rows": 6_250_023,
        "val_illicit": 4_120,
        "test_rows": 6_250_023,
        "test_illicit": 3_013,
    },
}

EXPECTED_M1_PR_AUC: dict[str, float] = {
    "HI-Medium": 0.5464,
    "LI-Medium": 0.1685,
}


def detect_raw_ibm_dir(explicit: Path | None, datasets: Sequence[str]) -> Path:
    """Locate the read-only raw IBM AML CSV directory (explicit path, Kaggle mount, or local)."""
    if explicit is not None:
        return explicit
    target_files = [f"{ds}_Trans.csv" for ds in datasets]
    for cand in RAW_INPUT_CANDIDATES:
        if cand.exists() and any((cand / f).exists() for f in target_files):
            return cand
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for fname in target_files:
            for match in kaggle_input.rglob(fname):
                if match.is_file():
                    return match.parent
    return Path("data/raw")


def verify_audit_counts(dataset: str, audit_report: dict) -> None:
    """Assert rebuilt split counts match Gate 1/3 ground truth; fail loudly on any discrepancy."""
    if dataset not in EXPECTED_AUDIT_COUNTS:
        return
    exp = EXPECTED_AUDIT_COUNTS[dataset]
    splits = audit_report["splits"]
    actual = {
        "raw_rows": int(audit_report["raw_rows"]),
        "raw_illicit": int(audit_report["raw_illicit"]),
        "sanitized_rows": int(audit_report["sanitized_rows"]),
        "sanitized_illicit": int(audit_report["sanitized_illicit"]),
        "train_rows": int(splits["train"]["rows"]),
        "train_illicit": int(splits["train"]["illicit"]),
        "val_rows": int(splits["val"]["rows"]),
        "val_illicit": int(splits["val"]["illicit"]),
        "test_rows": int(splits["test"]["rows"]),
        "test_illicit": int(splits["test"]["illicit"]),
    }
    mismatches = [
        f"{k}: got {actual[k]:,} != expected {exp[k]:,}" for k in exp if actual[k] != exp[k]
    ]
    if mismatches:
        raise AssertionError(
            f"[{dataset}] Rebuilt split audit mismatch (aborting before GPU training): "
            + "; ".join(mismatches)
        )
    logger.info(
        "[%s] Audit verification PASSED | sanitized_rows=%s sanitized_illicit=%s",
        dataset,
        f"{actual['sanitized_rows']:,}",
        f"{actual['sanitized_illicit']:,}",
    )


def verify_m1_reproduction(
    dataset: str, m1_report: dict, tol: float = DEFAULT_M1_PRAUC_TOL
) -> None:
    """Assert rebuilt M1 Test PR-AUC matches the Gate 3 reference within ``tol``."""
    if dataset not in EXPECTED_M1_PR_AUC:
        return
    got = float(m1_report["test_metrics"]["pr_auc"])
    ref = EXPECTED_M1_PR_AUC[dataset]
    if abs(got - ref) > tol:
        raise AssertionError(
            f"[{dataset}] Rebuilt M1 PR-AUC {got:.4f} drifted beyond ±{tol:.4f} of Gate 3 ref {ref:.4f}"
        )
    logger.info(
        "[%s] Rebuilt M1 verification PASSED | Test PR-AUC=%.4f (Gate 3 ref=%.4f)",
        dataset,
        got,
        ref,
    )


def rebuild_dataset_for_gnn(
    dataset: str,
    raw_dir: Path,
    work_dir: Path,
    reports_dir: Path,
    memory_limit: str = DEFAULT_DUCKDB_MEMORY_LIMIT,
    num_boost_round: int = DEFAULT_M1_BOOST_ROUNDS,
    seed: int = 42,
) -> dict:
    """Rebuild splits, causal 1-hop features, and M1 scores in ``work_dir`` and verify counts.

    Idempotent: skips any stage whose outputs already exist in ``work_dir`` while still running
    the fail-loud audit assertion before returning.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sanitized chronological 60/20/20 Parquet splits
    audit_path = work_dir / "audit_report.json"
    splits_ready = all((work_dir / f"{s}.parquet").exists() for s in ("train", "val", "test"))
    if splits_ready and audit_path.exists():
        audit_report = json.loads(audit_path.read_text(encoding="utf-8"))
        logger.info("[%s] Reusing existing rebuilt splits in %s", dataset, work_dir)
    else:
        csv_path = raw_dir / f"{dataset}_Trans.csv"
        pat_path = raw_dir / f"{dataset}_Patterns.txt"
        if not csv_path.exists() or not pat_path.exists():
            raise FileNotFoundError(
                f"[{dataset}] Missing raw IBM AML files under {raw_dir}: "
                f"expected {csv_path.name} and {pat_path.name} "
                f"(attach Kaggle dataset '{PUBLIC_IBM_AML_SLUG}')"
            )
        t0 = time.perf_counter()
        audit_report = build_sanitized_splits(
            dataset_name=dataset,
            csv_path=csv_path,
            patterns_path=pat_path,
            output_dir=work_dir,
            memory_limit=memory_limit,
        )
        logger.info("[%s] Built sanitized splits in %.1fs", dataset, time.perf_counter() - t0)
    verify_audit_counts(dataset, audit_report)
    gc.collect()

    # 2. Causal 1-hop streaming features (C++17 CSR core)
    t1 = time.perf_counter()
    feat_path = build_and_save_1hop_features(work_dir, overwrite=False)
    logger.info(
        "[%s] 1-hop features ready at %s (%.1fs)", dataset, feat_path, time.perf_counter() - t1
    )
    gc.collect()

    # 3. M1 Fast-Path LightGBM scores (needed for M4 escalation frontiers)
    m1_val_path = work_dir / "m1_val_scores.npy"
    m1_test_path = work_dir / "m1_test_scores.npy"
    m1_json_path = reports_dir / "m1_results.json"
    if m1_val_path.exists() and m1_test_path.exists() and m1_json_path.exists():
        m1_report = json.loads(m1_json_path.read_text(encoding="utf-8"))
        logger.info("[%s] Reusing existing rebuilt M1 scores in %s", dataset, work_dir)
    else:
        t2 = time.perf_counter()
        m1_report = run_m1_from_parquet_dir(
            split_dir=work_dir,
            include_payment_format=True,
            num_boost_round=num_boost_round,
            seed=seed,
            save_val_scores_path=m1_val_path,
            save_test_scores_path=m1_test_path,
        )
        m1_json_path.write_text(json.dumps(m1_report, indent=2) + "\n", encoding="utf-8")
        logger.info("[%s] Rebuilt M1 scores in %.1fs", dataset, time.perf_counter() - t2)
    verify_m1_reproduction(dataset, m1_report)
    gc.collect()
    return audit_report
