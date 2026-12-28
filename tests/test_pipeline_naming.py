"""Tests for artifact naming and Phase 3 job planning/back-off."""

from __future__ import annotations

import pytest

from aml_dual_path.pipeline.gnn_experiment import GnnHyperParams
from aml_dual_path.pipeline.naming import delta_t_label, gnn_run_slug
from aml_dual_path.pipeline.phase3_suite import plan_jobs, run_with_oom_backoff


@pytest.mark.parametrize(
    ("seconds", "label"), [(0, "0"), (3600, "1h"), (86400, "24h"), (90, "90s")]
)
def test_delta_t_label(seconds: int, label: str) -> None:
    assert delta_t_label(seconds) == label


def test_slug_matches_historic_artifact_names() -> None:
    assert gnn_run_slug("M3", 3600) == "m3_dt1h"
    assert gnn_run_slug("M3", 3600, include_payment_format=False) == "m3_no_format_dt1h"
    assert gnn_run_slug("M2", 0, run_tag="eq12") == "m2_dt0_eq12"


def test_plan_jobs_gives_ten_medium_configs_per_two_datasets() -> None:
    jobs = plan_jobs(["M2", "M3"], [0, 3600, 86400], include_no_format=True)
    assert [j.slug for j in jobs] == [
        "m2_dt0",
        "m3_dt0",
        "m3_dt1h",
        "m3_dt24h",
        "m3_no_format_dt1h",
    ]


def test_oom_backoff_halves_eval_then_succeeds() -> None:
    seen: list[int] = []

    def run(hp: GnnHyperParams) -> dict:
        seen.append(hp.eval_batch_size)
        if hp.eval_batch_size > 4096:
            raise RuntimeError("CUDA out of memory")
        return {"ok": True}

    result, hp = run_with_oom_backoff(run, GnnHyperParams(eval_batch_size=16384))
    assert result == {"ok": True}
    assert seen == [16384, 8192, 4096]
    assert hp.batch_size == 1024  # training batch untouched


def test_non_oom_errors_propagate() -> None:
    def run(hp: GnnHyperParams) -> dict:
        raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        run_with_oom_backoff(run, GnnHyperParams())
