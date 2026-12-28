"""Thin CLI to build and print the HI-Small equal-budget GNN summary."""

from __future__ import annotations

import json
from pathlib import Path

from aml_dual_path.eval.equal_budget import (
    build_equal_budget_summary,
    render_equal_budget_markdown,
)

ROOT = Path(__file__).resolve().parents[1]
EQ_DIR = ROOT / "reports" / "phase3_equal_budget" / "HI-Small"
SUMMARY_PATH = EQ_DIR / "equal_budget_summary.json"


def main() -> None:
    summary = build_equal_budget_summary(EQ_DIR)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(render_equal_budget_markdown(summary))


if __name__ == "__main__":
    main()
